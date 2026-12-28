"""Opt-in live Tier-2 PIMC controller on the persistent native closed-loop pool.

Design constraints (Public-State-Only / zero strategy heuristics):
- The baseline policy forward is reused via ``TokenTransformerPolicy.decide_with_pimc_candidates``
  (zero duplicate forward) to obtain top-M legal pointer candidates and their log-probs.
- Rollout worlds are created with ``NativeClosedLoopPool.create_snapshot_task`` from a
  ``jackdaw.player_view/1`` public snapshot only (no raw Game / seed / hidden state).
- Paired-CRN world seed IDs are derived deterministically from a digest of the
  adapter-normalized public snapshot; the exact same K world seeds are shared by every
  candidate in the task.
- A Python wall-clock turn deadline (soft ``budget_ms`` = Rust rollout budget, hard
  ``hard_deadline_ms`` = absolute guard) and any runtime error immediately fall back to the
  baseline decision computed in the same forward pass.
- Telemetry (``pimc_ms`` / status) is diagnostic only and never feeds policy/reward.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - lightweight Python env
    np = None  # type: ignore[assignment]

try:
    import torch
except ImportError:  # pragma: no cover - lightweight Python env
    torch = None  # type: ignore[assignment]

PHASE_TO_CLOSED_LOOP_MODE: dict[str, str] = {
    "selecting_hand": "combat",
    "shop": "shop",
    "round_eval": "shop",
    "pack_opening": "pack",
    "blind_select": "blind",
}

# Native ClosedLoopPool capacity cap (crates/balatro-infer/src/lib.rs MAX_ENV_COUNT).
MAX_LIVE_PIMC_POOL_CAPACITY = 8192
CL_STATUS_ABORTED = 3
CL_STATUS_INVALID = 4


@dataclass(slots=True)
class LivePimcConfig:
    candidates_m: int = 24
    worlds_k: int = 48
    budget_ms: float = 300.0
    hard_deadline_ms: float = 500.0
    max_play_actions: int = 4
    max_steps: int = 48
    mode: str = "auto"
    rayon_threads: int = 1
    seed_max_index: int = 1999
    pool_capacity: int | None = None
    selection_margin: float = 0.0

    def __post_init__(self) -> None:
        if int(self.candidates_m) < 1:
            raise ValueError("candidates_m must be >= 1")
        if int(self.worlds_k) < 1:
            raise ValueError("worlds_k must be >= 1")
        if not math.isfinite(float(self.budget_ms)) or float(self.budget_ms) <= 0.0:
            raise ValueError("budget_ms must be finite and > 0")
        if (
            not math.isfinite(float(self.hard_deadline_ms))
            or float(self.hard_deadline_ms) < float(self.budget_ms)
        ):
            raise ValueError(
                "hard_deadline_ms must be finite and >= budget_ms"
            )
        if int(self.max_play_actions) < 0:
            raise ValueError("max_play_actions must be >= 0")
        if int(self.max_steps) < 1:
            raise ValueError("max_steps must be >= 1")
        if int(self.rayon_threads) < 1:
            raise ValueError("rayon_threads must be >= 1")
        if int(self.seed_max_index) < 0:
            raise ValueError("seed_max_index must be >= 0")
        if not isinstance(self.mode, str) or not self.mode.strip():
            raise ValueError("mode must be a non-empty string")
        if not math.isfinite(float(self.selection_margin)) or float(
            self.selection_margin
        ) < 0.0:
            raise ValueError("selection_margin must be finite and >= 0")
        total = self.total_worlds
        if total > MAX_LIVE_PIMC_POOL_CAPACITY:
            raise ValueError(
                "candidates_m * worlds_k must be <= "
                f"{MAX_LIVE_PIMC_POOL_CAPACITY}, got {total}"
            )
        if self.pool_capacity is not None:
            cap = int(self.pool_capacity)
            if cap < total or cap > MAX_LIVE_PIMC_POOL_CAPACITY:
                raise ValueError(
                    "pool_capacity must be in "
                    f"[{total}, {MAX_LIVE_PIMC_POOL_CAPACITY}], got {cap}"
                )

    @property
    def total_worlds(self) -> int:
        return int(self.candidates_m) * int(self.worlds_k)

    @property
    def capacity(self) -> int:
        return int(self.pool_capacity) if self.pool_capacity is not None else self.total_worlds


def _sanitize_public_view(view: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only documented public PlayerView top-level keys (drop hidden extras)."""
    from balatro_fsd.bridge.player_view_adapter import (
        PLAYER_VIEW_FORMAT,
        TOP_LEVEL_KEYS,
    )

    if not isinstance(view, Mapping):
        raise ValueError("player_view must be a JSON object")
    if view.get("format") != PLAYER_VIEW_FORMAT:
        raise ValueError(
            f"player_view format {view.get('format')!r} != {PLAYER_VIEW_FORMAT!r}"
        )
    return {key: view[key] for key in TOP_LEVEL_KEYS if key in view}


def public_view_digest(view: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """Return ``(sha256_digest, sanitized_public_view)`` derived only from public fields."""
    sanitized = _sanitize_public_view(view)
    try:
        from balatro_fsd.bridge.player_view_adapter import PlayerViewAdapter

        snapshot, mask = PlayerViewAdapter(strict=False).translate(sanitized)
        canonical = json.dumps(
            {"mask": mask, "snapshot": snapshot},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
    except Exception:
        canonical = json.dumps(
            sanitized, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return digest, sanitized


def build_paired_world_seeds(
    public_digest: str,
    worlds_k: int,
    *,
    num_candidates: int = 1,
) -> list[str]:
    """Deterministic candidate-independent paired-CRN world seeds for one public state."""
    from balatro_fsd.review.postgame_review import (
        fresh_world_seed_ids,
        validate_paired_rollout_seeds,
    )

    seeds = fresh_world_seed_ids(str(public_digest), int(worlds_k))
    schedule = [list(seeds) for _ in range(max(1, int(num_candidates)))]
    validate_paired_rollout_seeds(
        "",
        schedule,
        forbidden_seeds=(str(public_digest),),
    )
    return seeds


def world_seed_digest(world_seeds: list[str]) -> str:
    return hashlib.sha256("\n".join(world_seeds).encode("utf-8")).hexdigest()


class LivePimcController:
    """Persistent-pool live PIMC wrapper with baseline-safe fallback."""

    def __init__(
        self,
        *,
        policy: Any,
        config: LivePimcConfig | None = None,
        clock: Any = time.perf_counter,
    ) -> None:
        self.policy = policy
        self.config = config or LivePimcConfig()
        self._clock = clock
        self.enabled = False
        self.disable_reason = ""
        self.last_info: dict[str, Any] = {}
        self._decision_counter = 0
        self._needs_pool_rebuild = False
        self._pool: Any = None
        self._obs_buffers: dict[str, Any] | None = None
        self._action_buffers: dict[str, Any] | None = None
        self._p_win_buf: Any = None
        self._native_pool_cls: Any = None
        self._capacity = 0
        model = getattr(policy, "model", None)
        from balatro_fsd.training.obs_versions import DEFAULT_OBS_VERSION

        self.obs_version = str(
            getattr(policy, "obs_version", DEFAULT_OBS_VERSION) or DEFAULT_OBS_VERSION
        )
        device = getattr(policy, "device", None)
        if device is None:
            device = torch.device("cpu") if torch is not None else "cpu"
        self.device = device
        self.policy_head_mode = str(
            getattr(policy, "policy_head_mode", getattr(model, "policy_head_mode", ""))
        )
        self.use_p_win_head = bool(
            getattr(policy, "use_p_win_head", getattr(model, "use_p_win_head", False))
        )
        self.has_p_win_calib_head = (
            model is not None and getattr(model, "p_win_calib_head", None) is not None
        )
        self.enable_subset_scorer = bool(
            getattr(
                policy,
                "enable_subset_scorer",
                getattr(model, "enable_subset_scorer", False),
            )
        )
        self.physics_skip = bool(
            getattr(policy, "use_physics_skip", getattr(model, "use_physics_skip", False))
        )
        self.physics_skip_dim = int(
            getattr(
                policy,
                "physics_skip_dim",
                getattr(model, "physics_skip_dim", 0),
            )
            or 0
        )
        if self.physics_skip and self.physics_skip_dim <= 0:
            self.physics_skip_dim = int(getattr(model, "physics_skip_dim", 64) or 64)
        self._preflight()

    @property
    def model(self) -> Any:
        return getattr(self.policy, "model", None)

    def _disable(self, reason: str) -> None:
        self.enabled = False
        self.disable_reason = str(reason)

    def _preflight(self) -> None:
        if self.policy_head_mode != "pointer_v1":
            self._disable("policy_head_mode_not_pointer_v1")
            return
        if not self.use_p_win_head or not self.has_p_win_calib_head:
            self._disable("missing_p_win_calib_head")
            return
        if np is None or torch is None:
            self._disable("torch_numpy_unavailable")
            return
        try:
            from balatro_fsd._native import NativeClosedLoopPool
        except Exception:
            self._disable("native_unavailable")
            return
        self._native_pool_cls = NativeClosedLoopPool
        self._capacity = int(self.config.capacity)
        try:
            self._build_pool()
        except Exception as exc:  # pragma: no cover - native/env failure
            self._disable(f"pool_init_error:{type(exc).__name__}")
            return
        self.enabled = True
        self.disable_reason = ""

    def _build_pool(self) -> None:
        from balatro_fsd.review.postgame_review import (
            _allocate_pool_action_buffers,
            _allocate_pool_obs_buffers,
        )

        self._pool = self._native_pool_cls(
            self._capacity,
            self.obs_version,
            int(self.config.rayon_threads),
            int(self.config.seed_max_index),
        )
        self._obs_buffers = _allocate_pool_obs_buffers(
            self._capacity, self.obs_version
        )
        self._action_buffers = _allocate_pool_action_buffers(self._capacity)
        self._p_win_buf = np.zeros((self._capacity,), dtype=np.float32)
        self._needs_pool_rebuild = False

    def _ensure_pool(self) -> None:
        if self._pool is None or self._needs_pool_rebuild:
            self._build_pool()

    def _policy_kwargs(
        self,
        *,
        mode: Any,
        combat: Any,
        play_subsets: Any,
        disc_subsets: Any,
        physics_summary: Any,
        boss_impact: Any,
        physics_hint: Any,
        probe_detail: Any,
    ) -> dict[str, Any]:
        return {
            "mode": mode,
            "combat": combat,
            "play_subsets": play_subsets,
            "disc_subsets": disc_subsets,
            "physics_summary": physics_summary,
            "boss_impact": boss_impact,
            "physics_hint": physics_hint,
            "probe_detail": probe_detail,
        }

    def _call_policy_decide(
        self, snapshot: dict[str, Any], mask: dict[str, Any], **kwargs: Any
    ) -> Any:
        return self.policy.decide(snapshot, mask, **kwargs)

    def _call_policy_with_candidates(
        self,
        snapshot: dict[str, Any],
        mask: dict[str, Any],
        **kwargs: Any,
    ) -> tuple[Any, list[Any]]:
        result = self.policy.decide_with_pimc_candidates(snapshot, mask, **kwargs)
        if not isinstance(result, tuple) or len(result) != 2:
            raise RuntimeError(
                "policy.decide_with_pimc_candidates must return (decision, candidates)"
            )
        decision, candidates = result
        return decision, list(candidates or [])

    def decide(
        self,
        snapshot: dict[str, Any],
        mask: dict[str, Any],
        *,
        mode: Any = None,
        combat: dict[str, Any] | None = None,
        play_subsets: dict[str, Any] | None = None,
        disc_subsets: dict[str, Any] | None = None,
        physics_summary: list[float] | Any | None = None,
        boss_impact: dict[str, Any] | None = None,
        physics_hint: dict[str, Any] | None = None,
        probe_detail: dict[str, Any] | None = None,
        player_view_json: str | None = None,
        player_view: Mapping[str, Any] | None = None,
    ) -> Any:
        from balatro_fsd.schema import OperationMode

        if mode is None:
            mode = OperationMode.FSD
        t0 = float(self._clock())
        self.last_info = {}
        policy_kwargs = self._policy_kwargs(
            mode=mode,
            combat=combat,
            play_subsets=play_subsets,
            disc_subsets=disc_subsets,
            physics_summary=physics_summary,
            boss_impact=boss_impact,
            physics_hint=physics_hint,
            probe_detail=probe_detail,
        )
        if not self.enabled:
            try:
                decision = self._call_policy_decide(snapshot, mask, **policy_kwargs)
            except Exception:
                raise
            elapsed_ms = max(0.0, (float(self._clock()) - t0) * 1000.0)
            self.last_info = {
                "pimc_enabled": False,
                "pimc_status": self.disable_reason or "disabled",
                "pimc_ms": elapsed_ms,
                "pimc_candidates": 0,
                "pimc_worlds": int(self.config.worlds_k),
                "pimc_selected_index": None,
                "pimc_selected": False,
            }
            return decision

        try:
            baseline, candidates = self._call_policy_with_candidates(
                snapshot,
                mask,
                **policy_kwargs,
                max_candidates=int(self.config.candidates_m),
            )
        except Exception as exc:
            # Last-resort baseline fallback (only on unexpected policy wrapper failure).
            try:
                baseline = self._call_policy_decide(snapshot, mask, **policy_kwargs)
            except Exception:
                raise
            elapsed_ms = max(0.0, (float(self._clock()) - t0) * 1000.0)
            self.last_info = {
                "pimc_enabled": True,
                "pimc_status": f"error:{type(exc).__name__}",
                "pimc_error": f"{type(exc).__name__}: {exc}",
                "pimc_ms": elapsed_ms,
                "pimc_candidates": 0,
                "pimc_worlds": int(self.config.worlds_k),
                "pimc_selected_index": None,
                "pimc_selected": False,
            }
            return baseline

        info: dict[str, Any] = {
            "pimc_enabled": True,
            "pimc_status": "baseline",
            "pimc_candidates": int(len(candidates)),
            "pimc_worlds": int(self.config.worlds_k),
            "pimc_selected_index": 0 if candidates else None,
            "pimc_selected": False,
            "pimc_baseline_mean_pwin": None,
            "pimc_best_mean_pwin": None,
        }
        result = baseline
        try:
            if len(candidates) < 2:
                info["pimc_status"] = (
                    "single_candidate" if candidates else "no_candidates"
                )
            elif baseline is None or getattr(baseline, "action", None) is None:
                info["pimc_status"] = "no_baseline_action"
            elif tuple(candidates[0].action) != tuple(baseline.action):
                info["pimc_status"] = "baseline_mismatch"
            else:
                reroll_info = getattr(self.policy, "last_reroll_guard_info", None)
                if isinstance(reroll_info, Mapping) and bool(
                    reroll_info.get("guard_overridden", False)
                ):
                    info["pimc_status"] = "guard_override_skip"
                else:
                    result = self._search(
                        snapshot=snapshot,
                        baseline=baseline,
                        candidates=candidates,
                        player_view_json=player_view_json,
                        player_view=player_view,
                        t0=t0,
                        info=info,
                    )
        except Exception as exc:
            info["pimc_status"] = f"error:{type(exc).__name__}"
            info["pimc_error"] = f"{type(exc).__name__}: {exc}"
            result = baseline
        elapsed_ms = max(0.0, (float(self._clock()) - t0) * 1000.0)
        info["pimc_ms"] = elapsed_ms
        if result is not baseline and result is not None:
            try:
                result.latency_ms = elapsed_ms
            except Exception:
                pass
        self.last_info = info
        return result

    def _resolve_player_view(
        self,
        player_view_json: str | None,
        player_view: Mapping[str, Any] | None,
    ) -> Mapping[str, Any] | None:
        if player_view is not None:
            return player_view
        if player_view_json is None:
            return None
        text = str(player_view_json).strip()
        if not text:
            return None
        parsed = json.loads(text)
        if not isinstance(parsed, Mapping):
            raise ValueError("player_view_json must be a JSON object")
        return parsed

    def _search(
        self,
        *,
        snapshot: dict[str, Any],
        baseline: Any,
        candidates: list[Any],
        player_view_json: str | None,
        player_view: Mapping[str, Any] | None,
        t0: float,
        info: dict[str, Any],
    ) -> Any:
        try:
            view = self._resolve_player_view(player_view_json, player_view)
        except Exception:
            info["pimc_status"] = "invalid_player_view"
            return baseline
        if view is None:
            info["pimc_status"] = "no_player_view"
            return baseline
        try:
            public_digest, sanitized_view = public_view_digest(view)
        except Exception:
            info["pimc_status"] = "invalid_player_view"
            return baseline
        info["pimc_public_digest"] = public_digest
        try:
            world_seeds = build_paired_world_seeds(
                public_digest,
                int(self.config.worlds_k),
                num_candidates=len(candidates),
            )
        except Exception:
            info["pimc_status"] = "invalid_world_seeds"
            return baseline
        info["pimc_world_seed_digest"] = world_seed_digest(world_seeds)
        info["pimc_world_seed_count"] = int(len(world_seeds))

        phase = str(snapshot.get("phase") or "")
        mode_str = (
            PHASE_TO_CLOSED_LOOP_MODE.get(phase)
            if str(self.config.mode).strip().lower() == "auto"
            else str(self.config.mode).strip()
        )
        if not mode_str:
            info["pimc_status"] = "unsupported_phase"
            return baseline
        info["pimc_mode"] = mode_str

        elapsed_ms = max(0.0, (float(self._clock()) - t0) * 1000.0)
        if elapsed_ms >= float(self.config.budget_ms):
            info["pimc_status"] = "timeout_soft"
            return baseline
        if elapsed_ms >= float(self.config.hard_deadline_ms):
            info["pimc_status"] = "timeout_hard"
            return baseline
        remaining_soft_ms = max(0.0, float(self.config.budget_ms) - elapsed_ms)

        m = len(candidates)
        k = int(self.config.worlds_k)
        at_arr = np.asarray(
            [int(c.action_type) for c in candidates], dtype=np.uint8
        )
        slot_arr = np.asarray(
            [int(c.entity_slot) for c in candidates], dtype=np.uint8
        )
        cm_arr = np.asarray([int(c.card_mask) for c in candidates], dtype=np.uint32)
        tm_arr = np.asarray(
            [int(c.target_mask) for c in candidates], dtype=np.uint32
        )
        canonical_view_json = json.dumps(
            sanitized_view, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        try:
            task = self._native_pool_cls.create_snapshot_task(
                canonical_view_json,
                mode_str,
                np.ascontiguousarray(at_arr),
                np.ascontiguousarray(slot_arr),
                np.ascontiguousarray(cm_arr),
                np.ascontiguousarray(tm_arr),
                int(m),
                int(k),
                int(self.config.max_play_actions),
                int(self.config.max_steps),
                float(remaining_soft_ms),
                0,
                int(self._decision_counter),
                0,
                list(world_seeds),
            )
        except Exception as exc:
            info["pimc_status"] = f"task_error:{type(exc).__name__}"
            info["pimc_error"] = f"{type(exc).__name__}: {exc}"
            return baseline
        self._decision_counter += 1

        try:
            self._ensure_pool()
        except Exception as exc:
            info["pimc_status"] = f"pool_init_error:{type(exc).__name__}"
            info["pimc_error"] = f"{type(exc).__name__}: {exc}"
            return baseline
        assert self._pool is not None
        assert self._obs_buffers is not None
        assert self._action_buffers is not None
        assert self._p_win_buf is not None
        from balatro_fsd.review.postgame_review import _pool_obs_args

        pool = self._pool
        obs_buffers = self._obs_buffers
        action_buffers = self._action_buffers
        p_win_buf = self._p_win_buf
        completed: list[Any] = []
        guard_overrides = 0
        steps = 0
        try:
            pool.enqueue_task(task)
            report = pool.initial_fill(*_pool_obs_args(obs_buffers))
        except Exception as exc:
            self._needs_pool_rebuild = True
            info["pimc_status"] = f"pool_error:{type(exc).__name__}"
            info["pimc_error"] = f"{type(exc).__name__}: {exc}"
            return baseline
        completed.extend(list(report.completed))
        guard_overrides += int(getattr(report, "guard_overrides", 0))
        active = int(report.active_slots)
        total = int(m * k)

        while len(completed) < total:
            elapsed_ms = max(0.0, (float(self._clock()) - t0) * 1000.0)
            if elapsed_ms >= float(self.config.hard_deadline_ms):
                info["pimc_status"] = "timeout_hard"
                return baseline
            pending = int(pool.pending_len)
            if active <= 0 and pending <= 0:
                info["pimc_status"] = "incomplete"
                return baseline
            if active <= 0:
                try:
                    report = pool.initial_fill(*_pool_obs_args(obs_buffers))
                except Exception as exc:
                    self._needs_pool_rebuild = True
                    info["pimc_status"] = f"pool_error:{type(exc).__name__}"
                    info["pimc_error"] = f"{type(exc).__name__}: {exc}"
                    return baseline
                completed.extend(list(report.completed))
                guard_overrides += int(getattr(report, "guard_overrides", 0))
                active = int(report.active_slots)
                continue
            try:
                decoded = self._forward_pool_decode(obs_buffers)
            except Exception as exc:
                self._needs_pool_rebuild = True
                info["pimc_status"] = f"forward_error:{type(exc).__name__}"
                info["pimc_error"] = f"{type(exc).__name__}: {exc}"
                return baseline
            try:
                np.copyto(
                    action_buffers["action_types"],
                    decoded["actions"].astype(np.uint8),
                )
                np.copyto(
                    action_buffers["entity_slots"],
                    decoded["entity_slots"].astype(np.uint8),
                )
                np.copyto(
                    action_buffers["card_masks"],
                    decoded["card_masks"].astype(np.uint32),
                )
                np.copyto(
                    action_buffers["target_masks"],
                    decoded["target_masks"].astype(np.uint32),
                )
                np.copyto(action_buffers["action_gen"], obs_buffers["slot_gen"])
                np.copyto(p_win_buf, decoded["p_win"])
            except Exception as exc:
                self._needs_pool_rebuild = True
                info["pimc_status"] = f"decode_error:{type(exc).__name__}"
                info["pimc_error"] = f"{type(exc).__name__}: {exc}"
                return baseline
            try:
                report = pool.step_and_refill(
                    *_pool_obs_args(obs_buffers),
                    action_buffers["action_types"],
                    action_buffers["entity_slots"],
                    action_buffers["card_masks"],
                    action_buffers["target_masks"],
                    action_buffers["action_gen"],
                    p_win_buf,
                )
            except Exception as exc:
                self._needs_pool_rebuild = True
                info["pimc_status"] = f"pool_error:{type(exc).__name__}"
                info["pimc_error"] = f"{type(exc).__name__}: {exc}"
                return baseline
            completed.extend(list(report.completed))
            guard_overrides += int(getattr(report, "guard_overrides", 0))
            active = int(report.active_slots)
            steps += 1
            if steps > int(self.config.max_steps) + 8:
                info["pimc_status"] = "step_guard"
                return baseline

        elapsed_ms = max(0.0, (float(self._clock()) - t0) * 1000.0)
        if elapsed_ms >= float(self.config.hard_deadline_ms):
            info["pimc_status"] = "timeout_hard"
            return baseline
        info["pimc_pool_steps"] = int(steps)
        if guard_overrides > 0:
            info["pimc_status"] = "guard_override_fallback"
            info["pimc_guard_overrides"] = int(guard_overrides)
            return baseline

        scores = np.full((m, k), np.nan, dtype=np.float64)
        statuses = np.full((m, k), 255, dtype=np.uint8)
        seen: set[tuple[int, int]] = set()
        for item in completed:
            if len(item) < 5:
                info["pimc_status"] = "malformed_completion"
                return baseline
            task_id = int(item[0])
            cand_idx = int(item[1])
            rollout_k = int(item[2])
            status = int(item[3])
            score = float(item[4])
            _ = task_id
            if not (0 <= cand_idx < m and 0 <= rollout_k < k):
                info["pimc_status"] = "completion_out_of_range"
                return baseline
            key = (cand_idx, rollout_k)
            if key in seen:
                info["pimc_status"] = "duplicate_completion"
                return baseline
            seen.add(key)
            scores[cand_idx, rollout_k] = score
            statuses[cand_idx, rollout_k] = np.uint8(status)
        if len(seen) != total:
            info["pimc_status"] = "incomplete"
            return baseline

        if bool(np.any(statuses[0] == CL_STATUS_INVALID)) or not bool(
            np.all(np.isfinite(scores[0]))
        ):
            info["pimc_status"] = "baseline_invalid"
            return baseline
        if bool(
            np.any(
                (statuses == CL_STATUS_ABORTED) & (scores == 0.0)
            )
        ):
            # Init-time deadline aborts complete with score 0.0 and no leaf obs;
            # never let those synthesize a policy override.
            info["pimc_status"] = "aborted_incomplete"
            return baseline
        means: list[float] = []
        for cand_idx in range(m):
            row = scores[cand_idx]
            if bool(np.any(statuses[cand_idx] == CL_STATUS_INVALID)) or not bool(
                np.all(np.isfinite(row))
            ):
                means.append(-math.inf)
                continue
            means.append(float(np.mean(row)))
        baseline_mean = float(means[0])
        best_idx = 0
        best_mean = baseline_mean
        margin = float(self.config.selection_margin)
        for cand_idx in range(1, m):
            if not math.isfinite(means[cand_idx]):
                continue
            if means[cand_idx] > best_mean + margin:
                best_idx = cand_idx
                best_mean = float(means[cand_idx])
        info["pimc_baseline_mean_pwin"] = baseline_mean
        info["pimc_best_mean_pwin"] = best_mean
        info["pimc_selected_index"] = int(best_idx)
        if best_idx == 0:
            info["pimc_status"] = "baseline_kept"
            info["pimc_selected"] = False
            return baseline
        selected = candidates[best_idx]
        info["pimc_status"] = "selected"
        info["pimc_selected"] = True
        info["pimc_selected_candidate"] = {
            "action_type": int(selected.action_type),
            "entity_slot": int(selected.entity_slot),
            "card_mask": int(selected.card_mask),
            "target_mask": int(selected.target_mask),
            "logp": None if selected.logp is None else float(selected.logp),
            "label": str(selected.label),
            "is_baseline": bool(getattr(selected, "is_baseline", False)),
        }
        from balatro_fsd.schema import ActionDecision

        return ActionDecision(
            schema_version=baseline.schema_version,
            mode=baseline.mode,
            should_execute=baseline.should_execute,
            action=list(selected.action),
            proposals=list(baseline.proposals),
            expected_score=baseline.expected_score,
            p_win=baseline.p_win,
            latency_ms=baseline.latency_ms,
            source=baseline.source,
        )

    def _forward_pool_decode(self, obs_buffers: dict[str, Any]) -> dict[str, Any]:
        """Fixed-shape public-only forward on pool rows (p_win leaf + argmax pointer)."""
        if np is None or torch is None:
            raise RuntimeError("numpy and torch are required for live PIMC")
        from balatro_fsd.review.postgame_review import _pool_build_device_inputs
        from balatro_fsd.training.obs_versions import normalize_obs_version
        from balatro_fsd.training.policy_math import (
            sample_pointer_policy,
            slice_token_inputs_for_model,
        )

        version = normalize_obs_version(self.obs_version)
        capacity = int(self._capacity)
        inputs = _pool_build_device_inputs(
            obs_buffers,
            version=version,
            capacity=capacity,
            device=self.device,
            physics_skip=self.physics_skip,
            physics_skip_dim=self.physics_skip_dim,
            non_blocking_h2d=False,
            copy_stream=None,
        )
        g_t, groups, cat_t, pad_t = slice_token_inputs_for_model(
            self.model,
            inputs["g_t"],
            list(inputs["groups"]),
            inputs["cat_t"],
            inputs["pad_t"],
        )
        fwd_kwargs: dict[str, Any] = {
            "privileged": None,
            "entity_mask": inputs["ent_mask_t"],
        }
        if self.physics_skip and inputs["ps_t"] is not None:
            fwd_kwargs["physics_summary"] = inputs["ps_t"]
        if self.enable_subset_scorer:
            fwd_kwargs.update(
                {
                    "play_masks": inputs["play_masks_t"],
                    "play_feats": inputs["play_feats_t"],
                    "play_counts": inputs["play_counts_t"],
                    "disc_masks": inputs["disc_masks_t"],
                    "disc_feats": inputs["disc_feats_t"],
                    "disc_counts": inputs["disc_counts_t"],
                }
            )
        with torch.no_grad():
            out = self.model(g_t, groups, cat_t, pad_t, **fwd_kwargs)
            if "p_win_prob" not in out:
                raise RuntimeError(
                    "checkpoint lacks calibrated p_win_prob head "
                    "(use_p_win_head must be enabled)"
                )
            ptr = sample_pointer_policy(
                self.model,
                out,
                action_type_mask=inputs["at_mask_t"],
                entity_mask=inputs["ent_mask_t"],
                pad_mask=pad_t,
                card_active=inputs["card_active_t"],
                card_min=inputs["card_min_t"],
                card_max=inputs["card_max_t"],
                card_allowed=inputs["card_allowed_t"],
                card_forced=inputs["card_forced_t"],
                action_mode="argmax",
                need_entropy=False,
            )
            actions = np.asarray(
                ptr["action_types"].detach().cpu().numpy(), dtype=np.int64
            )
            slots = np.asarray(
                ptr["entity_slots"].detach().cpu().numpy(), dtype=np.int64
            )
            targets = (
                np.asarray(
                    ptr["card_targets"].detach().cpu().numpy(), dtype=np.int64
                )
                & 0xFFFF
            ).astype(np.uint32)
            p_win = (
                out["p_win_prob"].detach().float().cpu().numpy().reshape(-1)
            )
            if not bool(np.all(np.isfinite(p_win))):
                raise RuntimeError("non-finite calibrated p_win_prob in pool forward")
            p_win = np.clip(p_win, 0.0, 1.0).astype(np.float32)
            play_logits = None
            disc_logits = None
            if self.enable_subset_scorer:
                p_t = out.get("play_subset_logits")
                d_t = out.get("disc_subset_logits")
                if p_t is not None:
                    play_logits = p_t.detach().float().cpu().numpy()
                if d_t is not None:
                    disc_logits = d_t.detach().float().cpu().numpy()
        entity_slots = np.where(
            np.isin(actions, (5, 6, 7, 8, 11, 13, 14, 15)), slots, 0
        ).astype(np.int64, copy=False)
        card_masks = np.zeros((capacity,), dtype=np.uint32)
        subset_slots = np.arange(256, dtype=np.int64)[None, :]
        if play_logits is not None:
            play_rows = np.flatnonzero(
                (actions == 3) & (obs_buffers["play_counts"] > 0)
            )
            if play_rows.size:
                counts = np.minimum(obs_buffers["play_counts"][play_rows], 256)
                valid = subset_slots < counts.astype(np.int64)[:, None]
                masked = np.where(valid, play_logits[play_rows], -np.inf)
                choice = np.argmax(masked, axis=1)
                card_masks[play_rows] = obs_buffers["play_masks"][play_rows, choice]
        if disc_logits is not None:
            disc_rows = np.flatnonzero(
                (actions == 4) & (obs_buffers["disc_counts"] > 0)
            )
            if disc_rows.size:
                counts = np.minimum(obs_buffers["disc_counts"][disc_rows], 256)
                valid = subset_slots < counts.astype(np.int64)[:, None]
                masked = np.where(valid, disc_logits[disc_rows], -np.inf)
                choice = np.argmax(masked, axis=1)
                card_masks[disc_rows] = obs_buffers["disc_masks"][disc_rows, choice]
        return {
            "actions": actions,
            "entity_slots": entity_slots,
            "card_masks": card_masks,
            "target_masks": targets,
            "p_win": p_win,
        }
