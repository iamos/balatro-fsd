"""CPU-only postmortem solvability probe (solvable_blind vs unsolvable_blind).

Replays a saved postmortem action prefix to the target decision (default:
first selecting_hand state of the death blind; ``final`` is also supported),
runs the same
public-state-only PIMC candidate rollouts as post-game review (n_min worlds per
candidate, deterministic public-seed deck reshuffle), and classifies the loss:

  * unsolvable_blind: no candidate clears (or pwin upper bound < eps with
    near-zero candidate gap) -> zero policy information.
  * solvable_blind: at least one candidate has blind-clear rate > 0, or a
    non-original candidate has a statistically significant pwin advantage.

Read-only diagnostic: never modifies GRVC / PPO value data.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

from balatro_fsd.review.adaptive_rollout import is_unsolvable_blind
from balatro_fsd.review.postmortem import classify_cause_tags

try:
    import numpy as np
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover - lightweight python env
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False


def _require_cpu_torch() -> None:
    if not HAS_TORCH or np is None or torch is None:
        raise RuntimeError("numpy and torch are required for solvability probe")


def probe_postmortem_records(
    records: Sequence[Mapping[str, Any]],
    *,
    checkpoint: str,
    rollouts: int = 8,
    candidates_m: int = 4,
    horizon_play_actions: int = 8,
    horizon_steps: int = 96,
    budget_ms: float = 60000.0,
    use_ema: bool = False,
    torch_threads: int = 2,
    device: str = "cpu",
    min_delta_pwin: float = 0.05,
    z_sig: float = 1.645,
    z_unsolvable: float = 3.0,
    decision_position: str = "blind_entry",
    include_physics_candidate: bool = True,
) -> list[dict[str, Any]]:
    _require_cpu_torch()
    if str(device).strip().lower() != "cpu":
        raise ValueError("postmortem solvability probe is CPU-only (device='cpu')")
    from balatro_fsd._native import NativeEvalArena
    from balatro_fsd.review import postgame_review as pr
    from balatro_fsd.training.encoder import HYBRID_OBS_DIM

    if torch is not None:
        torch.set_num_threads(max(1, int(torch_threads)))
    dev = torch.device("cpu")
    model, _cfg, obs_version, physics_skip, physics_skip_dim = pr.load_review_model(
        checkpoint, use_ema=bool(use_ema), device="cpu"
    )
    base_cfg = pr.ReviewConfig(
        seeds_start=0,
        num_seeds=1,
        stake=1,
        candidates_m=max(2, int(candidates_m)),
        rollouts_k=max(2, int(rollouts)),
        horizon_play_actions=int(horizon_play_actions),
        horizon_steps=int(horizon_steps),
        budget_ms=float(budget_ms),
        sell_multi_round_blinds=1,
        device="cpu",
    )
    enriched: list[dict[str, Any]] = []
    for rec in records:
        out_rec = copy.deepcopy(dict(rec))
        try:
            probe = _probe_one(
                rec=rec,
                model=model,
                device=dev,
                obs_version=obs_version,
                physics_skip=physics_skip,
                physics_skip_dim=physics_skip_dim,
                base_cfg=base_cfg,
                NativeEvalArena=NativeEvalArena,
                pr=pr,
                hybrid_obs_dim=HYBRID_OBS_DIM,
                min_delta_pwin=float(min_delta_pwin),
                z_sig=float(z_sig),
                z_unsolvable=float(z_unsolvable),
                decision_position=str(decision_position),
                include_physics_candidate=bool(include_physics_candidate),
            )
        except Exception as exc:  # keep record but mark probe error
            probe = {
                "error": f"{type(exc).__name__}: {exc}",
                "unsolvable_blind": None,
                "solvable_blind": None,
                "solvability": "unknown",
            }
        solvability = str(probe.get("solvability", "unknown"))
        unsolvable_flag = (
            True
            if solvability == "unsolvable_blind"
            else False
            if solvability == "solvable_blind"
            else None
        )
        out_rec["solvability"] = solvability
        out_rec["unsolvable_blind"] = unsolvable_flag
        out_rec["solvability_probe"] = probe
        snapshot = out_rec.get("snapshot") if isinstance(out_rec.get("snapshot"), Mapping) else {}
        timeline = out_rec.get("pwin_drop_timeline") or []
        tags, primary = classify_cause_tags(
            snapshot,
            timeline if isinstance(timeline, Sequence) else [],
            unsolvable_blind=bool(solvability == "unsolvable_blind"),
        )
        out_rec["cause_tags"] = tags
        out_rec["primary_cause"] = primary
        enriched.append(out_rec)
    return enriched


def _probe_one(
    *,
    rec: Mapping[str, Any],
    model: Any,
    device: Any,
    obs_version: str,
    physics_skip: bool,
    physics_skip_dim: int,
    base_cfg: Any,
    NativeEvalArena: Any,
    pr: Any,
    hybrid_obs_dim: int,
    min_delta_pwin: float,
    z_sig: float,
    z_unsolvable: float,
    decision_position: str = "blind_entry",
    include_physics_candidate: bool = True,
) -> dict[str, Any]:
    action_history = list(rec.get("action_history") or [])
    if not action_history:
        return {
            "solvability": "unknown",
            "unsolvable_blind": None,
            "solvable_blind": None,
            "reason": "empty_action_history",
        }
    position = str(decision_position or "blind_entry").strip().lower()
    if position not in ("final", "blind_entry"):
        raise ValueError(f"unsupported decision_position: {decision_position!r}")
    stake = int(rec.get("stake", 8))
    deck = str(rec.get("deck", "b_red"))
    back = rec.get("back")
    seed = str(rec.get("seed", ""))

    def _new_arena() -> Any:
        return NativeEvalArena(
            n_games=1,
            seed_prefix="",
            seed_offset=0,
            stake=stake,
            n_slots=1,
            n_threads=1,
            max_steps=int(rec.get("max_steps", 2000)),
            num_macro_actions=36,
            stop_on_win=bool(rec.get("stop_on_win", True)),
            optimize_order=bool(rec.get("optimize_order", False)),
            obs_version=obs_version,
            deck=deck,
            back=back,
            hard_seeds=[seed],
        )

    def _step(arena: Any, act: Mapping[str, Any]) -> None:
        arena.step_batch_pointer(
            np.asarray([int(act.get("action_type", 0))], dtype=np.uint8),
            np.asarray([int(act.get("entity_slot", 0))], dtype=np.uint8),
            np.asarray([int(act.get("card_mask", 0))], dtype=np.uint32),
            np.asarray([int(act.get("target_mask", 0))], dtype=np.uint32),
            batch_latency_ms=0.0,
        )

    final_idx = len(action_history) - 1
    target_idx = final_idx
    if position == "blind_entry":
        scan_arena = _new_arena()
        scan_buf = pr._run_obs_buffers(1, obs_version)
        scan_obs = np.empty((1, hybrid_obs_dim), dtype=np.float32)
        scan_mask = np.empty((1, 36), dtype=np.uint8)
        phases: list[int] = []
        for idx in range(final_idx):
            if scan_arena.is_done or not scan_arena.active_seeds():
                break
            if int(scan_arena.write_batch_into(scan_obs, scan_mask)) != 1:
                break
            scan_arena.write_token_batch_into(
                scan_buf["global"],
                scan_buf["group"],
                scan_buf["cat"],
                scan_buf["pad"],
            )
            phases.append(int(np.argmax(scan_buf["global"][0, :6])))
            _step(scan_arena, action_history[idx])
        if (
            not scan_arena.is_done
            and scan_arena.active_seeds()
            and int(scan_arena.write_batch_into(scan_obs, scan_mask)) == 1
        ):
            scan_arena.write_token_batch_into(
                scan_buf["global"],
                scan_buf["group"],
                scan_buf["cat"],
                scan_buf["pad"],
            )
            phases.append(int(np.argmax(scan_buf["global"][0, :6])))
        if len(phases) == len(action_history) and phases[-1] == 1:
            entry = len(phases) - 1
            while entry > 0 and phases[entry - 1] == 1:
                entry -= 1
            target_idx = int(entry)

    arena = _new_arena()
    for act in action_history[:target_idx]:
        if arena.is_done or not arena.active_seeds():
            return {
                "solvability": "unknown",
                "unsolvable_blind": None,
                "solvable_blind": None,
                "reason": "episode_ended_before_target_decision",
            }
        _step(arena, act)
        if arena.is_done or not arena.active_seeds():
            return {
                "solvability": "unknown",
                "unsolvable_blind": None,
                "solvable_blind": None,
                "reason": "episode_ended_before_target_decision",
            }
    buffers = pr._run_obs_buffers(1, obs_version)
    obs = np.empty((1, hybrid_obs_dim), dtype=np.float32)
    k = int(arena.write_batch_into(obs, buffers["mask"]))
    if k != 1:
        return {
            "solvability": "unknown",
            "unsolvable_blind": None,
            "solvable_blind": None,
            "reason": f"unexpected_active_rows:{k}",
        }
    arena.write_token_batch_into(
        buffers["global"][:k], buffers["group"][:k], buffers["cat"][:k], buffers["pad"][:k]
    )
    arena.write_physics_summary_into(buffers["physics"][:k])
    arena.write_combat_subsets_into(
        buffers["play_masks"][:k],
        buffers["play_feats"][:k],
        buffers["play_counts"][:k],
        buffers["disc_masks"][:k],
        buffers["disc_feats"][:k],
        buffers["disc_counts"][:k],
    )
    arena.write_pointer_mask_batch_into(
        buffers["at_mask"][:k],
        buffers["entity_mask"][:k],
        buffers["card_active"][:k],
        buffers["card_min"][:k],
        buffers["card_max"][:k],
        buffers["card_allowed"][:k],
        buffers["card_forced"][:k],
    )
    out_batch, decoded = pr._eval_batch(
        model,
        buffers=buffers,
        k=k,
        device=device,
        obs_version=obs_version,
        physics_skip=physics_skip,
        physics_skip_dim=physics_skip_dim,
    )
    public_obs = pr._make_public_obs_from_buffers(buffers, 0, obs_version)
    meta = pr.decode_global_features(public_obs.global_obs)
    pwin = float(decoded["p_win_prob"][0])
    at = int(decoded["actions"][0])
    slot = (
        int(decoded["entity_slots"][0])
        if at in pr.POINTER_ENTITY_ACTION_TYPES
        else 0
    )
    orig = pr.PointerAction(
        at,
        slot,
        int(decoded["card_masks"][0]),
        int(decoded["target_masks"][0]) & 0xFFFF,
    )
    cfg = pr.ReviewConfig(
        seeds_start=base_cfg.seeds_start,
        num_seeds=base_cfg.num_seeds,
        stake=stake,
        candidates_m=base_cfg.candidates_m,
        rollouts_k=base_cfg.rollouts_k,
        horizon_play_actions=base_cfg.horizon_play_actions,
        horizon_steps=base_cfg.horizon_steps,
        budget_ms=base_cfg.budget_ms,
        sell_multi_round_blinds=1,
        device="cpu",
    )
    card_lookup, orig_logp = pr._card_target_candidates_for_row(
        model, out_batch, buffers, 0, public_obs, orig, device=device
    )
    candidates = pr._build_review_candidates_for_row(
        public_obs,
        orig,
        decoded,
        0,
        phase_idx=int(meta["phase_idx"]),
        phase=str(meta["phase"]),
        cfg=cfg,
        card_target_lookup=card_lookup,
        orig_card_logp=orig_logp,
        include_physics_play=bool(include_physics_candidate),
    )
    if not candidates:
        return {
            "solvability": "unknown",
            "unsolvable_blind": None,
            "solvable_blind": None,
            "reason": "no_legal_candidates",
        }
    view = pr.DecisionView(
        seed_id=str(rec.get("seed", "")),
        stake=stake,
        decision_index=int(target_idx),
        phase_idx=int(meta["phase_idx"]),
        phase=str(meta["phase"]),
        orig_action=orig,
        p_win_prob=pwin,
        prev_p_win_prob=None,
        public_obs=public_obs,
    )
    backend = pr.NativeClosedLoopBackend(
        arena=arena,
        row_index=0,
        model=model,
        device=device,
        obs_version=obs_version,
        physics_skip=physics_skip,
        physics_skip_dim=physics_skip_dim,
        sell_multi_round_blinds=1,
    )
    simulator = pr.CounterfactualSimulator(backend, cfg)
    cls = pr.InflectionClassification(
        triggers=("postmortem_probe",),
        category="combat_critical",
        delta_step_pwin=None,
    )
    review = simulator.evaluate(view, candidates, classification=cls)
    candidate_rows = [
        {
            "action": cand.action.to_dict(),
            "is_original": bool(cand.is_original),
            "n_rollouts": int(cand.n_rollouts),
            "n_cleared": int(cand.n_cleared),
            "clear_rate": round(
                float(cand.n_cleared) / float(max(1, cand.n_rollouts)), 6
            ),
            "mean_pwin": round(float(cand.mean_pwin), 6)
            if np.isfinite(cand.mean_pwin)
            else None,
            "se_pwin": round(float(cand.se_pwin), 6)
            if np.isfinite(cand.se_pwin)
            else None,
            "valid": bool(cand.valid),
        }
        for cand in review.candidates
    ]
    clear_counts = [int(cand.n_cleared) for cand in review.candidates]
    any_clear = any(c > 0 for c in clear_counts)
    alternative_clear = any(
        int(c.n_cleared) > 0 for c in review.candidates if not bool(c.is_original)
    )
    orig_stat = next(
        (c for c in review.candidates if bool(c.is_original)),
        review.candidates[0],
    )
    alt_stats = [c for c in review.candidates if not bool(c.is_original)]
    best_alt = max(alt_stats, key=lambda c: c.mean_pwin) if alt_stats else None
    sig = (
        pr.evaluate_significance(
            orig_stat.scores,
            best_alt.scores,
            min_delta_pwin=float(min_delta_pwin),
            z_thresh=float(z_sig),
        )
        if best_alt is not None
        else None
    )
    sig_alt = bool(
        sig is not None
        and sig.accepted
        and best_alt is not None
        and best_alt.mean_pwin > orig_stat.mean_pwin
    )
    unsolvable = is_unsolvable_blind(review.candidates, z_thresh=float(z_unsolvable))
    if any_clear or sig_alt:
        solvability = "solvable_blind"
    elif unsolvable:
        solvability = "unsolvable_blind"
    else:
        solvability = "unknown"
    top_physics_mask: int | None = None
    physics_candidate_present = False
    play_count = int(public_obs.play_counts)
    if int(meta["phase_idx"]) == 1 and play_count > 0:
        top_physics_slot = int(
            np.argmax(np.asarray(public_obs.play_feats)[:play_count, 0])
        )
        top_physics_mask = int(np.asarray(public_obs.play_masks)[top_physics_slot]) & 0xFFFF
        physics_candidate_present = any(
            int(cand.action.action_type) == 3
            and (int(cand.action.card_mask) & 0xFFFF) == top_physics_mask
            for cand in candidates
        )
    return {
        "solvability": solvability,
        "unsolvable_blind": bool(unsolvable) if solvability != "solvable_blind" else False,
        "solvable_blind": bool(solvability == "solvable_blind"),
        "decision_position": position,
        "decision_index": int(target_idx),
        "include_physics_candidate": bool(include_physics_candidate),
        "top_physics_mask": top_physics_mask,
        "physics_candidate_present": bool(physics_candidate_present),
        "any_clear": bool(any_clear),
        "alternative_clear": bool(alternative_clear),
        "significant_pwin_gain": bool(sig_alt),
        "all_clear_zero": bool(all(c == 0 for c in clear_counts)),
        "unsolvable_rule": bool(unsolvable),
        "z_unsolvable": float(z_unsolvable),
        "z_sig": float(z_sig),
        "min_delta_pwin": float(min_delta_pwin),
        "phase": str(meta["phase"]),
        "p_win_model_greedy": round(pwin, 6),
        "candidate_count": len(candidate_rows),
        "candidates": candidate_rows,
        "significance": {
            "accepted": bool(sig.accepted) if sig is not None else False,
            "z_score": round(float(sig.z_score), 4) if sig is not None else None,
            "delta_pwin": round(float(sig.delta_pwin), 6) if sig is not None else None,
            "reason": str(sig.reason) if sig is not None else None,
        },
    }
