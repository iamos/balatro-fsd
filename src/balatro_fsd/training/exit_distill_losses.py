"""Extracted exit-distillation module: ``exit_distill_losses`` (re-exported by ``exit_distill``)."""


from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from balatro_fsd.review.postgame_review import (
    POINTER_ENTITY_ACTION_TYPES,
)
from balatro_fsd.training.obs_versions import (
    GROUP_FLAT_DIM_V8,
    GROUP_FLAT_DIM_V10,
)
from balatro_fsd.training.policy_math import (
    masked_distribution,
    pointer_entity_log_prob_and_entropy,
)
from balatro_fsd.training.token_model import (
    POINTER_ENTITY_SEQ_LEN,
)

_ENTITY_ACTION_SET = frozenset(int(x) for x in POINTER_ENTITY_ACTION_TYPES)
_PTR_PLAY = 3
_PTR_DISCARD = 4
_MISSED_LETHAL_DISCARD_CATEGORY = "missed_lethal_discard"



from balatro_fsd.training.exit_distill_guards import (  # noqa: E402
    _missed_lethal_noise_mask,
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
    logp_type_all = F.log_softmax(policy_logits.masked_fill(~at_mask, -1.0e9), dim=-1)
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
            (
                _PTR_PLAY,
                model.play_scorer,
                "play_masks",
                "play_feats",
                "play_counts",
                "candidate_play_slot",
            ),
            (
                _PTR_DISCARD,
                model.disc_scorer,
                "disc_masks",
                "disc_feats",
                "disc_counts",
                "candidate_disc_slot",
            ),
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
            s_valid = torch.arange(s_logits.shape[1], device=device).unsqueeze(0) < cnt_a.unsqueeze(
                1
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
    total_lp = torch.where(legal, total_lp, torch.full_like(total_lp, -1.0e9))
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
        "candidate_tilde_delta_pwin" in batch or "candidate_paired_delta_pwin" in batch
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
        if not math.isfinite(float(score_ratio_tie_tau)) or float(score_ratio_tie_tau) <= 0.0:
            raise ValueError(
                f"score_ratio_tie_tau must be finite and > 0, got {score_ratio_tie_tau}"
            )
    tie_metric = str(pwin_tie_metric).strip().lower()
    if bool(pwin_tie_score_ratio):
        if not math.isfinite(float(pwin_tie_eps)) or float(pwin_tie_eps) < 0.0:
            raise ValueError(f"pwin_tie_eps must be finite and >= 0, got {pwin_tie_eps}")
        if not math.isfinite(float(pwin_tie_se_mult)) or float(pwin_tie_se_mult) < 0.0:
            raise ValueError(f"pwin_tie_se_mult must be finite and >= 0, got {pwin_tie_se_mult}")
        if tie_metric not in ("score_ratio", "clear_rate"):
            raise ValueError(
                f"pwin_tie_metric must be 'score_ratio' or 'clear_rate', got {pwin_tie_metric!r}"
            )
        if (
            not math.isfinite(float(pwin_tie_clear_rate_min_delta))
            or float(pwin_tie_clear_rate_min_delta) < 0.0
        ):
            raise ValueError(
                "pwin_tie_clear_rate_min_delta must be finite and >= 0, got "
                f"{pwin_tie_clear_rate_min_delta}"
            )
        if not math.isfinite(float(score_ratio_min_delta)) or float(score_ratio_min_delta) < 0.0:
            raise ValueError(
                f"score_ratio_min_delta must be finite and >= 0, got {score_ratio_min_delta}"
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
        row_min_prior = torch.where(finite_legal, prior, torch.full_like(prior, float("inf"))).amin(
            dim=-1, keepdim=True
        )
        fallback_prior = torch.where(has_finite, row_min_prior, torch.zeros_like(row_min_prior))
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
                tilde = batch["candidate_tilde_delta_pwin"].to(device=device, dtype=torch.float32)
                if tuple(tilde.shape) != tuple(q_vals.shape):
                    raise ValueError(
                        "candidate_tilde_delta_pwin shape mismatch: "
                        f"got {tuple(tilde.shape)}, expected {tuple(q_vals.shape)}"
                    )
            else:
                delta = batch["candidate_paired_delta_pwin"].to(device=device, dtype=torch.float32)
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
            tilde = torch.where(torch.isfinite(tilde), tilde, torch.zeros_like(tilde))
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
            tie_vals = torch.where(torch.isfinite(tie_vals), tie_vals, torch.zeros_like(tie_vals))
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
                    se_max = se_t.gather(1, q_max_idx.unsqueeze(1)).squeeze(1)
                    se_min = se_t.gather(1, q_min_idx.unsqueeze(1)).squeeze(1)
                    combined_se = torch.sqrt((se_max * se_max + se_min * se_min).clamp(min=0.0))
                else:
                    combined_se = torch.zeros((bsz,), dtype=torch.float32, device=device)
            else:
                combined_se = torch.zeros((bsz,), dtype=torch.float32, device=device)
            tie_threshold = torch.maximum(
                torch.full_like(combined_se, float(pwin_tie_eps)),
                float(pwin_tie_se_mult) * combined_se,
            )
            pwin_tie = has_legal & ((q_max - q_min) <= tie_threshold)
            # R2 action-agnostic tie-break: no COMBAT_CATEGORIES restriction.
            # Legacy fail-fast validation above still requires categories metadata.
            first_legal = legal.long().argmax(dim=1, keepdim=True)
            orig_cols = torch.zeros((bsz, 1), dtype=torch.long, device=device)
            orig_idx = torch.where(legal[:, :1], orig_cols, first_legal).squeeze(1)
            orig_tie = tie_vals.gather(1, orig_idx.unsqueeze(1)).squeeze(1)
            best_tie = torch.where(legal, tie_vals, neg_inf).max(dim=1).values
            tie_gain = best_tie - orig_tie
            apply_mask = pwin_tie & has_legal & (tie_gain >= min_delta)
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
        imp_logits = torch.where(legal, log_prior + adv, torch.full_like(log_prior, -1.0e9))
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
    total_lp, legal, row_has_valid = _gise_candidate_total_logprobs(model, batch, device=device)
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

    logp_theta = F.log_softmax(total_lp.masked_fill(~legal, -1.0e9), dim=-1).float()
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
        anchor_w = row_w * anchor_mask.float()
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
            s_valid = torch.arange(s_logits.shape[1], device=device).unsqueeze(0) < cnt_a.unsqueeze(
                1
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

