#!/usr/bin/env python3
"""CPU-only audit for --score-ratio-tie-tau on v38g Type B combat_panic_sell rows."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from balatro_fsd.training.checkpoint import load_token_checkpoint  # noqa: E402
from balatro_fsd.training.exit_distill import (  # noqa: E402
    ExitDistillationDataset,
    compute_exit_ce_loss_and_acc,
    compute_gise_soft_target,
)


def _type_b_indices(ds: ExitDistillationDataset) -> np.ndarray:
    cats = np.asarray(ds.categories)
    assert ds.candidate_action_types is not None
    m = int(ds.candidate_action_types.shape[1])
    cols = np.arange(m, dtype=np.int64)[None, :]
    out: list[int] = []
    for i in range(ds.size):
        if str(cats[i]) != "combat_panic_sell":
            continue
        cnt = int(ds.candidate_count[i])
        legal = np.asarray(ds.candidate_valid_mask[i], dtype=bool) & (cols[0] < cnt)
        if not legal.any():
            continue
        q = np.asarray(ds.candidate_mean_pwin[i], dtype=np.float64)[legal]
        fr = np.asarray(ds.candidate_final_score_ratio[i], dtype=np.float64)[legal]
        if q.max() - q.min() >= 1.0e-4:
            continue
        if fr.max() - fr[0] < 0.02:
            continue
        out.append(i)
    return np.asarray(out, dtype=np.int64)


def _make_batch(ds: ExitDistillationDataset, idx: np.ndarray, model, device) -> dict:
    assert ds.candidate_action_types is not None
    batch: dict = {
        "global": torch.from_numpy(np.ascontiguousarray(ds.global_obs[idx])).to(device=device, dtype=torch.float32),
        "cat_ids": torch.from_numpy(np.ascontiguousarray(ds.cat_ids[idx])).to(device=device, dtype=torch.long),
        "pad_mask": torch.from_numpy(np.ascontiguousarray(ds.pad_mask[idx])).to(device=device, dtype=torch.bool),
        "action_type_mask": torch.from_numpy(np.ascontiguousarray(ds.action_type_mask[idx])).to(device=device, dtype=torch.bool),
        "entity_mask": torch.from_numpy(np.ascontiguousarray(ds.entity_mask[idx])).to(device=device, dtype=torch.bool),
        "card_active": torch.from_numpy(np.ascontiguousarray(ds.card_active[idx])).to(device=device, dtype=torch.long),
        "card_min": torch.from_numpy(np.ascontiguousarray(ds.card_min[idx])).to(device=device, dtype=torch.long),
        "card_max": torch.from_numpy(np.ascontiguousarray(ds.card_max[idx])).to(device=device, dtype=torch.long),
        "card_allowed": torch.from_numpy(np.ascontiguousarray(ds.card_allowed[idx])).to(device=device, dtype=torch.long),
        "card_forced": torch.from_numpy(np.ascontiguousarray(ds.card_forced[idx])).to(device=device, dtype=torch.long),
        "play_masks": torch.from_numpy(np.ascontiguousarray(ds.play_masks[idx])).to(device=device, dtype=torch.long),
        "play_feats": torch.from_numpy(np.ascontiguousarray(ds.play_feats[idx])).to(device=device, dtype=torch.float32),
        "play_counts": torch.from_numpy(np.ascontiguousarray(ds.play_counts[idx])).to(device=device, dtype=torch.long),
        "disc_masks": torch.from_numpy(np.ascontiguousarray(ds.disc_masks[idx])).to(device=device, dtype=torch.long),
        "disc_feats": torch.from_numpy(np.ascontiguousarray(ds.disc_feats[idx])).to(device=device, dtype=torch.float32),
        "disc_counts": torch.from_numpy(np.ascontiguousarray(ds.disc_counts[idx])).to(device=device, dtype=torch.long),
        "best_action_type": torch.from_numpy(np.ascontiguousarray(ds.best_action_type[idx])).to(device=device, dtype=torch.long),
        "best_entity_slot": torch.from_numpy(np.ascontiguousarray(ds.best_entity_slot[idx])).to(device=device, dtype=torch.long),
        "best_target_mask": torch.from_numpy(np.ascontiguousarray(ds.best_target_mask[idx])).to(device=device, dtype=torch.long),
        "best_card_mask": torch.from_numpy(np.ascontiguousarray(ds.best_card_mask[idx])).to(device=device, dtype=torch.long),
        "best_play_slot": torch.from_numpy(np.ascontiguousarray(ds.best_play_slot[idx])).to(device=device, dtype=torch.long),
        "best_disc_slot": torch.from_numpy(np.ascontiguousarray(ds.best_disc_slot[idx])).to(device=device, dtype=torch.long),
        "candidate_action_types": torch.from_numpy(np.ascontiguousarray(ds.candidate_action_types[idx])).to(device=device, dtype=torch.long),
        "candidate_entity_slots": torch.from_numpy(np.ascontiguousarray(ds.candidate_entity_slots[idx])).to(device=device, dtype=torch.long),
        "candidate_card_masks": torch.from_numpy(np.ascontiguousarray(ds.candidate_card_masks[idx])).to(device=device, dtype=torch.long),
        "candidate_target_masks": torch.from_numpy(np.ascontiguousarray(ds.candidate_target_masks[idx])).to(device=device, dtype=torch.long),
        "candidate_mean_pwin": torch.from_numpy(np.ascontiguousarray(ds.candidate_mean_pwin[idx])).to(device=device, dtype=torch.float32),
        "candidate_se_pwin": torch.from_numpy(np.ascontiguousarray(ds.candidate_se_pwin[idx])).to(device=device, dtype=torch.float32),
        "candidate_prior_logp": torch.from_numpy(np.ascontiguousarray(ds.candidate_prior_logp[idx])).to(device=device, dtype=torch.float32),
        "candidate_valid_mask": torch.from_numpy(np.ascontiguousarray(ds.candidate_valid_mask[idx])).to(device=device, dtype=torch.bool),
        "candidate_count": torch.from_numpy(np.ascontiguousarray(ds.candidate_count[idx])).to(device=device, dtype=torch.long),
        "candidate_final_score_ratio": torch.from_numpy(np.ascontiguousarray(ds.candidate_final_score_ratio[idx])).to(device=device, dtype=torch.float32),
        "is_accepted": torch.from_numpy(np.ascontiguousarray(ds.is_accepted[idx])).to(device=device, dtype=torch.bool),
        "groups": ds._slice_groups(idx, device, model),
        "categories": [str(ds.categories[int(i)]) for i in idx.tolist()],
    }
    if ds.physics_summary is not None:
        ps_dim = int(getattr(model, "physics_skip_dim", ds.physics_summary.shape[-1]))
        batch["physics_summary"] = torch.from_numpy(
            np.ascontiguousarray(ds.physics_summary[idx, :ps_dim])
        ).to(device=device, dtype=torch.float32)
    return batch


def run_audit(args: argparse.Namespace) -> dict:
    torch.set_num_threads(int(args.torch_threads))
    device = torch.device("cpu")
    ds = ExitDistillationDataset(args.dataset, exit_seed_max_index=7999)
    idx = _type_b_indices(ds)
    if int(args.max_samples) > 0 and idx.size > int(args.max_samples):
        idx = idx[: int(args.max_samples)]
    model, _cfg, *_ = load_token_checkpoint(
        args.checkpoint, device="cpu", use_ema=bool(args.use_ema)
    )
    model.eval()
    batch = _make_batch(ds, idx, model, device)
    cand_at = batch["candidate_action_types"]
    valid = batch["candidate_valid_mask"] & (
        torch.arange(cand_at.shape[1], device=device).unsqueeze(0)
        < batch["candidate_count"].unsqueeze(1)
    )
    n_types = int(batch["action_type_mask"].shape[-1])
    safe_cand = cand_at.clamp(0, n_types - 1)
    row_idx = torch.arange(cand_at.shape[0], device=device).unsqueeze(1).expand_as(cand_at)
    valid = valid & batch["action_type_mask"][row_idx, safe_cand]
    sell_mask = valid & (cand_at == 13)
    nonsell_mask = valid & (cand_at != 13)

    rows: list[dict] = []
    for tau in [float(x) for x in args.taus.split(",")]:
        with torch.no_grad():
            pi, log_pi, q_eff, _v = compute_gise_soft_target(
                batch,
                device=device,
                gise_tau=0.15,
                pwin_tie_score_ratio=True,
                pwin_tie_eps=1.0e-4,
                score_ratio_min_delta=0.02,
                score_ratio_tie_tau=tau,
            )
            ent = torch.where(valid, -pi * log_pi, torch.zeros_like(pi)).sum(-1)
            p_sell = (pi * sell_mask.float()).sum(-1)
            nonsell_pi = torch.where(nonsell_mask, pi, torch.zeros_like(pi))
            top1_nonsell = nonsell_pi.max(dim=-1).values
            top1_nonsell_share = (nonsell_pi.argmax(dim=-1) == pi.argmax(dim=-1)).float().mean()
        captured: dict[str, torch.Tensor] = {}

        def _hook(_mod, _inp, out):
            if isinstance(out, dict) and "policy_logits" in out:
                logits = out["policy_logits"]
                if logits.requires_grad:
                    logits.retain_grad()
                    captured["logits"] = logits

        model.zero_grad(set_to_none=True)
        handle = model.register_forward_hook(_hook)
        try:
            loss, _acc = compute_exit_ce_loss_and_acc(
                model,
                batch,
                device=device,
                loss_mode="gise_soft_kl",
                gise_tau=0.15,
                gise_hard_anchor_coef=0.25,
                gise_se_weight=False,
                pwin_tie_score_ratio=True,
                pwin_tie_eps=1.0e-4,
                score_ratio_min_delta=0.02,
                score_ratio_tie_tau=tau,
            )
            loss.backward()
        finally:
            handle.remove()
        logits_grad = captured["logits"].grad.detach().float()
        finite = bool(torch.isfinite(logits_grad).all() and torch.isfinite(loss))
        nan_count = int(torch.isnan(logits_grad).sum().item() + torch.isnan(loss).sum().item())
        inf_count = int(torch.isinf(logits_grad).sum().item() + torch.isinf(loss).sum().item())
        sell_grad = logits_grad[:, 13]
        # Mean gradient over legal non-sell candidate action types per row.
        nonsell_counts = nonsell_mask.float().sum(dim=-1).clamp(min=1.0)
        nonsell_grad = (
            torch.gather(
                logits_grad.unsqueeze(1).expand(-1, cand_at.shape[1], -1),
                2,
                safe_cand.unsqueeze(-1),
            ).squeeze(-1)
            * nonsell_mask.float()
        ).sum(dim=-1) / nonsell_counts
        gnorm = 0.0
        for p in model.parameters():
            if p.grad is not None:
                gnorm += float(p.grad.detach().float().pow(2).sum().item())
        gnorm = gnorm ** 0.5
        rows.append(
            {
                "tau": tau,
                "target_entropy_mean": round(float(ent.mean().item()), 6),
                "sell_joker_target_prob_mean": round(float(p_sell.mean().item()), 6),
                "top1_nonsell_prob_mean": round(float(top1_nonsell.mean().item()), 6),
                "top1_nonsell_share": round(float(top1_nonsell_share.item()), 6),
                "grad_sell_joker_pos_ratio": round(float((sell_grad > 0.0).float().mean().item()), 6),
                "grad_nonsell_neg_ratio": round(float((nonsell_grad < 0.0).float().mean().item()), 6),
                "grad_sell_joker_mean": round(float(sell_grad.mean().item()), 6),
                "grad_nonsell_mean": round(float(nonsell_grad.mean().item()), 6),
                "loss": round(float(loss.detach().item()), 6),
                "grad_norm": round(gnorm, 6),
                "finite": finite,
                "nan_count": nan_count,
                "inf_count": inf_count,
            }
        )
    return {
        "dataset": Path(args.dataset).name,
        "checkpoint": Path(args.checkpoint).name,
        "use_ema": bool(args.use_ema),
        "type_b_definition": (
            "category=combat_panic_sell, legal candidate pwin spread < 1e-4, "
            "best final_score_ratio - original(flag0) >= 0.02"
        ),
        "type_b_total_in_dataset": int(_type_b_indices(ds).size),
        "samples_used": int(idx.size),
        "rows": rows,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--taus", default="0.15,0.05,0.03")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--use-ema", action="store_true", default=True)
    parser.add_argument("--out", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = run_audit(args)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
