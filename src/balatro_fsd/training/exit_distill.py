"""v38a Public-State-Only ExIt Auxiliary CE Distillation helpers."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from balatro_fsd.review.postgame_review import (
    EXIT_TRAIN_PREFIX,
    FORBIDDEN_SEED_MARKERS,
    POINTER_ENTITY_ACTION_TYPES,
)
from balatro_fsd.training.policy_math import (
    masked_distribution,
    pointer_entity_log_prob_and_entropy,
)
from balatro_fsd.training.token_encoder import (
    GROUP_DIMS_V8,
    GROUP_MAX_SLOTS,
    NUM_CAT_FIELDS,
    TOKEN_GROUPS,
    TOKEN_SEQ_LEN,
)
from balatro_fsd.training.token_model import POINTER_ENTITY_SEQ_LEN

_ENTITY_ACTION_SET = frozenset(int(x) for x in POINTER_ENTITY_ACTION_TYPES)
_PTR_PLAY = 3
_PTR_DISCARD = 4


def compute_exit_beta(
    cycle_idx: int,
    *,
    beta_0: float,
    beta_final: float = 0.04,
    warmup_cycles: int = 10,
    anneal_cycles: int = 1200,
    prev_exit_acc: float | None = None,
    prev_sub_ent: float | None = None,
) -> float:
    """Compute ExIt CE coefficient with linear warmup, cosine anneal, and safety halving.

    - Warmup: linear ramp ``0.0 -> beta_0`` for ``cycle_idx < warmup_cycles``.
    - Cosine anneal: ``beta_0 -> beta_final`` over ``anneal_cycles`` after warmup.
    - Guard: halves ``beta`` when ``prev_exit_acc > 0.95`` or ``prev_sub_ent < 0.80``.
    """
    b0 = float(beta_0)
    bf = float(beta_final)
    if b0 <= 0.0:
        return 0.0
    c = max(0, int(cycle_idx))
    wc = max(0, int(warmup_cycles))
    ac = max(1, int(anneal_cycles))
    if wc > 0 and c < wc:
        beta = b0 * (float(c) / float(wc))
    else:
        t = min(1.0, max(0.0, float(c - wc) / float(ac)))
        beta = bf + 0.5 * (b0 - bf) * (1.0 + math.cos(math.pi * t))
    if (
        (prev_exit_acc is not None and math.isfinite(float(prev_exit_acc)) and float(prev_exit_acc) > 0.95)
        or (prev_sub_ent is not None and math.isfinite(float(prev_sub_ent)) and float(prev_sub_ent) < 0.80)
    ):
        beta *= 0.5
    return float(max(0.0, beta))


def _resolve_npz_path(path: str | Path) -> Path:
    p = Path(path)
    if p.suffix.lower() == ".npz":
        return p
    if p.suffix.lower() == ".jsonl":
        return p.with_suffix(".npz")
    return Path(str(p) + ".npz")


def _decode_action_type_mask_batch(mask_u32: np.ndarray, num_types: int = 17) -> np.ndarray:
    m = np.asarray(mask_u32, dtype=np.uint32).reshape(-1, 1)
    bits = np.arange(num_types, dtype=np.uint32).reshape(1, -1)
    return ((m >> bits) & np.uint32(1)) != 0


def _decode_entity_mask_batch(mask_u64: np.ndarray, seq_len: int = POINTER_ENTITY_SEQ_LEN) -> np.ndarray:
    m = np.asarray(mask_u64, dtype=np.uint64)
    if m.ndim == 2:
        bits = np.arange(seq_len, dtype=np.uint64).reshape(1, 1, -1)
        return ((m[:, :, None] >> bits) & np.uint64(1)) != 0
    return m.astype(bool, copy=False)


def _match_subset_slot(masks: np.ndarray, counts: np.ndarray, target_mask: int) -> int:
    cnt = int(counts)
    tgt = int(target_mask) & 0xFFFF
    for idx in range(min(cnt, int(masks.shape[0]))):
        if (int(masks[idx]) & 0xFFFF) == tgt:
            return idx
    return -1


class ExitDistillationDataset:
    """In-memory public-state-only ExIt counterfactual dataset loaded from NPZ."""

    def __init__(self, path: str | Path) -> None:
        npz_path = _resolve_npz_path(path)
        if not npz_path.exists():
            raise FileNotFoundError(f"ExIt dataset NPZ not found: {npz_path}")
        self.npz_path = npz_path
        with np.load(npz_path, allow_pickle=False) as payload:
            data = {k: payload[k] for k in payload.files}
        n = int(data["n_records"]) if "n_records" in data else int(data["global_obs"].shape[0])
        if n <= 0:
            raise ValueError(f"ExIt dataset has 0 records: {npz_path}")
        self.size = n

        # Enforce strict EXIT_TRAIN_ isolation on every loaded record.
        if "seed_ids" in data:
            for sid_raw in data["seed_ids"]:
                sid = str(sid_raw)
                if any(marker in sid for marker in FORBIDDEN_SEED_MARKERS):
                    raise ValueError(
                        f"Forbidden benchmark/holdout seed in ExIt dataset: {sid!r}"
                    )
                if not sid.startswith(EXIT_TRAIN_PREFIX):
                    raise ValueError(
                        f"ExIt dataset seed must start with {EXIT_TRAIN_PREFIX!r}: {sid!r}"
                    )

        self.global_obs = np.ascontiguousarray(data["global_obs"], dtype=np.float32)
        self.group_obs = np.ascontiguousarray(data["group_obs"], dtype=np.float32)
        cat_raw = np.ascontiguousarray(data["cat_ids"], dtype=np.int64)
        if cat_raw.ndim == 2:
            cat_raw = cat_raw.reshape(n, TOKEN_SEQ_LEN - 1, NUM_CAT_FIELDS)
        self.cat_ids = np.ascontiguousarray(cat_raw, dtype=np.int64)
        self.pad_mask = np.ascontiguousarray(data["pad_mask"], dtype=bool)
        self.physics_summary = (
            np.ascontiguousarray(data["physics_summary"], dtype=np.float32)
            if "physics_summary" in data
            else None
        )
        self.action_type_mask = _decode_action_type_mask_batch(data["action_type_mask"])
        self.entity_mask = _decode_entity_mask_batch(data["entity_mask"])
        self.card_active = np.ascontiguousarray(data["card_active"], dtype=np.int64)
        self.card_min = np.ascontiguousarray(data["card_min"], dtype=np.int64)
        self.card_max = np.ascontiguousarray(data["card_max"], dtype=np.int64)
        self.card_allowed = np.ascontiguousarray(data["card_allowed"], dtype=np.int64)
        self.card_forced = np.ascontiguousarray(data["card_forced"], dtype=np.int64)
        self.play_masks = np.ascontiguousarray(data["play_masks"], dtype=np.int64)
        self.play_feats = np.ascontiguousarray(data["play_feats"], dtype=np.float32)
        self.play_counts = np.ascontiguousarray(data["play_counts"], dtype=np.int64)
        self.disc_masks = np.ascontiguousarray(data["disc_masks"], dtype=np.int64)
        self.disc_feats = np.ascontiguousarray(data["disc_feats"], dtype=np.float32)
        self.disc_counts = np.ascontiguousarray(data["disc_counts"], dtype=np.int64)

        self.best_action_type = np.ascontiguousarray(data["best_action_type"], dtype=np.int64)
        self.best_entity_slot = np.ascontiguousarray(data["best_entity_slot"], dtype=np.int64)
        self.best_card_mask = np.ascontiguousarray(data["best_card_mask"], dtype=np.int64)
        self.best_target_mask = np.ascontiguousarray(data["best_target_mask"], dtype=np.int64)

        best_play_slot = np.full(n, -1, dtype=np.int64)
        best_disc_slot = np.full(n, -1, dtype=np.int64)
        for i in range(n):
            at = int(self.best_action_type[i])
            if at == _PTR_PLAY:
                best_play_slot[i] = _match_subset_slot(
                    self.play_masks[i], self.play_counts[i], int(self.best_card_mask[i])
                )
            elif at == _PTR_DISCARD:
                best_disc_slot[i] = _match_subset_slot(
                    self.disc_masks[i], self.disc_counts[i], int(self.best_card_mask[i])
                )
        self.best_play_slot = best_play_slot
        self.best_disc_slot = best_disc_slot
        self.categories = (
            [str(c) for c in data["categories"]] if "categories" in data else []
        )

    def _slice_groups(
        self, idx: np.ndarray, device: torch.device, model: Any
    ) -> list[torch.Tensor]:
        token_groups = tuple(getattr(model, "token_groups", TOKEN_GROUPS))
        group_max_slots = getattr(model, "group_max_slots", GROUP_MAX_SLOTS)
        group_dims = getattr(model, "group_dims", GROUP_DIMS_V8)
        flat = self.group_obs[idx]
        groups: list[torch.Tensor] = []
        offset = 0
        for name in token_groups:
            slots = int(group_max_slots[name])
            dim = int(group_dims[name])
            width = slots * dim
            chunk = flat[:, offset : offset + width].reshape(len(idx), slots, dim)
            groups.append(
                torch.from_numpy(np.ascontiguousarray(chunk)).to(
                    device=device, dtype=torch.float32
                )
            )
            offset += width
        return groups

    def sample_batch(
        self,
        batch_size: int,
        *,
        device: torch.device,
        rng: np.random.Generator,
        model: Any,
    ) -> dict[str, torch.Tensor]:
        bsz = min(max(1, int(batch_size)), self.size)
        if bsz == self.size:
            idx = np.arange(self.size, dtype=np.int64)
        else:
            idx = rng.choice(self.size, size=bsz, replace=False).astype(np.int64)
        batch: dict[str, torch.Tensor] = {
            "global": torch.from_numpy(np.ascontiguousarray(self.global_obs[idx])).to(
                device=device, dtype=torch.float32
            ),
            "cat_ids": torch.from_numpy(np.ascontiguousarray(self.cat_ids[idx])).to(
                device=device, dtype=torch.long
            ),
            "pad_mask": torch.from_numpy(np.ascontiguousarray(self.pad_mask[idx])).to(
                device=device, dtype=torch.bool
            ),
            "action_type_mask": torch.from_numpy(
                np.ascontiguousarray(self.action_type_mask[idx])
            ).to(device=device, dtype=torch.bool),
            "entity_mask": torch.from_numpy(
                np.ascontiguousarray(self.entity_mask[idx])
            ).to(device=device, dtype=torch.bool),
            "card_active": torch.from_numpy(
                np.ascontiguousarray(self.card_active[idx])
            ).to(device=device, dtype=torch.long),
            "card_min": torch.from_numpy(
                np.ascontiguousarray(self.card_min[idx])
            ).to(device=device, dtype=torch.long),
            "card_max": torch.from_numpy(
                np.ascontiguousarray(self.card_max[idx])
            ).to(device=device, dtype=torch.long),
            "card_allowed": torch.from_numpy(
                np.ascontiguousarray(self.card_allowed[idx])
            ).to(device=device, dtype=torch.long),
            "card_forced": torch.from_numpy(
                np.ascontiguousarray(self.card_forced[idx])
            ).to(device=device, dtype=torch.long),
            "play_masks": torch.from_numpy(
                np.ascontiguousarray(self.play_masks[idx])
            ).to(device=device, dtype=torch.long),
            "play_feats": torch.from_numpy(
                np.ascontiguousarray(self.play_feats[idx])
            ).to(device=device, dtype=torch.float32),
            "play_counts": torch.from_numpy(
                np.ascontiguousarray(self.play_counts[idx])
            ).to(device=device, dtype=torch.long),
            "disc_masks": torch.from_numpy(
                np.ascontiguousarray(self.disc_masks[idx])
            ).to(device=device, dtype=torch.long),
            "disc_feats": torch.from_numpy(
                np.ascontiguousarray(self.disc_feats[idx])
            ).to(device=device, dtype=torch.float32),
            "disc_counts": torch.from_numpy(
                np.ascontiguousarray(self.disc_counts[idx])
            ).to(device=device, dtype=torch.long),
            "best_action_type": torch.from_numpy(
                np.ascontiguousarray(self.best_action_type[idx])
            ).to(device=device, dtype=torch.long),
            "best_entity_slot": torch.from_numpy(
                np.ascontiguousarray(self.best_entity_slot[idx])
            ).to(device=device, dtype=torch.long),
            "best_target_mask": torch.from_numpy(
                np.ascontiguousarray(self.best_target_mask[idx])
            ).to(device=device, dtype=torch.long),
            "best_play_slot": torch.from_numpy(
                np.ascontiguousarray(self.best_play_slot[idx])
            ).to(device=device, dtype=torch.long),
            "best_disc_slot": torch.from_numpy(
                np.ascontiguousarray(self.best_disc_slot[idx])
            ).to(device=device, dtype=torch.long),
        }
        batch["groups"] = self._slice_groups(idx, device, model)  # type: ignore[assignment]
        if self.physics_summary is not None:
            ps_dim = int(getattr(model, "physics_skip_dim", self.physics_summary.shape[-1]))
            batch["physics_summary"] = torch.from_numpy(
                np.ascontiguousarray(self.physics_summary[idx, :ps_dim])
            ).to(device=device, dtype=torch.float32)
        return batch


def compute_exit_ce_loss_and_acc(
    model: Any,
    batch: dict[str, Any],
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Public-State-Only fp32 masked CE loss and greedy accuracy on ExIt batch.

    Strictly passes ``privileged=None`` so privileged critic heads receive zero signal.
    """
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

        play_active = (safe_at == _PTR_PLAY) & (best_play_slot >= 0) & (play_counts > 0)
        disc_active = (safe_at == _PTR_DISCARD) & (best_disc_slot >= 0) & (disc_counts > 0)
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
            s_valid = (
                torch.arange(s_logits.shape[1], device=device).unsqueeze(0)
                < cnt_a.unsqueeze(1)
            )
            s_logp = F.log_softmax(s_logits.masked_fill(~s_valid, -1e9), dim=-1)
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
    safe_lp = torch.where(valid_row, total_lp, torch.zeros_like(total_lp))
    exit_ce = -safe_lp.sum() / valid_row.float().sum().clamp(min=1.0)
    exit_acc = (correct & valid_row).float().sum() / valid_row.float().sum().clamp(min=1.0)
    return exit_ce, exit_acc
