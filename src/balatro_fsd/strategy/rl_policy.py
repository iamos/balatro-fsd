"""Pluggable RL StrategyPolicy implementation backed by BalatroEntityTokenTransformer."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch

from balatro_fsd.schema import (
    SCHEMA_VERSION,
    ActionDecision,
    ActionProposal,
    OperationMode,
    PhaseKind,
)
from balatro_fsd.strategy.base import UXGuard
from balatro_fsd.training.encoder import (
    ENTITY_DIM,
    GLOBAL_DIM,
    MAX_ENTITIES,
    encode_hybrid_obs_and_mask,
    macro_id_to_action,
)
from balatro_fsd.training.token_encoder import TOKEN_GROUPS, encode_entity_tokens
from balatro_fsd.training.token_model import (
    BalatroEntityTokenTransformer,
    model_kwargs_from_config,
)
from balatro_fsd.training.token_online import slice_token_inputs_for_model


def _boss_impact_for_snapshot(snap: dict[str, Any]) -> dict[str, Any] | None:
    try:
        from balatro_fsd._native import estimate_boss_impact_json

        return json.loads(estimate_boss_impact_json(json.dumps(snap)))
    except Exception:
        return None


class TokenTransformerPolicy:
    """Wrapper around an entity-token Transformer emitting canonical `ActionDecision` payloads."""

    SOLVER_START = GLOBAL_DIM + MAX_ENTITIES * ENTITY_DIM

    def __init__(self, checkpoint_path: str | Path, device: str | None = None) -> None:
        if device is None:
            device = "cpu"
        self.device = torch.device(device)
        ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
        cfg = ckpt.get("config", {})
        self.config = dict(cfg)
        self.model = BalatroEntityTokenTransformer(
            **model_kwargs_from_config(cfg, dropout=0.0, use_bf16_autocast=False)
        )
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device)
        self.model.eval()

    @property
    def name(self) -> str:
        return "entity-token-transformer"

    def decide(
        self,
        snapshot: dict[str, Any],
        mask: dict[str, Any],
        mode: OperationMode = OperationMode.FSD,
        combat: dict[str, Any] | None = None,
    ) -> ActionDecision:
        t0 = time.perf_counter()
        obs_vec, amask = encode_hybrid_obs_and_mask(snapshot, mask, combat)
        payload = encode_entity_tokens(
            snapshot,
            global_feats=obs_vec[:GLOBAL_DIM],
            solver_feats=obs_vec[self.SOLVER_START : self.SOLVER_START + 4],
            boss_impact=_boss_impact_for_snapshot(snapshot),
        )
        with torch.no_grad():
            g_t = torch.tensor([payload["global"]], dtype=torch.float32, device=self.device)
            groups_t = [
                torch.tensor([payload["groups"][name]], dtype=torch.float32, device=self.device)
                for name in TOKEN_GROUPS
            ]
            cat_t = torch.tensor([payload["cat_ids"]], dtype=torch.long, device=self.device)
            pad_t = torch.tensor([payload["pad_mask"]], dtype=torch.bool, device=self.device)
            m_t = torch.tensor([amask], dtype=torch.bool, device=self.device)
            g_t, groups_t, cat_t, pad_t = slice_token_inputs_for_model(
                self.model, g_t, groups_t, cat_t, pad_t
            )
            out = self.model(g_t, groups_t, cat_t, pad_t)
            logits = out["policy_logits"].masked_fill(~m_t, -1e9)
            probs = torch.softmax(logits, dim=-1)[0]
            p_win = float(torch.sigmoid(out["p_win_logit"][0]).item())
            ante_pred = float(out["ante_pred"][0].item())

        legal_ids = [i for i, ok in enumerate(amask) if ok]
        proposals: list[ActionProposal] = []
        chosen_action: list[Any] | None = None
        if legal_ids:
            ranked = sorted(legal_ids, key=lambda i: float(probs[i].item()), reverse=True)
            for rank_idx, macro_id in enumerate(ranked[:3]):
                act, label = macro_id_to_action(macro_id, snapshot, mask)
                if rank_idx == 0:
                    chosen_action = act
                proposals.append(
                    ActionProposal(
                        action=act,
                        score=ante_pred,
                        prob=float(probs[macro_id].item()),
                        label=label,
                    )
                )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        decision = ActionDecision(
            schema_version=SCHEMA_VERSION,
            mode=mode,
            should_execute=False,
            action=chosen_action,
            proposals=proposals,
            expected_score=float(combat.get("expected_score")) if combat else None,
            p_win=p_win,
            latency_ms=latency_ms,
            source=self.name,
        )
        return UXGuard.apply_mode_gate(decision, PhaseKind(snapshot["phase"]))
