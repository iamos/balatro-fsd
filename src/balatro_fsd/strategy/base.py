"""Pluggable strategic policy Protocol and Python-side UXGuard gate."""

from __future__ import annotations

from typing import Any, Protocol

from balatro_fsd.schema import ActionDecision, OperationMode, PhaseKind


class StrategyPolicy(Protocol):
    """Interface shared by heuristic, local System 1 API, and MLX/PyTorch RL backends."""

    @property
    def name(self) -> str: ...

    def decide(
        self,
        snapshot: dict[str, Any],
        mask: dict[str, Any],
        mode: OperationMode = OperationMode.FSD,
    ) -> ActionDecision: ...


class UXGuard:
    """Client-side mode authority gate mirroring `balatro-infer::DecisionEngine`."""

    COMBAT_OPS = frozenset({"PlayHand", "Discard", "SwapJokersRight", "SwapJokersLeft"})

    @classmethod
    def apply_mode_gate(cls, decision: ActionDecision, phase: PhaseKind) -> ActionDecision:
        if decision.mode == OperationMode.ADVISOR:
            decision.should_execute = False
        elif decision.mode == OperationMode.AUTOPILOT:
            op = decision.action[0] if decision.action else None
            decision.should_execute = phase == PhaseKind.SELECTING_HAND and op in cls.COMBAT_OPS
        else:
            decision.should_execute = decision.action is not None
        return decision
