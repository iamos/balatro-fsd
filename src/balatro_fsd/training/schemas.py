"""Typed schemas for training, evaluation, and diagnostics payloads.

These ``TypedDict`` and ``dataclass`` contracts formalize high-risk ``dict[str, Any]``
boundaries (trainer update summaries, 15-deck evaluation reports, and steering/diagnostic
telemetry) without altering runtime JSON keys or serialization formats.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NotRequired, TypedDict


class PPOUpdateSummary(TypedDict, total=False):
    """Summary dictionary returned by ``ppo_update`` after one cycle."""

    policy_loss: float
    value_loss: float
    entropy: float
    subset_entropy: float
    approx_kl: float
    clipfrac: float
    explained_variance: float
    pre_ev: float
    grad_norm: float
    kl_beta: float
    shop_ent_mult: float
    subset_ent_coef: float
    n_samples: int
    n_minibatches: int
    staleness_kl: float
    pwin_calib_ece: float
    pwin_calib_ece_g: float
    pwin_calib_valid: int
    aux_econ_loss: float
    run_foresight_loss: float
    l2_init_shrink: float
    readout_cov_loss: float
    query_readout_cov_loss: float


class PPOTrainerRunConfig(TypedDict, total=False):
    """Typed subset of trainer configuration persisted to checkpoint/summary metadata."""

    obs_version: str
    policy_head_mode: str
    enable_subset_scorer: bool
    critic_mode: str
    critic_vmin: float
    critic_vmax: float
    d_model: int
    num_layers: int
    nhead: int
    dim_feedforward: int
    use_physics_skip: bool
    physics_skip_dim: int
    physics_summary_version: int
    checkpoint_schema_version: int
    deck_mixture: str
    stake_mix: str
    reward_mode: str


class DeckEvalSummary(TypedDict, total=False):
    """Per-deck evaluation summary payload."""

    deck: str
    stake: int
    n_games: int
    wins: int
    win_rate: float
    avg_ante: float
    refused_actions: int
    softlocks: int
    hl1_fatal: int
    missed_oneshot_total: int
    death_buckets: dict[str, int]
    latency_p95_ms: float


class MultiDeckEvalSummary(TypedDict, total=False):
    """15-deck aggregate evaluation summary payload."""

    checkpoint: str
    n_decks: int
    total_games: int
    total_wins: int
    win_rate: float
    avg_ante: float
    min_win_rate: float
    median_win_rate: float
    max_win_rate: float
    weak3: list[dict[str, Any]]
    top3: list[dict[str, Any]]
    refused_actions: int
    softlocks: int
    per_deck: dict[str, DeckEvalSummary]


class SteeringCyclePayload(TypedDict, total=False):
    """Per-cycle steering/diagnostics telemetry record written to JSONL."""

    cycle: int
    global_cycle: int
    lr: float
    beta: float
    s_per_cyc: float
    collect_s: float
    update_s: float
    pre_ev: float
    staleness_kl: float
    sub_ent: float
    shop_ent_mult: float
    cls_e90: float
    cls_to_pool_ratio: float
    dormant_pct_mean: float
    module_grad_norms: dict[str, float]
    module_update_ratios: dict[str, float]
    fresh_episodes: int
    replay_episodes: int
    fdr_summary: NotRequired[dict[str, Any]]


@dataclass(frozen=True, slots=True)
class CheckpointValidationReport:
    """Result of validating a loaded checkpoint against schema and key-count contracts."""

    path: str
    n_keys: int
    schema_version: int
    obs_version: str
    has_ema: bool
    ok: bool
    missing_keys: tuple[str, ...] = ()
    unexpected_keys: tuple[str, ...] = ()


__all__ = [
    "CheckpointValidationReport",
    "DeckEvalSummary",
    "MultiDeckEvalSummary",
    "PPOTrainerRunConfig",
    "PPOUpdateSummary",
    "SteeringCyclePayload",
]
