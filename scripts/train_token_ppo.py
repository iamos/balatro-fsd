#!/usr/bin/env python3
"""CLI entrypoint for online entity-token Transformer PPO training.

Core implementation lives in `balatro_fsd.training.{hardware,native_collector,ppo_trainer}`.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

_REPO_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

from balatro_fsd.cli_presets import (  # noqa: E402
    FIGHTING_SPIRIT_DEFAULTS,
    STANDARD_DEFAULTS,
    TRAIN_PRESET_NAMES,
    TRAIN_SCRIPT,
    effective_config_json,
    parse_args_with_preset,
)
from balatro_fsd.training.hardware import *  # noqa: F401,F403
from balatro_fsd.training.hardware import _probe_cuda_microbatch, _read_sysctl_int
from balatro_fsd.training.native_collector import *  # noqa: F401,F403
from balatro_fsd.training.native_collector import (
    _STAKE_BUCKET_KEYS,
    _empty_stake_bucket_totals,
    _stake_bucket_totals,
    _stake_cycle_telemetry,
)
from balatro_fsd.review.postgame_review import EXIT_TRAIN_MAX_INDEX
from balatro_fsd.review.postmortem import validate_postmortem_seed  # noqa: E402
from balatro_fsd.training.obs_versions import (  # noqa: E402
    DEFAULT_OBS_VERSION,
    OBS_VERSION_CHOICES,
)
from balatro_fsd.training.token_encoder import (
    PHYSICS_SUMMARY_DIM,
    PHYSICS_SUMMARY_VERSION_H3,
    PHYSICS_SUMMARY_VERSION_LEGACY,
)
from balatro_fsd.training.ppo_trainer import *  # noqa: F401,F403
from balatro_fsd.training.ppo_trainer import (
    ASYNC_PREFETCH_MODES,
    DEFAULT_ASYNC_MAX_POLICY_LAG_CYCLES,
    DEFAULT_ASYNC_PREFETCH_MODE,
    DEFAULT_PUBLIC_BASELINE_SOURCE,
    PUBLIC_BASELINE_SOURCES,
    _checkpoint_stats_scale_bits,
    _save_cycle_checkpoint,
    _score_and_select_active_subsets,
    _sparse_subset_log_prob_and_entropy,
    validate_async_prefetch_args,
    validate_run_foresight_args,
    validate_l2_init_coef_arg,
    validate_macro_gate_lr_mult_arg,
    validate_public_baseline_source_args,
    validate_query_readout_cov_coef_arg,
    validate_readout_cov_coef_arg,
    validate_v42_gate_lr_arg,
    validate_weight_decay_arg,
    validate_wth_cli_args,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["ppo"],
        default="ppo",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--obs-version",
        choices=OBS_VERSION_CHOICES,
        default=DEFAULT_OBS_VERSION,
        help=(
            "Entity-token observation layout version (default v7; v8_physics adds physics "
            "features; v9_all_deck appends 15-deck identity/rules; v10_zero_drop appends "
            "F2/F3/F8 public ability/pack/orbital fields; v11_zero_drop_p2 appends "
            "F6 round/usage scalars and F10 last_tarot_planet one-hot)."
        ),
    )
    parser.add_argument(
        "--deck",
        default="b_red",
        help="Deck/back center key for native rollouts (default b_red, e.g. b_erratic, b_black).",
    )
    parser.add_argument(
        "--back",
        default=None,
        help="Optional back center alias overriding --deck (default None -> use --deck).",
    )
    parser.add_argument(
        "--policy-head-mode",
        choices=["phase_multi", "pointer_v1"],
        default=str(STANDARD_DEFAULTS["policy_head_mode"]),
        help=(
            "Policy head architecture: phase_multi (legacy 36-macro heads) or "
            f"pointer_v1 (17-way action type + entity pointer + hand-card target pointer; "
            f"implies --enable-subset-scorer for Play/Discard; default "
            f"{STANDARD_DEFAULTS['policy_head_mode']})."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help=(
            "Optional resume/init token checkpoint. When omitted, "
            "a fresh random-init 4L d=256 model is created."
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/entity_token_2l_online.pt"),
        help="Checkpoint output for critic/ppo stages (summary JSON path for dryrun if --summary-out unset).",
    )
    parser.add_argument("--summary-out", type=Path, default=None)
    parser.add_argument(
        "--steering-log",
        type=Path,
        default=None,
        help=(
            "Optional JSONL path for CPU-only rollout steering telemetry "
            "(default: <out>.steering.jsonl during PPO)."
        ),
    )
    parser.add_argument("--reward-config", type=Path, default=Path("configs/v15_transformer.json"))
    parser.add_argument(
        "--reward-mode",
        choices=[
            "v1",
            "v2",
            "pure_win",
            "pure_progress_win",
            "convex_progress_win",
        ],
        default="v2",
        help=(
            "Native reward mode (pure_win = +1 only on Ante-8 win transition, -1 refused; "
            "pure_progress_win = +0.03 per blind clear + +1.0 on Ante-8 win, -1 refused, "
            "all other shaping 0.0; convex_progress_win = pure-physics convex blind-clear "
            "credit c*(b/24)^2 with b=(ante-1)*3+slot, +1.0 on Ante-8 win, log-scaled "
            "partial loss credit <=0.95*r_clear(b), -1 refused, all other shaping 0.0)."
        ),
    )
    parser.add_argument("--seed-prefix", default="TOKEN_TRAIN_")
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reset-seed", action="store_true")
    parser.add_argument(
        "--hard-seeds",
        type=Path,
        default=None,
        help="Optional file of hard seed strings replayed every 4th episode (25%% mix).",
    )
    parser.add_argument(
        "--kl-anchor-checkpoint",
        type=Path,
        default=None,
        help=(
            "Optional token Transformer checkpoint used as a frozen Moving KL Anchor "
            "(Iterative Self-KL) instead of obs_v4 teacher logits."
        ),
    )
    parser.add_argument("--stake", type=int, default=1)
    parser.add_argument(
        "--stake-mix",
        dest="stake_mixture",
        type=str,
        default=None,
        help=(
            "Optional per-episode stake sampling mixture for critic/ppo rollouts, e.g. "
            "'1:0.30,2-7:0.50,8:0.20' (White 30%% / Mid 50%% / Gold 20%%). "
            "Omit for fixed --stake."
        ),
    )
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument(
        "--stop-on-win",
        action="store_true",
        help=(
            "End critic/ppo episodes at the Ante-8 win transition instead of playing "
            "Endless (default off keeps legacy full-Endless episodes)."
        ),
    )
    parser.add_argument(
        "--allow-endless-pwin-label",
        action="store_true",
        help=(
            "Opt-in override allowing --use-p-win-head without --stop-on-win "
            "(by default fail-fast to prevent Endless deaths mislabeling Ante-8 wins as 0)."
        ),
    )
    parser.add_argument(
        "--optimize-order",
        action="store_true",
        help=(
            "Enable pure-physics execution-time joker/card order optimization in "
            "NativeHybridVecEnv (default off preserves legacy behavior)."
        ),
    )
    parser.add_argument(
        "--use-physics-skip",
        action="store_true",
        help=(
            "Enable v34 Rust physics_summary direct skip connection into split Macro/Value "
            "heads (default off preserves v32/v33 0-ULP compatibility)."
        ),
    )
    parser.add_argument(
        "--use-nonlinear-physics-skip",
        action="store_true",
        help=(
            "Enable v36a 2-layer zero-init Residual MLP over physics_summary(64d) "
            "added to linear physics-skip outputs (default off = 0-ULP legacy)."
        ),
    )
    parser.add_argument(
        "--use-context-conditioned-physics-skip",
        action="store_true",
        help=(
            "Enable v36b zero-init FiLM context conditioning (from public 256d CLS) "
            "inside PhysicsSkipResidualMLP (default off = 0-ULP v36a)."
        ),
    )
    parser.add_argument(
        "--use-aux-survival-head",
        action="store_true",
        help=(
            "Enable v36b training-only 2-logit auxiliary survival head "
            "(clear_blind, survive_next_ante) attached to cls_out."
        ),
    )
    parser.add_argument(
        "--aux-survival-coef",
        type=float,
        default=0.0,
        help=(
            "Weight for fp32 masked BCE auxiliary survival loss "
            "(default 0.0 = OFF; v36b uses 0.08)."
        ),
    )
    parser.add_argument("--aux-econ-coef", type=float, default=0.0,
                        help="Training-only aux econ head coef (0=OFF).")
    parser.add_argument(
        "--run-foresight-coef",
        "--katago-aux-coef",  # DEPRECATED alias (24h Phase B compat)
        type=float,
        default=0.0,
        help="Standalone training-only RunForesightHead loss coef (default 0.0 = exact 0-ULP no-op; 0 model keys).",
    )
    parser.add_argument(
        "--run-foresight-trunk-grad-scale",
        "--katago-aux-trunk-grad-scale",  # DEPRECATED alias (24h Phase B compat)
        type=float,
        default=0.15,
        help="Gradient scale into trunk from RunForesightHead (0.0 detaches input; default 0.15).",
    )
    parser.add_argument(
        "--pwin-game-weighted",
        action="store_true",
        help="Weight online p_win_calib_head BCE and ECE by 1/ep_len per completed episode (default off = 0-ULP no-op).",
    )
    parser.add_argument(
        "--use-p-win-head",
        action="store_true",
        help=(
            "Enable v37a decoupled undiscounted (gamma=1.0) p_win_calib_head "
            "for true calibrated win-probability prediction (val_ece_pwin)."
        ),
    )
    parser.add_argument(
        "--p-win-coef",
        type=float,
        default=0.0,
        help=(
            "Weight for fp32 masked BCE undiscounted p_win loss "
            "(default 0.0 = OFF; v37a uses 0.25)."
        ),
    )
    parser.add_argument(
        "--use-mean-pool-readout-skip",
        action="store_true",
        help=(
            "Enable v37a zero-init LayerNorm + Linear masked mean_pool readout skip "
            "into policy and value head inputs (0-ULP warm-start)."
        ),
    )
    parser.add_argument(
        "--use-l2-readout-skip",
        action="store_true",
        help=(
            "Enable v37b zero-init LayerNorm + Linear masked mean_pool readout skip "
            "from pre-collapse Layer 2 into policy, value, and p_win head inputs."
        ),
    )
    parser.add_argument(
        "--use-phase-readout-adapter",
        action="store_true",
        help=(
            "Enable opt-in zero-init phase-separated (combat vs shop) residual readout "
            "adapter over [LN(mean_pool_L3), LN(mean_pool_L2)] into policy and value "
            "head inputs (0-ULP warm-start compatible, default OFF)."
        ),
    )
    parser.add_argument(
        "--use-v41-cls-readout",
        action="store_true",
        help=(
            "Enable v41-1 multi-level CLS+mean_pool readout residual head "
            "(default OFF)."
        ),
    )
    parser.add_argument(
        "--v41-cls-readout-init-std",
        type=float,
        default=None,
        help=(
            "Initialization std for v41_cls_readout_proj weight (default None uses "
            "model default; 0.0 provides 0-shock warm-start from legacy checkpoints)."
        ),
    )
    parser.add_argument(
        "--use-v41-new-feature-adapter",
        action="store_true",
        help=(
            "Enable v41-1 direct residual adapters for v10/v11 appended feature "
            "columns (default OFF)."
        ),
    )
    parser.add_argument(
        "--v41-new-feature-init-std",
        type=float,
        default=None,
        help=(
            "Initialization std for v41 direct new-feature adapter weights "
            "(default None uses model default; 0.0 provides 0-shock warm-start)."
        ),
    )
    parser.add_argument(
        "--v41-adapter-lr-mult",
        type=float,
        default=1.0,
        help=(
            "Optimizer LR multiplier for v41_cls_readout_* and new_feat_* adapter "
            "parameters (default 1.0 = shared; V41 uses 5.0 = 7.5e-6 at base 1.5e-6)."
        ),
    )
    parser.add_argument(
        "--v42-readout-mode",
        type=str,
        choices=("legacy", "replace", "direct_pool_replace", "balance_gate"),
        default=None,
        help=(
            "V42 readout mode override: legacy (L3[0] + pooled residual), "
            "replace/direct_pool_replace (pooled only), or balance_gate "
            "(convex sigmoid gate). Default None preserves checkpoint config "
            "(fresh models default to legacy)."
        ),
    )
    parser.add_argument(
        "--v42-readout-gate-init",
        type=float,
        default=None,
        help=(
            "Initial logit value for v42_readout_gate in balance_gate mode "
            "(default None preserves checkpoint config; fresh default -2.0)."
        ),
    )
    parser.add_argument(
        "--reinit-v42-readout",
        action="store_true",
        default=False,
        help=(
            "Opt-in: reinitialize V42 readout projection/gate when warm-starting "
            "a segment (must only be set on start segment, never on seg2+ resume)."
        ),
    )
    parser.add_argument(
        "--v42-decoupled-readout",
        action="store_true",
        default=False,
        help=(
            "Opt-in V42-R3: split the shared v41_cls_readout_proj into separate "
            "pol_readout_proj / val_readout_proj and per-channel Policy/Value "
            "balance gates (auto-enables use_v41_cls_readout; default OFF)."
        ),
    )
    parser.add_argument(
        "--use-v42-layer-fused-pma",
        action="store_true",
        default=False,
        help=(
            "Opt-in V42-R1: Learnable L0..L3 Layer-Mix + decoupled multi-query "
            "Policy/Value PMA readout (default OFF)."
        ),
    )
    parser.add_argument(
        "--v42-pma-pol-queries",
        type=int,
        default=4,
        help="Number of Policy PMA queries when --use-v42-layer-fused-pma is ON (default 4).",
    )
    parser.add_argument(
        "--v42-pma-val-queries",
        type=int,
        default=4,
        help="Number of Value PMA queries when --use-v42-layer-fused-pma is ON (default 4).",
    )
    parser.add_argument(
        "--v43-val-l3-grad-scale",
        type=float,
        default=None,
        help=(
            "Opt-in V43: scale critic/p_win gradients flowing into encoder L3 "
            "(in [0.0, 1.0]; 0.0 isolates L3 from critic rank collapse; default "
            "None preserves checkpoint config or 1.0 for fresh init)."
        ),
    )
    parser.add_argument(
        "--use-v43-phase-routed-pma",
        action="store_true",
        default=False,
        help=(
            "Opt-in V43: use separate Combat vs Shop Policy PMA query parameters "
            "(requires --use-v42-layer-fused-pma; default OFF)."
        ),
    )
    parser.add_argument(
        "--use-v43-combat-macro-gate",
        action="store_true",
        default=False,
        help=(
            "Opt-in V43: add zero-init residual physics-margin MLP gate on combat "
            "pointer action-type logits (requires pointer_v1 + split phase heads "
            "+ physics skip; default OFF)."
        ),
    )
    parser.add_argument(
        "--use-deck-stake-film",
        action="store_true",
        default=False,
        help=(
            "Opt-in zero-init DeckStakeFiLM modulating policy/value readout from "
            "stake + 5 stake flags + 15 deck one-hots + 6 deck-rule scalars "
            "(27 dims; requires global_token_dim >= 211; 0-ULP warm-start compatible)."
        ),
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=4,
        help="Transformer encoder layer count for fresh init (default: 4).",
    )
    parser.add_argument(
        "--d-model",
        type=int,
        default=256,
        help="Transformer hidden dimension for fresh init (default: 256).",
    )
    parser.add_argument(
        "--nhead",
        type=int,
        default=4,
        help="Transformer attention head count for fresh init (default: 4).",
    )
    parser.add_argument(
        "--dim-feedforward",
        type=int,
        default=1024,
        help="Transformer FFN dimension for fresh init (default: 1024).",
    )
    parser.add_argument(
        "--checkpoint-schema-version",
        type=int,
        default=1,
        choices=(1, 2),
        help=(
            "Checkpoint architecture schema version for fresh init "
            "(1=legacy 4L min(2,N-1) tap; 2=dynamic N-2 tap for 6L+ scale-up)."
        ),
    )
    parser.add_argument(
        "--v42-backbone-lr-mult",
        type=float,
        default=1.0,
        help=(
            "Optimizer LR multiplier for encoder/input projection backbone "
            "parameters (must be finite and >= 0.0; 0.0 freezes backbone; default 1.0)."
        ),
    )
    parser.add_argument(
        "--v42-head-lr-mult",
        type=float,
        default=1.0,
        help=(
            "Optimizer LR multiplier for policy/subset/value head parameters "
            "(must be finite and > 0.0; default 1.0)."
        ),
    )
    parser.add_argument(
        "--v42-gate-lr",
        type=float,
        default=None,
        help=(
            "Opt-in absolute AdamW LR for V42 readout gate parameters "
            "(v42_readout_gate / v42_pol_readout_gate / v42_val_readout_gate) "
            "in a dedicated weight-decay=0 group; default None keeps gates in "
            "the existing v41_adapter group (non-regressive)."
        ),
    )
    parser.add_argument(
        "--v42-apply-asymmetric-sp",
        action="store_true",
        default=False,
        help=(
            "Opt-in V42-R2: apply 3-tier asymmetric Shrink-and-Perturb at "
            "training startup with partial Adam state reset, EMA sync, and "
            "critic warmup >= 3 updates."
        ),
    )
    parser.add_argument(
        "--v42-sp-l0-2-lambda",
        type=float,
        default=1.0,
        help="V42-R2 asymmetric S&P lambda for L0..L2 & input projections [0, 1].",
    )
    parser.add_argument(
        "--v42-sp-l3-val-lambda",
        type=float,
        default=0.75,
        help="V42-R2 asymmetric S&P lambda for L3 & value readout/head [0, 1].",
    )
    parser.add_argument(
        "--v42-sp-pol-lambda",
        type=float,
        default=0.95,
        help="V42-R2 asymmetric S&P lambda for policy readout/head [0, 1].",
    )
    parser.add_argument(
        "--v42-sp-seed",
        type=int,
        default=0,
        help="Deterministic CPU seed for V42-R2 asymmetric S&P initialization.",
    )
    parser.add_argument(
        "--deck-mixture",
        type=str,
        default=None,
        help=(
            "Optional multi-deck sampling mixture (e.g. "
            "'b_red:0.4,b_blue:0.15,...'); default None uses single --deck."
        ),
    )
    parser.add_argument(
        "--fdr-weighted-selection",
        action="store_true",
        default=False,
        help=(
            "Enable opt-in PLR weighted FDR snapshot selection "
            "(weight = (max(priority, 0) + 1) * (1 + staleness))."
        ),
    )
    parser.add_argument(
        "--use-mc-pwin-advantage",
        action="store_true",
        help=(
            "Enable v37b phantom-free undiscounted MC advantage A_t = outcome_t - sg(p_win) "
            "for completed episodes (0 on truncated rollout tails)."
        ),
    )
    parser.add_argument(
        "--mc-pwin-adv-max-ece",
        type=float,
        default=None,
        help=(
            "Calibration gate max ECE for --use-mc-pwin-advantage (default None = "
            "internal PWIN_CALIB_HIGH_ECE_THRESHOLD=0.08; must be finite in [0, 1])."
        ),
    )
    parser.add_argument(
        "--mc-pwin-adv-min-valid",
        type=int,
        default=None,
        help=(
            "Calibration gate minimum valid rows for --use-mc-pwin-advantage "
            "(default None = internal 1; must be >= 1)."
        ),
    )
    parser.add_argument(
        "--pwin-replay-max-pending-per-env",
        type=int,
        default=512,
        help=(
            "Max unresolved public-state p_win replay rows cached per env "
            "(default 512; covers typical 150-250+ step long wins without "
            "subsampling early rows; global per-cycle replay still bounded by "
            "--pwin-replay-max-rows; must be >= 1)."
        ),
    )
    parser.add_argument(
        "--pwin-replay-max-rows",
        type=int,
        default=4096,
        help=(
            "Max total public-state p_win replay rows emitted per cycle across "
            "settled envs (default 4096; distinct global cap; must be >= 1)."
        ),
    )
    parser.add_argument(
        "--pwin-calib-mask-fdr-replay",
        action="store_true",
        default=False,
        help=(
            "Opt-in v41: exclude Failure-Driven Restart (FDR) replay episodes from "
            "p_win_calib_head BCE via sampling-probability weights (replay rows=0, "
            "non-replay rows=1/(1-fdr_mix_ratio)). Default OFF preserves legacy "
            "training behavior; policy/value losses are unchanged."
        ),
    )
    parser.add_argument(
        "--p-win-lr-mult",
        type=float,
        default=1.0,
        help=(
            "Optimizer LR multiplier for p_win_calib_head (with weight_decay=0.0; "
            "default 1.0 = shared, v37b uses 20.0)."
        ),
    )
    parser.add_argument(
        "--p-win-trunk-grad-scale",
        type=float,
        default=None,
        help=(
            "Gradient scale applied to trunk features entering p_win_calib_head "
            "(default None preserves checkpoint config or 1.0 for fresh init; "
            "0.0 = detached, v37b uses 0.15)."
        ),
    )
    parser.add_argument(
        "--exit-dataset",
        type=str,
        default=None,
        help=(
            "Path(s) to verified v38 ExIt counterfactual dataset (.npz or .jsonl) "
            "from EXIT_TRAIN seeds for auxiliary fp32 masked CE distillation. "
            "Single path remains fully compatible; comma-separated paths mix "
            "multiple generations (oldest to newest)."
        ),
    )
    parser.add_argument(
        "--exit-dataset-weights",
        type=str,
        default=None,
        help=(
            "Optional comma-separated non-negative source weights for multi-generation "
            "--exit-dataset paths (default: equal source weights)."
        ),
    )
    parser.add_argument(
        "--exit-dataset-recent-k",
        type=int,
        default=None,
        help=(
            "Optional recent-K generation window: keep only the last K sources in "
            "the comma-separated --exit-dataset list."
        ),
    )
    parser.add_argument(
        "--exit-balanced-sampling",
        action="store_true",
        default=False,
        help=(
            "Opt-in phase/category-balanced ExIt batch sampling using loaded "
            "phases/categories metadata (default off = uniform legacy sampling)."
        ),
    )
    parser.add_argument(
        "--exit-seed-max-index",
        type=int,
        default=EXIT_TRAIN_MAX_INDEX,
        help=(
            "Maximum allowed EXIT_TRAIN seed index when loading ExIt datasets "
            f"(default {EXIT_TRAIN_MAX_INDEX}; benchmark/sealed prefixes remain forbidden)."
        ),
    )
    parser.add_argument(
        "--exit-coef",
        type=float,
        default=0.0,
        help=(
            "Peak ExIt CE coefficient beta_0 after warmup (default 0.0 = OFF; "
            "v38a uses 0.15)."
        ),
    )
    parser.add_argument(
        "--exit-coef-final",
        type=float,
        default=0.04,
        help=(
            "Final cosine-annealed ExIt CE coefficient beta_min "
            "(default 0.04 for v38a)."
        ),
    )
    parser.add_argument(
        "--exit-warmup-cycles",
        type=int,
        default=10,
        help="Linear warmup cycles ramping exit beta 0 -> beta_0 (default 10).",
    )
    parser.add_argument(
        "--exit-anneal-cycles",
        type=int,
        default=1200,
        help="Cosine annealing span in cycles after warmup (default 1200).",
    )
    parser.add_argument(
        "--exit-batch-size",
        type=int,
        default=256,
        help="ExIt batch size sampled per PPO minibatch (default 256).",
    )
    parser.add_argument(
        "--reset-exit-schedule",
        action="store_true",
        help=(
            "Reset only ExIt schedule state (exit_cycle_idx=0, prev_exit_acc=0.0, "
            "prev_sub_ent=None) on start without clearing other online_state keys."
        ),
    )
    parser.add_argument(
        "--exit-loss-mode",
        choices=["hard_ce", "gise_soft_kl"],
        default="hard_ce",
        help="ExIt loss: legacy hard top-1 CE (default) or Gumbel-improved soft KL.",
    )
    parser.add_argument(
        "--gise-tau",
        type=float,
        default=0.15,
        help="GISE soft-policy temperature for (Q - V_mix) / tau (default 0.15).",
    )
    parser.add_argument(
        "--gise-hard-anchor-coef",
        type=float,
        default=0.25,
        help="GISE accepted-row hard-CE anchor coefficient (default 0.25).",
    )
    parser.add_argument(
        "--gise-se-weight",
        action="store_true",
        help="GISE opt-in: downweight rows with high candidate SE uncertainty.",
    )
    parser.add_argument(
        "--pwin-tie-score-ratio",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "GISE P0-2: on combat rows with tied candidate p_win, use "
            "candidate_final_score_ratio as the soft-target Q when gain >= "
            "--score-ratio-min-delta (validated default ON; opt-out with "
            "--no-pwin-tie-score-ratio)."
        ),
    )
    parser.add_argument(
        "--pwin-tie-eps",
        type=float,
        default=1.0e-4,
        help="GISE P0-2 p_win tie threshold (default 1e-4).",
    )
    parser.add_argument(
        "--pwin-tie-se-mult",
        type=float,
        default=float(STANDARD_DEFAULTS["pwin_tie_se_mult"]),
        help=(
            "GISE SE-aware p_win tie multiplier: tied when spread <= "
            "max(pwin_tie_eps, se_mult * combined_se) (default "
            f"{STANDARD_DEFAULTS['pwin_tie_se_mult']}; 0 disables SE extension)."
        ),
    )
    parser.add_argument(
        "--pwin-tie-metric",
        choices=["score_ratio", "clear_rate"],
        default=str(STANDARD_DEFAULTS["pwin_tie_metric"]),
        help=(
            "GISE pure-physics tie-break metric on statistically tied combat rows: "
            "candidate_final_score_ratio or candidate_clear_rate "
            f"(default {STANDARD_DEFAULTS['pwin_tie_metric']})."
        ),
    )
    parser.add_argument(
        "--pwin-tie-clear-rate-min-delta",
        type=float,
        default=float(STANDARD_DEFAULTS["pwin_tie_clear_rate_min_delta"]),
        help=(
            "GISE minimum candidate_clear_rate gain when --pwin-tie-metric=clear_rate "
            f"(default {STANDARD_DEFAULTS['pwin_tie_clear_rate_min_delta']})."
        ),
    )
    parser.add_argument(
        "--score-ratio-min-delta",
        type=float,
        default=0.02,
        help="GISE P0-2 minimum final-score-ratio gain (default 0.02).",
    )
    parser.add_argument(
        "--score-ratio-tie-tau",
        type=float,
        default=FIGHTING_SPIRIT_DEFAULTS["score_ratio_tie_tau"],
        help=(
            "Optional GISE P0-2 score-ratio tie-break-only softmax temperature "
            "(standard default from FIGHTING_SPIRIT_DEFAULTS; None = reuse --gise-tau)."
        ),
    )
    parser.add_argument(
        "--loss-terminal-score-coef",
        type=float,
        default=FIGHTING_SPIRIT_DEFAULTS["loss_terminal_score_coef"],
        help=(
            "Opt-in negative terminal-loss score penalty coefficient applied on "
            "non-refused terminal losses only: reward += -coef * "
            "(1 - clamp(chips/blind_chips, 0, 1)) in [-coef, 0.0]; default 0.0 "
            "(OFF, bit-exact). Must satisfy 0 <= coef < 1.0 so a non-refused loss "
            "stays strictly above the refused -1.0 penalty."
        ),
    )
    parser.add_argument(
        "--subset-ent-floor",
        type=float,
        default=0.0,
        help=(
            "Hard floor triggering subset_ent_coef boost when batch sub_ent drops "
            "below threshold (default 0.0 = OFF; v37a uses 0.85)."
        ),
    )
    parser.add_argument(
        "--subset-ent-boost",
        type=float,
        default=1.0,
        help=(
            "Boost multiplier factor for adaptive subset entropy floor defense "
            "(default 1.0 = OFF; v37a uses 2.0)."
        ),
    )
    parser.add_argument(
        "--val-calib-coef",
        type=float,
        default=0.0,
        help=(
            "Weight for fp32 SmoothL1(beta=0.5) HL-Gauss expectation calibration loss "
            "added to vf_loss (default 0.0 = OFF; v36a uses 0.15)."
        ),
    )
    parser.add_argument(
        "--public-value-baseline",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Use public-state V_pub(s) (privileged=None) as the GAE baseline for "
            "privileged critics (default True; opt out with --no-public-value-baseline "
            "to keep legacy private V)."
        ),
    )
    parser.add_argument(
        "--public-baseline-source",
        choices=list(PUBLIC_BASELINE_SOURCES),
        default=DEFAULT_PUBLIC_BASELINE_SOURCE,
        help=(
            "Source of the public V_pub(s) row baseline when --public-value-baseline "
            "is active: 'collector' (default) reuses the V_pub already computed by the "
            "collector action forward (zero extra full-batch learner forward; safely "
            "falls back to learner forward if collector values are missing/invalid, "
            "e.g. legacy privileged critics) or 'learner' (legacy full-batch "
            "collect_public_value_baseline forward)."
        ),
    )
    parser.add_argument(
        "--public-private-consistency-coef",
        type=float,
        default=0.0,
        help=(
            "Weight for public/private critic consistency loss on dual privileged "
            "critics (default 0.0 = OFF; must be finite and >= 0)."
        ),
    )
    parser.add_argument(
        "--lr-warmup-cycles",
        type=int,
        default=0,
        help=(
            "Linear LR warmup cycles (0.1*base_lr -> 1.0*base_lr, preserving skip lr_mult) "
            "for fresh optimizers (default 0 = OFF; v36a uses 10)."
        ),
    )
    parser.add_argument(
        "--init-from-ema",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Load ema_state_dict weights instead of online state_dict when warm-starting "
            "from --checkpoint (supports --no-init-from-ema to override presets)."
        ),
    )
    parser.add_argument(
        "--warmstart-shrink-alpha",
        type=float,
        default=1.0,
        help="Warm-start Shrink-and-Perturb multiply factor (default 1.0 = OFF).",
    )
    parser.add_argument(
        "--warmstart-perturb-std",
        type=float,
        default=0.0,
        help="Warm-start Shrink-and-Perturb Gaussian std (default 0.0 = OFF).",
    )
    parser.add_argument(
        "--warmstart-perturb-seed",
        type=int,
        default=0,
        help="Deterministic CPU seed for warm-start perturbation noise.",
    )
    parser.add_argument(
        "--physics-skip-dim",
        type=int,
        default=PHYSICS_SUMMARY_DIM,
        help=(
            f"Width of physics_summary concat (default {PHYSICS_SUMMARY_DIM}; "
            "must match Rust PHYSICS_SUMMARY_DIM)."
        ),
    )
    parser.add_argument(
        "--physics-summary-version",
        type=int,
        choices=[PHYSICS_SUMMARY_VERSION_LEGACY, PHYSICS_SUMMARY_VERSION_H3],
        default=None,
        help=(
            "physics_summary feature version (default None preserves checkpoint "
            "config or 1 for fresh init; 2 enables H3 slots 50..63). v1->v2 "
            "warm-start requires the explicit flag below."
        ),
    )
    parser.add_argument(
        "--allow-physics-summary-v1-to-v2-warmstart",
        action="store_true",
        help=(
            "Explicitly allow loading a physics_summary_version=1 checkpoint into a "
            "version=2 model; zeroes skip columns 50..63 across all skip heads for "
            "function-preserving warm-start."
        ),
    )
    parser.add_argument(
        "--skip-lr-mult",
        type=float,
        default=1.0,
        help=(
            "LR multiplier for separated physics_summary skip weights "
            "(default 1.0 = OFF; v35a uses 10.0)."
        ),
    )
    parser.add_argument(
        "--skip-weight-decay",
        type=float,
        default=None,
        help=(
            "Optional weight_decay override for separated physics_summary skip weights "
            "(default None = match main optimizer; v35a uses 0.0)."
        ),
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.0,
        help=(
            "Opt-in AdamW weight decay for the main PPO optimizer "
            "(default 0.0 = legacy bit-exact; must be finite and >= 0)."
        ),
    )
    parser.add_argument(
        "--l2-init-coef",
        type=float,
        default=0.0,
        help=(
            "Opt-in decoupled L2-Init anchor coefficient applied after optimizer.step() "
            "as p += lr * coef * (theta_init - p) (default 0.0 = OFF; 0 new state_dict keys)."
        ),
    )
    parser.add_argument(
        "--readout-cov-coef",
        type=float,
        default=0.0,
        help=(
            "Opt-in VICReg variance+covariance readout regularizer coefficient "
            "(default 0.0 = exact 0-ULP no-op; 0 new state_dict keys)."
        ),
    )
    parser.add_argument("--macro-gate-lr-mult", type=float, default=1.0,
                        help="LR mult for macro gate/combat skip MLP params (1.0=OFF).")
    parser.add_argument("--query-readout-cov-coef", type=float, default=0.0,
                        help="VICReg coef on query_readout (0.0=OFF).")
    parser.add_argument(
        "--l2-init-anchor-checkpoint",
        type=str,
        default=None,
        help=(
            "Optional fixed-origin checkpoint path for decoupled L2-Init anchor weights "
            "(prefers ema_state_dict when shape-compatible; default None anchors to run start)."
        ),
    )
    parser.add_argument(
        "--use-dual-privileged-critic",
        action="store_true",
        help=(
            "Enable training-only dual-head asymmetric privileged critic alongside "
            "public split phase value heads (default off; eval/inference stays 100%% public)."
        ),
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device (legacy default: cpu; overridden by --auto-hw unless set explicitly).",
    )
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=None,
        help="PyTorch intra-op threads (legacy default: 2; --auto-hw proposes 2 unless set explicitly).",
    )
    parser.add_argument(
        "--auto-hw",
        action="store_true",
        help=(
            "Detect host hardware (sysctl on Apple Silicon) and propose device, bf16, "
            "torch/Rust thread counts, and pin_memory; explicit CLI flags always win. "
            "RL math parameters are never modified."
        ),
    )

    # Rollout sizing
    parser.add_argument("--rollout-steps", type=int, default=16384)
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=4096)
    parser.add_argument(
        "--n-envs",
        type=int,
        default=64,
        help="Parallel NativeHybridVecEnv environments for token rollout collection.",
    )
    parser.add_argument(
        "--n-threads",
        type=int,
        default=None,
        help=(
            "Rust env pool worker threads (legacy default 24, 0 = native auto clamp; "
            "--auto-hw proposes a host-sized count unless set explicitly)."
        ),
    )

    # PPO / shared optimization
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--n-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=4096)
    parser.add_argument(
        "--microbatch-size",
        type=str,
        default=None,
        help=(
            "Optional microbatch size ('auto' or positive integer) for gradient "
            "accumulation inside each logical PPO minibatch (default None = no "
            "accumulation, microbatch == minibatch). 'auto' selects full minibatch on "
            "MPS / >=24GiB-free CUDA and probes [4096,2048,1024] on smaller CUDA GPUs."
        ),
    )
    parser.add_argument(
        "--post-eval-interval",
        type=int,
        default=1,
        help="Run the post-update buffer evaluation every N PPO cycles (last cycle always runs).",
    )
    parser.add_argument(
        "--amp-bf16",
        action=argparse.BooleanOptionalAction,
        default=bool(STANDARD_DEFAULTS["amp_bf16"]),
        help=(
            "Apply torch.amp.autocast(bfloat16) only to PPO minibatch forward/loss on "
            "MPS/CUDA. Rollout collection, GAE, advantage normalization, value targets, "
            "KL metrics, and optimizer step stay fp32 (standard default "
            f"{bool(STANDARD_DEFAULTS['amp_bf16'])}; opt out with --no-amp-bf16; "
            "CPU runs stay fp32 regardless)."
        ),
    )
    parser.add_argument(
        "--async-ring-buffer",
        action="store_true",
        help=(
            "Gate-2 Async PPO: spawned rollout-producer process with a persistent "
            "NativeHybridVecEnv writes raw transitions into two shared-memory ping-pong "
            "slots (bfsd_<pid>_s0/s1) while the learner computes GAE + PPO update and "
            "syncs weights via bfsd_<pid>_w (default off = legacy sync behavior)."
        ),
    )
    parser.add_argument(
        "--async-producer-device",
        choices=["auto", "cpu", "mps", "cuda"],
        default=None,
        help=(
            "Device for the async rollout producer (default auto = learner device type). "
            "Use cpu to isolate producer inference from the learner's MPS GPU context."
        ),
    )
    parser.add_argument(
        "--async-max-policy-lag-cycles",
        type=int,
        default=int(DEFAULT_ASYNC_MAX_POLICY_LAG_CYCLES),
        help=(
            "Maximum tolerated true async-ring policy lag in learner weight generations "
            f"(default {int(DEFAULT_ASYNC_MAX_POLICY_LAG_CYCLES)}; 0 requires exact "
            "freshness). Exceeding the bound fails fast with RuntimeError instead of "
            "silently consuming stale rollouts."
        ),
    )
    parser.add_argument(
        "--async-prefetch-mode",
        choices=list(ASYNC_PREFETCH_MODES),
        default=DEFAULT_ASYNC_PREFETCH_MODE,
        help=(
            "Async ring prefetch launch ordering: 'lag0' (default) serial order "
            "PPO update -> publish generation N+1 -> prefetch cycle t+1 with "
            "generation N+1 (steady policy lag 0, zero update/collection overlap). "
            "'lag1' launches cycle t+1 prefetch with the currently published "
            "generation N BEFORE the learner PPO update/publish of N+1 so producer "
            "collection overlaps the learner update while keeping true steady-state "
            "policy_lag_cycles == 1; requires --async-ring-buffer and "
            "--async-max-policy-lag-cycles >= 1."
        ),
    )
    parser.add_argument(
        "--profile-collector",
        action="store_true",
        help="Enable per-stage rollout collector timing breakdown (default off = 0 overhead).",
    )
    parser.add_argument(
        "--producer-bf16",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable bf16 autocast in the async rollout producer on MPS/CUDA (default True).",
    )
    parser.add_argument(
        "--fdr-mix-ratio",
        type=float,
        default=float(STANDARD_DEFAULTS["fdr_mix_ratio"]),
        help=(
            "Rust-internal Failure-Driven Restart: probability of restoring a buffered "
            "Ante-window snapshot on reset (0.0 = OFF; standard default "
            f"{float(STANDARD_DEFAULTS['fdr_mix_ratio'])})."
        ),
    )
    parser.add_argument(
        "--fdr-min-ante",
        type=int,
        default=2,
        help="Inclusive minimum ante for FDR snapshot capture (default 2).",
    )
    parser.add_argument(
        "--fdr-max-ante",
        type=int,
        default=5,
        help="Inclusive maximum ante for FDR snapshot capture (default 5).",
    )
    parser.add_argument(
        "--fdr-ring-cap",
        type=int,
        default=512,
        help="Fixed FDR snapshot ring-buffer capacity (default 512).",
    )
    parser.add_argument(
        "--fdr-max-replays",
        type=int,
        default=4,
        help="Maximum restores per buffered FDR snapshot before removal (default 4).",
    )
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument(
        "--value-clip",
        type=float,
        default=0.0,
        help="PPO clipped value-loss range in normalized return units (0 disables).",
    )
    parser.add_argument(
        "--lr-min-frac",
        type=float,
        default=1.0,
        help="Minimum LR fraction for linear decay over --ppo-total-cycles (1.0 = constant).",
    )
    parser.add_argument(
        "--detach-value-trunk",
        action="store_true",
        help="Stop value-loss gradients at the shared Transformer trunk (critic head only).",
    )
    parser.add_argument("--ent-coef", type=float, default=0.012)
    parser.add_argument(
        "--enable-subset-scorer",
        action=argparse.BooleanOptionalAction,
        default=bool(STANDARD_DEFAULTS["enable_subset_scorer"]),
        help=(
            "Factored PPO: macro policy (36 actions) + pure-physics subset scorer for "
            "macro 3 (PlayHand) / 4 (Discard) action selection (standard default "
            f"{bool(STANDARD_DEFAULTS['enable_subset_scorer'])}; opt out with "
            "--no-enable-subset-scorer)."
        ),
    )
    parser.add_argument(
        "--subset-ent-coef",
        type=float,
        default=0.002,
        help="Entropy bonus coefficient for the factored play/discard subset distribution.",
    )
    parser.add_argument(
        "--reset-online-state",
        action="store_true",
        help="Ignore checkpoint online_state counters/schedule when starting a fresh PPO run.",
    )
    parser.add_argument(
        "--resume-partial",
        action="store_true",
        help=(
            "Restore optimizer_state_dict/rng_state/cycle metadata from a partial "
            "checkpoint when present (legacy checkpoints without these keys load normally)."
        ),
    )
    parser.add_argument(
        "--allow-v8-to-v9-warmstart",
        action="store_true",
        help=(
            "Explicitly allow loading a v8_physics checkpoint into a v9_all_deck model, "
            "zero-padding only global_proj.0.weight columns 190..211."
        ),
    )
    parser.add_argument(
        "--allow-v9-to-v10-warmstart",
        action="store_true",
        help=(
            "Explicitly allow loading a v9_all_deck checkpoint into a v10_zero_drop model, "
            "zero-padding appended joker/shop/pack/boss group projection columns."
        ),
    )
    parser.add_argument(
        "--allow-v9-to-v11-warmstart",
        action="store_true",
        help=(
            "Explicitly allow loading a v9_all_deck checkpoint into a v11_zero_drop_p2 "
            "model (zero-pads v9->v10 group columns and v10->v11 global columns)."
        ),
    )
    parser.add_argument(
        "--allow-v10-to-v11-warmstart",
        action="store_true",
        help=(
            "Explicitly allow loading a v10_zero_drop checkpoint into a v11_zero_drop_p2 "
            "model, zero-padding only global_proj.0.weight columns 211..252."
        ),
    )
    parser.add_argument(
        "--milestone-interval-sec",
        type=float,
        default=1800.0,
        help="Wall-clock milestone checkpoint interval in seconds (default 1800 = 30 min).",
    )
    parser.add_argument(
        "--milestone-interval-cycles",
        type=int,
        default=120,
        help="Cycle-count milestone checkpoint interval (default 120 cycles).",
    )
    parser.add_argument(
        "--milestone-keep",
        type=int,
        default=3,
        help="Rolling milestone checkpoints to keep (default 3; 0 disables milestones).",
    )
    parser.add_argument(
        "--checkpoint-save-interval",
        type=int,
        default=1,
        help=(
            "Save latest checkpoint every N global cycles (default 1 = every cycle; "
            "always saves on final cycle and when a milestone is due)."
        ),
    )
    parser.add_argument(
        "--reset-critic-head",
        action="store_true",
        help=(
            "After loading the checkpoint, reinitialize only value_head / privileged "
            "critic_mlp parameters; encoder, macro policy heads, and subset scorers "
            "are left untouched."
        ),
    )
    parser.add_argument(
        "--reset-calibration-heads",
        "--reset-p-win-calib-head",
        dest="reset_calibration_heads",
        action="store_true",
        help=(
            "After loading the checkpoint, deterministically reinitialize only "
            "p_win_calib_head and aux_survival_head (when present); encoder, "
            "policy, readout, subset, value/critic weights are left untouched."
        ),
    )
    parser.add_argument(
        "--freeze-policy-encoder",
        dest="freeze_policy_encoder",
        action="store_true",
        help=(
            "For the entire segment, freeze all parameters except the critic/"
            "calibration heads (value/critic prefixes plus p_win_calib_head and "
            "aux_survival_head). Never unfreezes after critic warmup updates."
        ),
    )
    parser.add_argument(
        "--play-score-prior-init",
        type=float,
        default=0.0,
        help=(
            "Initial weight of the learnable pure-physics Play subset score-ratio "
            "prior (0.0 disables it; legacy behavior/checkpoints are bit-identical)."
        ),
    )
    parser.add_argument(
        "--critic-mode",
        choices=["scalar", "hl_gauss"],
        default="scalar",
        help="Critic value head parameterization: legacy scalar MSE or 51-bin HL-Gauss CE.",
    )
    parser.add_argument(
        "--value-v-min",
        type=float,
        default=FIGHTING_SPIRIT_DEFAULTS["value_v_min"],
        help=(
            "Opt-in HL-Gauss value support lower bound (default None preserves the "
            "checkpoint's support, or 0.0 for fresh init). When changing an existing "
            "checkpoint support, metadata-checked safe value-head reprojection is "
            "required to prevent silent bin mismatch."
        ),
    )
    parser.add_argument(
        "--critic-warmup-updates",
        type=int,
        default=FIGHTING_SPIRIT_DEFAULTS["critic_warmup_updates"],
        help=(
            "If > 0, freeze actor/encoder/subset parameters for the first N PPO "
            "optimizer updates while only the critic head trains (default 0 = OFF)."
        ),
    )
    parser.add_argument(
        "--critic-num-bins",
        type=int,
        default=51,
        help="Number of HL-Gauss categorical bins when --critic-mode hl_gauss (default 51).",
    )
    parser.add_argument(
        "--critic-sigma-ratio",
        type=float,
        default=0.75,
        help="HL-Gauss Gaussian smoothing sigma as a multiple of bin width (default 0.75).",
    )
    parser.add_argument(
        "--kl-kickstart-steps",
        type=int,
        default=0,
        help=(
            "If > 0, linearly decay anchor KL beta from --kl-beta0 to 0.0 over this many "
            "environment steps (persisted across segments) and skip anchor forward once beta==0."
        ),
    )
    parser.add_argument(
        "--shop-ent-target",
        type=float,
        default=0.0,
        help=(
            "If > 0, adaptively increase shop-phase entropy multiplier to keep Shop-phase "
            "macro entropy at/above this floor (default 0.0 = disabled)."
        ),
    )
    parser.add_argument(
        "--shop-ent-lr",
        type=float,
        default=0.25,
        help="Multiplicative update rate for --shop-ent-target (default 0.25).",
    )
    parser.add_argument(
        "--shop-ent-mult-max",
        type=float,
        default=6.0,
        help="Upper clamp for adaptive shop entropy multiplier (default 6.0).",
    )
    parser.add_argument(
        "--shop-ent-mult",
        type=float,
        default=2.0,
        help=(
            "Phase-weighted entropy multiplier for shop/pack samples (default 2.0; "
            "pure_progress_win / convex_progress_win require <= 1.0, recommended 0.5)."
        ),
    )
    parser.add_argument("--combat-ent-mult", type=float, default=0.35)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--target-kl", type=float, default=0.03)
    parser.add_argument("--gamma", type=float, default=0.998)
    parser.add_argument("--gae-lambda", type=float, default=0.94)
    parser.add_argument(
        "--gae-lambda-combat",
        type=float,
        default=float(STANDARD_DEFAULTS["gae_lambda_combat"]),
        help=(
            "Two-timescale GAE lambda for selecting-hand steps (standard default "
            f"{float(STANDARD_DEFAULTS['gae_lambda_combat'])})."
        ),
    )
    parser.add_argument(
        "--gae-lambda-macro",
        type=float,
        default=float(STANDARD_DEFAULTS["gae_lambda_macro"]),
        help=(
            "Two-timescale GAE lambda for Shop/Pack/Blind-select steps (standard "
            f"default {float(STANDARD_DEFAULTS['gae_lambda_macro'])})."
        ),
    )
    parser.add_argument(
        "--use-post-readout-queries",
        action="store_true",
        default=False,
        help="Enable post-encoder learned query cross-attention readout (zero-init warm-start).",
    )
    parser.add_argument(
        "--num-readout-queries",
        type=int,
        default=4,
        help="Number of learned readout queries when --use-post-readout-queries is set (default 4).",
    )
    parser.add_argument(
        "--use-split-phase-heads",
        action="store_true",
        default=False,
        help="Split pointer_type_head and value_head into Combat vs Shop/Pack heads (copy-init warm-start).",
    )
    parser.add_argument(
        "--readout-fuse-mode",
        choices=["add", "concat"],
        default=None,
        help="Post-encoder query readout fusion: 'add' (residual to cls) or 'concat' (512d head input bypass).",
    )
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=0.0,
        help="If > 0, maintain eval-only shadow EMA weights updated after each optimizer step (0.0 = OFF).",
    )
    parser.add_argument(
        "--sub-ent-target-floor",
        type=float,
        default=0.0,
        help="If > 0, adaptively adjust subset entropy coefficient to keep sub_ent >= floor (0.0 = OFF).",
    )
    parser.add_argument(
        "--sub-ent-target-ceil",
        type=float,
        default=0.0,
        help="If > 0, adaptively lower subset entropy coefficient when sub_ent > ceil (0.0 = OFF; clamps 0.05x..3.0x).",
    )
    parser.add_argument(
        "--sub-ent-lr",
        type=float,
        default=0.15,
        help="Multiplicative update rate for --sub-ent-target-floor (default 0.15).",
    )
    parser.add_argument(
        "--sub-ent-coef-max",
        type=float,
        default=0.02,
        help="Upper clamp for adaptive subset entropy coefficient (default 0.02).",
    )
    parser.add_argument(
        "--include-pack-in-shop-ent",
        action="store_true",
        default=False,
        help="Include pack_opening (phase==4) in shop_entropy telemetry/adaptive controller.",
    )
    parser.add_argument(
        "--fix-trailing-microbatch-weight",
        action="store_true",
        default=False,
        help="Normalize trailing partial microbatch grad weight by minibatch_size and avoid scaling raw ent sums.",
    )
    parser.add_argument("--max-grad-norm", type=float, default=0.5)

    # Teacher KL schedule
    parser.add_argument("--kl-beta0", type=float, default=0.05)
    parser.add_argument("--kl-temp", type=float, default=1.5)
    parser.add_argument("--kl-decay-fraction", type=float, default=0.25)
    parser.add_argument(
        "--shop-kl-mult",
        type=float,
        default=1.0,
        help="Extra anchor-KL weight on shop-phase samples (1.0 = uniform beta).",
    )
    parser.add_argument("--kl-hard-cutoff", type=float, default=0.60)
    parser.add_argument(
        "--kl-min-beta",
        type=float,
        default=0.0,
        help=(
            "Constant floor for the teacher-KL beta schedule; disables the 60%% "
            "hard cutoff/decay drop when set equal to --kl-beta0 (e.g. 0.03)."
        ),
    )
    parser.add_argument("--kl-stable-approx-kl", type=float, default=0.02)
    parser.add_argument("--kl-stable-ev", type=float, default=0.60)
    parser.add_argument("--ppo-total-cycles", type=int, default=6)
    # Opt-in PPG auxiliary value+cloning phase (Cobbe et al., ICML 2021)
    parser.add_argument(
        "--enable-ppg-aux",
        action="store_true",
        default=False,
        help="Opt-in PPG auxiliary value + fp32 policy-cloning phase (default OFF = no-op).",
    )
    parser.add_argument(
        "--ppg-n-pi",
        type=int,
        default=8,
        help="Run PPG auxiliary phase every N PPO cycles when --enable-ppg-aux is set.",
    )
    parser.add_argument(
        "--ppg-aux-epochs",
        type=int,
        default=2,
        help="Number of auxiliary minibatch epochs per PPG aux phase.",
    )
    parser.add_argument(
        "--ppg-beta-clone",
        type=float,
        default=1.0,
        help="Weight on fp32 KL(pi_old || pi_cur) behavior cloning loss in PPG aux phase.",
    )
    parser.add_argument(
        "--ppg-samples-per-cycle",
        type=int,
        default=4096,
        help="Number of transitions randomly subsampled per cycle into CPU PPG buffer.",
    )
    parser.add_argument(
        "--ppg-aux-lr-mult",
        type=float,
        default=0.5,
        help="Temporary LR multiplier applied to optimizer param groups during PPG aux phase.",
    )
    parser.add_argument(
        "--resource-guard-mode",
        choices=("off", "warn", "stop"),
        default="off",
        help="Opt-in RAM/SWAP memory guard mode per cycle (default off = 0-ULP logging only).",
    )
    parser.add_argument(
        "--resource-guard-max-ram-pct",
        type=float,
        default=85.0,
        help="Host RAM percent threshold for --resource-guard-mode (AGENTS.md §4: 85.0).",
    )
    parser.add_argument(
        "--resource-guard-max-swap-delta-gb",
        type=float,
        default=2.0,
        help="Swap growth threshold in GB from run start for --resource-guard-mode (AGENTS.md §4: 2.0).",
    )
    parser.add_argument(
        "--tb-log-dir",
        type=str,
        default=None,
        help="Opt-in TensorBoard log directory (falls back to metrics.jsonl if tensorboard missing; default None = 0-ULP no-op).",
    )
    parser.add_argument(
        "--preset",
        choices=TRAIN_PRESET_NAMES,
        default=None,
        help="Named CLI preset; explicit flags override preset values.",
    )
    parser.add_argument(
        "--print-effective-config",
        action="store_true",
        help="Print final resolved config as sorted JSON and exit 0 without running.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parse_args_with_preset(parser, TRAIN_SCRIPT, argv)
    except ValueError as exc:
        print(f"[train] rejected: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    try:
        validate_async_prefetch_args(args)
        validate_public_baseline_source_args(args)
        validate_v42_gate_lr_arg(args)
        validate_weight_decay_arg(args)
        validate_l2_init_coef_arg(args)
        validate_readout_cov_coef_arg(args)
        validate_macro_gate_lr_mult_arg(args)
        validate_query_readout_cov_coef_arg(args)
        validate_run_foresight_args(args)
        validate_postmortem_seed(str(getattr(args, "seed_prefix", "")))
        rg_ram = float(getattr(args, "resource_guard_max_ram_pct", 85.0))
        rg_swap = float(getattr(args, "resource_guard_max_swap_delta_gb", 2.0))
        if not math.isfinite(rg_ram) or rg_ram <= 0.0 or rg_ram > 100.0:
            raise ValueError(
                f"--resource-guard-max-ram-pct must be finite in (0, 100], got {rg_ram}"
            )
        if not math.isfinite(rg_swap) or rg_swap <= 0.0:
            raise ValueError(
                f"--resource-guard-max-swap-delta-gb must be finite and > 0, got {rg_swap}"
            )
        if bool(getattr(args, "enable_ppg_aux", False)):
            if int(args.ppg_n_pi) < 1:
                raise ValueError(f"--ppg-n-pi must be >= 1, got {args.ppg_n_pi}")
            if int(args.ppg_aux_epochs) < 1:
                raise ValueError(f"--ppg-aux-epochs must be >= 1, got {args.ppg_aux_epochs}")
            if int(args.ppg_samples_per_cycle) < 1:
                raise ValueError(
                    f"--ppg-samples-per-cycle must be >= 1, got {args.ppg_samples_per_cycle}"
                )
            if not math.isfinite(float(args.ppg_beta_clone)) or float(args.ppg_beta_clone) < 0.0:
                raise ValueError(
                    f"--ppg-beta-clone must be finite and >= 0, got {args.ppg_beta_clone}"
                )
            if not math.isfinite(float(args.ppg_aux_lr_mult)) or float(args.ppg_aux_lr_mult) <= 0.0:
                raise ValueError(
                    f"--ppg-aux-lr-mult must be finite and > 0, got {args.ppg_aux_lr_mult}"
                )
    except ValueError as exc:
        print(f"[train] rejected: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    if bool(getattr(args, "print_effective_config", False)):
        print(effective_config_json(args))
        return 0
    if (
        bool(getattr(args, "use_p_win_head", False))
        and float(getattr(args, "p_win_coef", 0.0) or 0.0) > 0.0
        and not bool(getattr(args, "stop_on_win", False))
        and not bool(getattr(args, "allow_endless_pwin_label", False))
    ):
        raise ValueError(
            "--use-p-win-head with --p-win-coef > 0 requires --stop-on-win "
            "(to prevent Endless deaths from mislabeling Ante-8 wins as 0); "
            "pass --allow-endless-pwin-label to override explicitly."
        )
    if bool(getattr(args, "init_from_ema", False)) and bool(
        getattr(args, "resume_partial", False)
    ):
        raise ValueError("--init-from-ema and --resume-partial cannot be used together.")
    loss_terminal_score_coef = float(
        getattr(args, "loss_terminal_score_coef", 0.0) or 0.0
    )
    if (
        not math.isfinite(loss_terminal_score_coef)
        or loss_terminal_score_coef < 0.0
        or loss_terminal_score_coef >= 1.0
    ):
        raise ValueError(
            "--loss-terminal-score-coef must be finite with 0 <= coef < 1.0 "
            f"(to stay distinct from refused -1.0), got {loss_terminal_score_coef}"
        )
    value_v_min_arg = getattr(args, "value_v_min", None)
    if value_v_min_arg is not None:
        if not math.isfinite(float(value_v_min_arg)) or float(value_v_min_arg) >= 1.0:
            raise ValueError(
                "--value-v-min must be finite and < 1.0, got "
                f"{value_v_min_arg}"
            )
    critic_warmup_updates = int(getattr(args, "critic_warmup_updates", 0) or 0)
    if critic_warmup_updates < 0:
        raise ValueError(
            "--critic-warmup-updates must be >= 0, got "
            f"{critic_warmup_updates}"
        )
    score_ratio_tie_tau = getattr(args, "score_ratio_tie_tau", None)
    if score_ratio_tie_tau is not None:
        if (
            not math.isfinite(float(score_ratio_tie_tau))
            or float(score_ratio_tie_tau) <= 0.0
        ):
            raise ValueError(
                "--score-ratio-tie-tau must be finite and > 0, "
                f"got {score_ratio_tie_tau}"
            )
    validate_wth_cli_args(args)
    auto_hw_record = finalize_hardware_args(args)
    if auto_hw_record.get("enabled"):
        detected = auto_hw_record.get("detected") or {}
        resolved = auto_hw_record.get("resolved") or {}
        print(
            "[auto-hw] "
            f"system={detected.get('system')} machine={detected.get('machine')} "
            f"hw.ncpu={detected.get('ncpu')} "
            f"hw.perflevel0.physicalcpu={detected.get('perflevel0_physicalcpu')} "
            f"hw.perflevel1.physicalcpu={detected.get('perflevel1_physicalcpu')} "
            f"mode={resolved.get('mode')} device={args.device} "
            f"amp_bf16={bool(args.amp_bf16)} torch_threads={int(args.torch_threads)} "
            f"n_threads={int(args.n_threads)} pin_memory={bool(resolved.get('pin_memory'))}",
            flush=True,
        )
    torch.set_num_threads(int(args.torch_threads))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(
            0.85,
            int(device.index) if device.index is not None else torch.cuda.current_device(),
        )
    reward_cfg, ppo_cfg = load_config_file(args.reward_config)
    if loss_terminal_score_coef > 0.0:
        reward_cfg = dict(reward_cfg)
        reward_cfg["loss_terminal_score_coef"] = loss_terminal_score_coef

    run_ppo(args, device=device, reward_cfg=reward_cfg, ppo_cfg=ppo_cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

