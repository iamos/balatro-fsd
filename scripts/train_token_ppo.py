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
    _boss_impact_for_snapshot,
    _bootstrap_value,
    _empty_stake_bucket_totals,
    _stake_bucket_totals,
    _stake_cycle_telemetry,
    _teacher_step,
)
from balatro_fsd.review.postgame_review import EXIT_TRAIN_MAX_INDEX
from balatro_fsd.training.token_encoder import PHYSICS_SUMMARY_DIM
from balatro_fsd.training.ppo_trainer import *  # noqa: F401,F403
from balatro_fsd.training.ppo_trainer import (
    _checkpoint_stats_scale_bits,
    _save_cycle_checkpoint,
    _score_and_select_active_subsets,
    _sparse_subset_log_prob_and_entropy,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["dryrun", "critic", "ppo"], required=True)
    parser.add_argument(
        "--obs-version",
        choices=["v7", "v8_physics", "v9_all_deck"],
        default="v7",
        help=(
            "Entity-token observation layout version (default v7; v8_physics adds physics "
            "features; v9_all_deck appends 15-deck identity/rules)."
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
        default="phase_multi",
        help=(
            "Policy head architecture: phase_multi (legacy 36-macro heads, default) or "
            "pointer_v1 (17-way action type + entity pointer + hand-card target pointer; "
            "implies --enable-subset-scorer for Play/Discard)."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help=(
            "Optional resume/init token checkpoint. When omitted (and --init-checkpoint "
            "is unset), a fresh random-init 4L d=256 model is created."
        ),
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="Optional init/resume checkpoint alias for --checkpoint (omit for fresh init).",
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
    parser.add_argument("--teacher", type=Path, default=Path("artifacts/mlp_v2_pbt_champion.zip"))
    parser.add_argument(
        "--infer-bin",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "target" / "release" / "balatro-infer",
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
        "--stake-mixture",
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
        "--use-mc-pwin-advantage",
        action="store_true",
        help=(
            "Enable v37b phantom-free undiscounted MC advantage A_t = outcome_t - sg(p_win) "
            "for completed episodes (0 on truncated rollout tails)."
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
        default=1.0,
        help=(
            "Gradient scale applied to trunk features entering p_win_calib_head "
            "(default 1.0 = full, 0.0 = detached, v37b uses 0.15)."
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
        action="store_true",
        default=False,
        help=(
            "GISE opt-in P0-2: on combat rows with tied candidate p_win, use "
            "candidate_final_score_ratio as the soft-target Q when gain >= "
            "--score-ratio-min-delta (default OFF)."
        ),
    )
    parser.add_argument(
        "--pwin-tie-eps",
        type=float,
        default=1.0e-4,
        help="GISE P0-2 p_win tie threshold (default 1e-4).",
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
        default=None,
        help=(
            "Optional GISE P0-2 score-ratio tie-break-only softmax temperature "
            "(default None = reuse --gise-tau, bit-identical legacy behavior)."
        ),
    )
    parser.add_argument(
        "--loss-terminal-score-coef",
        type=float,
        default=0.0,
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
        action="store_true",
        help=(
            "Load ema_state_dict weights instead of online state_dict when warm-starting "
            "from --checkpoint / --init-checkpoint."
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
    parser.add_argument("--teacher-device", default="cpu")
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

    # Dry-run / rollout sizing
    parser.add_argument("--games", type=int, default=100, help="Games for dryrun stage.")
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

    # Critic warm-up
    parser.add_argument("--critic-lr", type=float, default=3e-4)
    parser.add_argument("--critic-epochs", type=int, default=4)
    parser.add_argument(
        "--critic-action-mode", choices=["sample", "argmax"], default="sample"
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
        action="store_true",
        default=None,
        help=(
            "Apply torch.amp.autocast(bfloat16) only to PPO minibatch forward/loss on "
            "MPS/CUDA. Rollout collection, GAE, advantage normalization, value targets, "
            "KL metrics, and optimizer step stay fp32 (default off = fp32 unless "
            "--auto-hw enables bf16 and the flag is not explicitly overridden)."
        ),
    )
    parser.add_argument(
        "--pipelined-rollout",
        action="store_true",
        help=(
            "Double-buffered 1-step pipelined PPO: a single background worker collects "
            "cycle t+1 with a separate CPU snapshot model while the main thread performs "
            "the cycle-t PPO update (default off = synchronous rollout then update)."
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
        "--producer-pingpong",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Enable double-buffered A/B ping-pong (N/2 + N/2 envs) inside the async "
            "rollout producer to overlap GPU forward with Rust step (zero Speed Bias)."
        ),
    )
    parser.add_argument(
        "--producer-compile",
        action="store_true",
        help="Wrap async producer inference forward with torch.compile (experimental, default off).",
    )
    parser.add_argument(
        "--fdr-mix-ratio",
        type=float,
        default=0.0,
        help=(
            "Rust-internal Failure-Driven Restart: probability of restoring a buffered "
            "Ante-window snapshot on reset (0.0 = OFF, default; v33b recommended 0.20-0.30)."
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
    parser.add_argument(
        "--use-privileged-critic",
        action="store_true",
        help=(
            "Enable the training-only asymmetric critic reading [cls_out.detach(), "
            "privileged_vec] from the Rust native env. Actor logits remain public-token only."
        ),
    )
    parser.add_argument("--ent-coef", type=float, default=0.012)
    parser.add_argument(
        "--enable-subset-scorer",
        action="store_true",
        help=(
            "Factored PPO: macro policy (36 actions) + pure-physics subset scorer for "
            "macro 3 (PlayHand) / 4 (Discard) action selection."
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
        "--critic-burnin-cycles",
        type=int,
        default=0,
        help=(
            "For the first N PPO cycles, freeze encoder/actor/subset scorers and train "
            "only the critic head on PureWin returns; cycle N+1 onward unfreezes the "
            "whole model for end-to-end PPO."
        ),
    )
    parser.add_argument(
        "--freeze-macro-trunk",
        action="store_true",
        help=(
            "Keep encoder + 36-macro trunk (and aux heads) frozen for the whole PPO run: "
            "only value_head/critic_mlp train during critic burn-in, then play_scorer/"
            "disc_scorer are also unfrozen. Macro entropy/KL terms are excluded from the "
            "loss so only subset policy/entropy + critic value loss update. Requires "
            "--enable-subset-scorer. Records macro_trunk_hash_changed in the summary."
        ),
    )
    parser.add_argument(
        "--value-mean-override",
        type=float,
        default=None,
        help="Optional runtime override for reward/value normalization mean (checkpoint stats untouched).",
    )
    parser.add_argument(
        "--value-std-override",
        type=float,
        default=None,
        help="Optional runtime override for reward/value normalization std (checkpoint stats untouched).",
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
        default=None,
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
        default=0,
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
        default=None,
        help="Optional two-timescale GAE lambda for selecting-hand steps (default None = --gae-lambda).",
    )
    parser.add_argument(
        "--gae-lambda-macro",
        type=float,
        default=None,
        help="Optional two-timescale GAE lambda for Shop/Pack/Blind-select steps (default None = --gae-lambda).",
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
    parser.add_argument(
        "--phase-kl-mode",
        choices=["sample", "macro"],
        default="sample",
        help="Teacher-KL reduction: sample-weighted (legacy) or equal budget per active phase.",
    )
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
    parser.add_argument(
        "--enable-plr",
        action="store_true",
        help=(
            "Enable Prioritized Level Replay: schedule explicit (seed, stake) "
            "resets from a priority buffer keyed by completed-episode mean |GAE|."
        ),
    )
    parser.add_argument(
        "--plr-replay-prob",
        type=float,
        default=0.30,
        help="Probability of replaying a buffered (seed, stake) once buffer >= ready size.",
    )
    parser.add_argument(
        "--plr-buffer-size",
        type=int,
        default=4096,
        help="Max buffered (seed, stake) episodes for PLR (legacy alias for --plr-capacity).",
    )
    parser.add_argument(
        "--plr-capacity",
        type=int,
        default=None,
        help=(
            "Total PLR buffer capacity (evenly split across stakes when "
            "--plr-stratified; overrides --plr-buffer-size when set)."
        ),
    )
    parser.add_argument(
        "--plr-staleness-coef",
        type=float,
        default=0.30,
        help="Mix weight rho for staleness distribution in PLR replay sampling.",
    )
    parser.add_argument(
        "--plr-temperature",
        type=float,
        default=1.0,
        help=(
            "Rank-prioritized PLR temperature T (paper default 1.0 -> rank^-1); "
            "used unless the legacy --plr-temp flag is explicitly supplied."
        ),
    )
    parser.add_argument(
        "--plr-temp",
        type=float,
        default=None,
        help="Legacy alias for --plr-temperature; overrides it when explicitly set.",
    )
    parser.add_argument(
        "--plr-ready-size",
        type=int,
        default=512,
        help=(
            "Total warmup episode count before PLR replay sampling activates "
            "(split evenly per stake when stratified; legacy alias for --plr-warmup-seeds)."
        ),
    )
    parser.add_argument(
        "--plr-warmup-seeds",
        type=int,
        default=None,
        help=(
            "Total warmup episode count before PLR replay sampling activates "
            "(overrides --plr-ready-size when set; split evenly per stake when "
            "--plr-stratified, e.g. 512 / 4 stakes = 128 per stake)."
        ),
    )
    parser.add_argument(
        "--plr-stratified",
        action="store_true",
        help=(
            "Use independent per-stake PLR buffers: replay picks a stake from "
            "--stake-mix then samples only within that stake's buffer."
        ),
    )
    parser.add_argument(
        "--plr-max-replays",
        type=int,
        default=8,
        help=(
            "Evict and block re-entry for a (seed, stake) PLR entry after this many "
            "replays (<= 0 disables the limit)."
        ),
    )
    parser.add_argument(
        "--plr-score-mode",
        choices=["abs_gae", "pvl"],
        default="abs_gae",
        help=(
            "PLR episode priority score: abs_gae = mean(|GAE|) (legacy), "
            "pvl = mean(max(GAE, 0)) (Positive Value Loss)."
        ),
    )
    parser.add_argument("--ppo-total-cycles", type=int, default=6)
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

    if args.stage == "dryrun":
        run_dryrun(args, device=device, reward_cfg=reward_cfg)
    elif args.stage == "critic":
        run_critic(args, device=device, reward_cfg=reward_cfg, ppo_cfg=ppo_cfg)
    else:
        run_ppo(args, device=device, reward_cfg=reward_cfg, ppo_cfg=ppo_cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

