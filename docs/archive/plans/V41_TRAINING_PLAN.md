# V41 Training Plan — Neural Readout Fix, Pure-RL Calibration & Pre-Registered Unseen Gate

- **Entrypoint**: `scripts/run_v41.py`
- **Underlying segment driver**: `scripts/run_v32a_converge.py`
- **Obs / Physics layout**: `v11_zero_drop_p2` + `physics_summary_version=2` (H3 slots `[50:64]` active)
- **Zero-Heuristic Rule**: No action-name bias filters anywhere in training, VSR, or evaluation.
- **Path / Privacy Rule**: All paths are repo-relative; interpreter resolved via `$TORCH_PY` (fallback: `sys.executable`).

---

## 1. Starting Baseline & Context (V40 Post-Mortem)

| Item | Value |
|---|---|
| Start checkpoint | `artifacts/v40_true_win/phase3_vsr_exit/V40_CANDIDATE.pt` |
| Start SHA-256 | `34e7a07a7a6457a8a4f149552f039557aef701d39f5303ce710d251c863bd699` |
| V40 Unseen-1500 (`UNSEEN_20000..21499`) | Win **25.87%** (388/1500, vs V39D 6.40%, McNemar `p=0.0`), Mean Ante **5.635** (vs V39D 5.805), D1–3 **27.8%** |
| V40 `GOLD_BENCH_0..499` (seg6) | Win **27.0%** (135/500), Mean Ante **5.662**, White-100 **84.0%** |
| V40 Bottlenecks | `CLS_COLLAPSE` (`cls E90=9`, `cls/pool=0.4427`), `MACRO_MISS` (94.3%), `HL1_FATAL` (403), early death `D1–3` (+6.5pp vs V39D), Phase 3b VSR-ExIt did not beat Phase 2 seg6 (25.6% vs 27.0%) |

---

## 2. Five Confirmed Decisions & Three Principles

### Decision 1 — Start Checkpoint (Fail-Closed SHA-256)
- Start from `artifacts/v40_true_win/phase3_vsr_exit/V40_CANDIDATE.pt`.
- `scripts/run_v41.py` verifies exact SHA-256 (`34e7a07a7a6457a8a4f149552f039557aef701d39f5303ce710d251c863bd699`) before launching `pilot` or `dry-run` unless `--allow-from-scratch` (or `--skip-sha-check` in `dry-run` only) is explicitly passed.

### Decision 2 — FDR Early-Ante Coverage + Undiscounted `p_win` Calibration Masking
Passed via `--extra-train-flag` to `train_token_ppo.py`:
- `--fdr-min-ante 1` (expanded from `2` to target elevated V40 `D1–3` early deaths)
- `--fdr-max-ante 5`
- `--fdr-mix-ratio 0.25`
- `--fdr-ring-cap 512`
- `--fdr-max-replays 4`
- `--pwin-calib-mask-fdr-replay` (excludes FDR replay episodes from `p_win_calib_head` BCE so calibration reflects natural episode win rates)

### Decision 3 — V41-1 Architecture Flags (0-ULP-Safe Warm-Start)
Passed directly to `scripts/run_v32a_converge.py`:
- `--obs-version v11_zero_drop_p2`
- `--physics-summary-version 2`
- `--use-v41-cls-readout`
- `--v41-cls-readout-init-std 0.0`
- `--use-v41-new-feature-adapter`
- `--v41-new-feature-init-std 0.01`
- `--v41-adapter-lr-mult 5.0` (differential LR for `v41_cls_readout_ln.*`, `v41_cls_readout_proj.*`, `new_feat_global_proj.*`, `new_feat_group_projs.*`: `5.0 × 1.5e-6 = 7.5e-6`, aligned with `skip_lr_mult=5.0`)

### Decision 4 — Phase 1 Short KL Anchor Decay (Pilot Only)
- `kl_kickstart_steps` in `ppo_trainer.py` counts **environment steps** (`kl_kickstart_steps_done += buffer.size` per cycle, where `rollout_steps = 32768`).
- In `--mode pilot` (2 segments × 100 cycles/seg = 200 cycles = `6,553,600` steps):
  - `--kl-beta0 0.02`
  - `--kl-kickstart-steps 5898240` (`180 × 32768` steps) so `kl_beta` decays linearly `0.02 → 0.0` and reaches exact `0.0` cleanly **before** the end of seg2.
- In `--mode main`:
  - Strictly `--kl-beta0 0.0 --kl-kickstart-steps 0` (no KL anchor tether during main RL).

### Decision 5 — Phase 3b VSR-ExIt Default OFF
- Both `pilot` and `main` enforce `--exit-coef 0.0 --exit-coef-final 0.0`.
- **Zero-Heuristic VSR Principle**: Action-name bias filters (e.g., filtering `SellJoker` by name or hard-coding action caps in VSR dataset construction) are **strictly forbidden**. Any future reactivation of VSR-ExIt must first fix the structural root cause in VSR value estimation / search that causes `SellJoker` over-representation.

### Core Principles
1. **Pure-RL / Zero-Heuristic**: Improve readout, credit assignment, calibration, and environment curriculum — never inject hand-crafted action filters.
2. **Staged Fail-Closed Gating**: Run 2-segment pilot (`warn`) first, inspect all 11 metrics, then promote to main (`block`).
3. **Pre-Registered Unseen Evaluation**: Lock seed windows and thresholds before training starts; never cherry-pick seeds.

---

## 3. Staged Execution Flow

```text
Stage A: dry-run
  Validate SHA-256, print resolved pilot / main / eval-unseen commands & criteria JSON.

Stage B: pilot (2 segments x 100 cycles, --neural-gate-mode warn, KL 0.02 -> 0.0)
  Outputs: <out_dir>/pilot/pilot_summary.json & pilot_report.md (all 11 required metrics)

Stage C: main (default 10 segments x 100 cycles, --neural-gate-mode block, KL = 0.0)
  Resumes from pilot seg2 checkpoint (or explicit --base-checkpoint).

Stage D: eval-unseen (UNSEEN_V41_21500..22999: Stage 1 500 + Stage 2 1000)
  Evaluates pre-registered PROMOTE / HOLD verdict.
```

### Pilot 11 Required Metrics (`pilot_summary.json` / `pilot_report.md`)
1. `final_cls_e90` — Final CLS effective rank (`E90`)
2. `cls_to_pool_ratio` — `final_cls / mean_pool` effective rank ratio
3. `active_blocks` — Active V41-1 new-feature adapter blocks (e.g. `"5/5"`)
4. `h3_masked_decision_tv` — Counterfactual dye-probe TV for H3 `physics_summary[:, 50:64]`
5. `missed_oneshot_total` — Total missed one-shot opportunities
6. `hl1_fatal` — Fatal errors at `hands_left == 1`
7. `discard_share` — Share of missed one-shots from `Discard`
8. `d1_3_death_pct` — Ante 1–3 death percentage (`D1–3`)
9. `mean_ante` — Mean Ante on `GOLD_BENCH_0..499`
10. `val_ece_pwin_g` — Game-weighted undiscounted `p_win_calib_head` ECE
11. `gold_bench_500_win_pct` — Win rate (%) on `GOLD_BENCH_0..499`

---

## 4. Fair Evaluation & Pre-Registered Promotion Gate

### Seed Windows
| Role | Prefix & Range | Games | Status |
|---|---|---:|---|
| **Primary Sealed Gate** | `UNSEEN_V41_21500..22999` (Stage 1 `21500..21999` + Stage 2 `22000..22999`) | 1,500 | Active pre-registered gate |
| Reference-Only Control | `UNSEEN_20000..21499` (V40 Unseen-1500) | 1,500 | Reference only; forbidden as V41 primary gate |
| Sealed Holdouts | `GOLD_HOLDOUT1*`, `SEALED_HOLDOUT*` | — | **Forbidden** (final Stage D release only) |

### Pre-Registered `PROMOTE` Criteria (All Required)
| Gate | Threshold |
|---|---|
| Win% vs `V39D_CHAMPION` | Paired McNemar `p < 0.01` (baseline `6.40%` reference) |
| Win% vs `V40_CANDIDATE` | `win_rate_pct > 25.87%` |
| `mean_ante` | `>= 5.755` |
| `d1_3_death_pct` | `<= 24.0%` |
| `val_ece_pwin_g` | `< 0.05` |
| `neural_utilization_gate` | `status == "pass"` |
| Safety / SLA | `nan_count == 0`, `inf_count == 0`, `refused_actions == 0`, `softlocks == 0`, `sla_pass == True` |

Any failed or missing gate produces verdict **`HOLD`**.

---

## 5. Reproducibility Commands

### A. Dry-Run (Check SHA-256 & Resolved Commands)
```bash
PYTHONPATH=src CUDA_VISIBLE_DEVICES="" "$TORCH_PY" scripts/run_v41.py --mode dry-run
```

### B. Standard Run from `V40_CANDIDATE.pt`
```bash
# 1. 2-segment pilot (warn mode, KL 0.02 -> 0.0 by step 5,898,240)
PYTHONPATH=src CUDA_VISIBLE_DEVICES="" "$TORCH_PY" scripts/run_v41.py \
  --mode pilot \
  --out-dir artifacts/v41_run

# 2. Verify artifacts/v41_run/pilot/pilot_report.md (all 11 metrics), then main (block mode, KL 0.0)
#    Note: --v41-adapter-lr-mult 5.0 (7.5e-6 at base 1.5e-6) is injected automatically.
#    Optional: --neural-gate-mode {warn,block,off} overrides main's default 'block'.
PYTHONPATH=src CUDA_VISIBLE_DEVICES="" "$TORCH_PY" scripts/run_v41.py \
  --mode main \
  --out-dir artifacts/v41_run \
  --max-segments 10

# 3. Pre-registered Unseen-1500 evaluation (UNSEEN_V41_21500..22999)
PYTHONPATH=src CUDA_VISIBLE_DEVICES="" "$TORCH_PY" scripts/run_v41.py \
  --mode eval-unseen \
  --out-dir artifacts/v41_run \
  --eval-checkpoint artifacts/v41_run/main/entity_token_v41_main_seg10.pt
```

### C. From-Scratch Reproduction (`--allow-from-scratch`)
```bash
# 1. Pilot from an explicit initial checkpoint (bypasses V40_CANDIDATE SHA-256 check)
PYTHONPATH=src CUDA_VISIBLE_DEVICES="" "$TORCH_PY" scripts/run_v41.py \
  --mode pilot \
  --allow-from-scratch \
  --base-checkpoint artifacts/<your_init_ckpt>.pt \
  --out-dir artifacts/v41_scratch

# 2. Main from pilot seg2 checkpoint
PYTHONPATH=src CUDA_VISIBLE_DEVICES="" "$TORCH_PY" scripts/run_v41.py \
  --mode main \
  --allow-from-scratch \
  --out-dir artifacts/v41_scratch \
  --max-segments 10

# 3. Unseen-1500 evaluation
PYTHONPATH=src CUDA_VISIBLE_DEVICES="" "$TORCH_PY" scripts/run_v41.py \
  --mode eval-unseen \
  --out-dir artifacts/v41_scratch \
  --eval-checkpoint artifacts/v41_scratch/main/entity_token_v41_main_seg10.pt
```
