# V42 Readout 1–2 Segment A/B Pilot — Engineering Design Specification

- **Status**: Pilot Design (Single-Variable Architecture A/B)
- **Pilot Runner**: `scripts/run_v42.py --mode readout-ab` (orchestrating `scripts/run_v32a_converge.py` / `scripts/train_token_ppo.py` / `scripts/eval_token_transformer.py`)
- **Base Commit Reference**: `main` `5fb0fa2` (Stage 2 eval telemetry merged; `c_base` `offers`/`picks` exclusion subsequently fixed in `0834f0c`, `metrics.rs:145-158`)
- **Obs / Physics Layout**: `v11_zero_drop_p2` + `physics_summary_version=2` (`GLOBAL_TOKEN_DIM_V11=252`, `GROUP_FLAT_DIM_V11=1497`)
- **Rule Compliance**: Zero-Heuristic Pure-RL, Public-State-Only inference, Fighting-Spirit Standard Defaults ON, repo-relative paths only, Python interpreter via `$TORCH_PY`.

---

## 1. Diagnosis Recap (Verified Ground Truth)

### 1.1 Diag A Measurements — V41 `seg6` Baseline

Measured directly on `artifacts/v41_run/main/entity_token_v41_main_seg6.pt` (SHA-256 `8ce70ae7...253482`):

| Metric | V41 `seg6` Value | Interpretation |
|---|---:|---|
| `layer_e90` (`[L0, L1, L2, L3]`) | `[22, 25, 23, 10]` | Healthy mid-stack diversity (`22–25`), abrupt rank collapse at final layer `L3` (`10`) |
| `mean_pool_e90` | `39` | Rich sequence-level representation remains present in token states |
| `final_cls_e90` | `9` | Severe `CLS_COLLAPSE` (`<= 16`) |
| `policy_head_in_e90` | `13` | Policy head is starved of effective rank |
| `value_head_in_e90` | `17` | Value head is moderately starved relative to `mean_pool` |
| `cls_to_pool_ratio` | `0.4399` | Deep below healthy threshold (`< 0.60` red-flag; scaling gate `>= 0.70`) |
| `blind_shop_cos` | `0.9103` | Blind and Shop representations heavily aligned (phase confusion) |
| `dormant` (`dormant_pct_mean`) | `0.34%` | No FFN plasticity death (`<< 5%`); **not** a capacity or dead-neuron problem |

**Core Diagnostic Conclusion**: The encoder stack (`L0..L2`) and token pool (`mean_pool_e90=39`) preserve usable strategic information with minimal dormancy (`0.34%`). The bottleneck is localized at the **`L3[0]` CLS readout projection**, which collapses effective rank from `39` down to `9` and compresses Blind/Shop separation (`cos=0.9103`).

### 1.2 Why V41 Additive Residual (`v41_cls_readout`) Failed to Break `L3[0]` Dominance

In V41, `v41_cls_readout` was wired as an **additive residual** on top of the existing `L3[0]` (`encoded[:, 0, :]`) token:

1. **Zero-Init Anchor Bias**: V41 initialized `v41_cls_readout_proj` at `0.0` (`--v41-cls-readout-init-std 0.0`) so step 0 would be 0-ULP equivalent to V40.
2. **Gradient Shadowing Over 800 Cycles**: Because downstream `policy_head` and `value_head` weights were already co-adapted to the low-rank `L3[0]` manifold, the critic and policy gradients immediately reinforced `L3[0]` directions. Meanwhile, the additive branch could only inject small orthogonal perturbations without down-weighting `L3[0]`.
3. **No Convex Attenuation Mechanism**: In an additive form `cls_out = L3[0] + pooled_delta`, removing variance from `L3[0]` requires `pooled_delta` to actively *cancel* `L3[0]` coordinates across all channels under a small RL LR (`1.5e-6`). Across 800 cycles this never shifted representation authority away from `L3[0]` (`final_cls_e90=9`, `cls_to_pool_ratio=0.4399`).

### 1.3 Telemetry & Eval Contract Readiness (Stage 2 / `c_base` Cleanup)

Before executing the V42 readout pilot, evaluation observability defects have been resolved:

- **Stage 2 (`8c3a884` / `5fb0fa2`)**:
  - `winning_hands` producer wired and verified (`available=True`).
  - Direct-use `c_*` Spectral telemetry records consumed cards rather than passive sightings (`used > 0`; `c_base used=0` already fixed on `5fb0fa2`).
  - Eval SLA contract emitted and verified (`sla.passed=True`).
- **`c_base` `offers`/`picks` Cleanup (Resolved in `0834f0c`)**:
  - Fixed via `is_card_telemetry_set(card_set)` (`Joker|Tarot|Planet|Spectral` allowlist) in `crates/balatro-infer/src/eval_arena/metrics.rs:145-158` (verified in `eval_arena/tests.rs:2056-2063`).

---

## 2. A/B Architecture Specification

All three modes share identical encoder weights, observation layout (`v11_zero_drop_p2`, `physics_summary_version=2`), token pool construction, and downstream heads. The **only** architectural variable is how `cls_out` is constructed before `self.norm(...)` (preserving optional `context_fuse` residual if enabled).

### 2.1 Common Pooled Readout Branch

From the transformer layers `L0, L1, L2, L3` (each hidden dim `d_model = 256`), apply masked **Mean + Max** pooling across valid tokens per layer and concatenate:

```text
4 layers (L0..L2 + L3) × 2 pool stats (Mean, Max) × 256 = 2048 dims
pooled_out = v41_cls_readout_proj(v41_cls_readout_ln(concat_masked_mean_max_L0_L3))  # [B, 256]
```

### 2.2 Mode Comparison

| Variant | Flag (`--v42-readout-mode`) | Readout Equation (before `self.norm`) | Extra `state_dict` Keys | Initialization |
|---|---|---|---|---|
| **Control** | `legacy` | `cls_out = L3[0] + pooled_out` *(V41 `seg6` exact)* | `0` (backward compatible, 0-ULP) | Inherited from V41 `seg6` |
| **Arm A (Option 1)** | `direct_pool_replace` *(normalized alias: `replace`)* | `cls_out = pooled_out` *(`L3[0]` removed from main readout)* | `0` new keys beyond V41 readout | Xavier normal (`gain=0.5`) if `v41_cls_readout_init_std <= 0.0` |
| **Arm B (Option 3)** | `balance_gate` | `g = sigmoid(v42_readout_gate)`<br>`cls_out = (1 - g) * L3[0] + g * pooled_out` | `+1` (`v42_readout_gate`, shape `[256]`) | `v42_readout_gate` filled with `--v42-readout-gate-init -2.0` (`g_0 ≈ 0.119`) |

### 2.3 Control — `v42_readout_mode="legacy"`

- Exact V41 `seg6` behavior; 0-ULP backward compatible.
- Zero extra `state_dict` keys.
- Used as the reference baseline (`artifacts/v41_run/main/entity_token_v41_main_seg6.pt` metrics and Diag A snapshot).

### 2.4 Arm A (Option 1) — `v42_readout_mode="replace"`

- **Structural Change**: Removes `L3[0]` (`encoded[:, 0, :]`) entirely from the main readout path.
- **Dataflow**: Feeds the masked `L0..L2 + L3` Mean+Max pooled projection (`2048 -> LayerNorm -> Linear(256)`) directly into `self.norm(...)`, preserving the optional `context_fuse` residual when enabled.
- **Warm-Start Safeguards (Mandatory for `replace`)**:
  Because cutting `L3[0]` breaks step-0 input coordinates for the warm-started heads, all five safeguards are strictly enforced:
  1. `--critic-warmup-updates 4` — re-aligns `value_head` to the new pooled readout before full policy updates move weights.
  2. `--v42-backbone-lr-mult 0.25` — protects already-healthy `L0..L2` representations (`E90=[22,25,23]`) from shock gradients during head re-alignment.
  3. `--v42-head-lr-mult 5.0` — accelerates policy/value head re-adaptation to the pooled coordinate frame.
  4. `--v41-adapter-lr-mult 10.0` — accelerates `v41_cls_readout_ln.*`, `v41_cls_readout_proj.*` (and `new_feat_*`) convergence.
  5. **Non-zero Readout Init**: When `v41_cls_readout_init_std <= 0.0` in `replace` mode, initialize `v41_cls_readout_proj` with **Xavier normal (`gain=0.5`)**. All-zero initialization is **forbidden** in `replace` mode (it would collapse `cls_out` to `0` and kill gradients).

### 2.5 Arm B (Option 3) — `v42_readout_mode="balance_gate"`

- **Structural Change**: Introduces a learnable per-channel convex interpolation gate between `L3[0]` and `pooled_out`:
  ```text
  g = sigmoid(v42_readout_gate)            # shape [d_model=256], per-channel in (0, 1)
  cls_out = (1.0 - g) * cls_out + g * pooled_out
  cls_out = self.norm(cls_out)             # preserves optional context_fuse residual if enabled
  ```
- **Initialization**: `--v42-readout-gate-init -2.0` gives `g_0 = sigmoid(-2.0) ≈ 0.119`, preserving ~88.1% of the V41 `seg6` signal at step 0 while providing a smooth, differentiable path to shift per-channel authority directly toward `pooled_out` without additive cancellation.
- **Required Gate Telemetry**: Per-cycle and per-segment diagnostics MUST emit `v42_readout_gate_stats`:
  - `mean`: mean of `sigmoid(v42_readout_gate)` across all 256 channels
  - `min`: minimum channel gate value
  - `max`: maximum channel gate value
  - `pct_above_50`: percentage of channels with `g > 0.5`

---

## 3. Controlled Single-Variable Pilot Protocol

### 3.1 Fixed Experimental Controls

Both Arm A and Arm B launch from the **exact same checkpoint** and share identical environment, optimizer, and gating settings so any divergence is attributable strictly to `v42_readout_mode`:

| Parameter | Locked Value | Notes |
|---|---|---|
| Start checkpoint | `artifacts/v41_run/main/entity_token_v41_main_seg6.pt` | SHA-256 `8ce70ae7...253482` verified (fail-closed) before launch |
| Deck / Stake | Red Deck (`b_red`), Gold Stake (`8`) | Single-deck control matching V41 `seg6` |
| Budget per arm | `2` segments × `100` cycles/seg (`200` cycles) | `6,553,600` env steps at `32,768` steps/cycle |
| Weight decay | `--weight-decay 1e-4` | Shared across both arms |
| FDR replay config | `--fdr-min-ante 1`, `--pwin-calib-mask-fdr-replay` | Matches V41 early-Ante coverage & clean undiscounted `p_win` BCE |
| Neural utilization gate | `--neural-gate-mode warn` | Non-blocking during 2-segment pilot; all flags logged |
| Fighting-spirit defaults | **ON** (`STANDARD_DEFAULTS`) | `loss_terminal_score_coef=0.01`, `value_v_min=-0.1`, `score_ratio_tie_tau=0.03` (Arm A overrides `critic_warmup_updates=4`) |
| Pure-RL / Heuristic rule | Zero-Heuristic Pure-RL | No action filters, no VSR-ExIt bias caps (`exit_coef=0.0`) |
| Output root | `artifacts/v42_readout_ab` | Separate subdirs per arm + unified comparison report |

### 3.2 Arm-Specific Overrides

| Flag | Arm A (`replace`) | Arm B (`balance_gate`) |
|---|---|---|
| `--v42-readout-mode` | `replace` | `balance_gate` |
| `--v42-readout-gate-init` | *(unused)* | `-2.0` (`g_0 ≈ 0.119`) |
| `--critic-warmup-updates` | `4` | `2` *(standard default)* |
| `--v42-backbone-lr-mult` | `0.25` | `1.0` *(default)* |
| `--v42-head-lr-mult` | `5.0` | `1.0` *(default)* |
| `--v41-adapter-lr-mult` | `10.0` | `5.0` *(V41 default)* |
| `v41_cls_readout_proj` init | Xavier normal (`gain=0.5`) if `init_std <= 0.0` | Inherited from V41 `seg6` |

### 3.3 Exact Reproducible CLI Commands

```bash
# 0. Pre-flight: dry-run validates start checkpoint SHA-256 and prints resolved commands for both arms
PYTHONPATH=src "$TORCH_PY" scripts/run_v42.py \
  --mode readout-ab \
  --dry-run \
  --arm both \
  --segments 2 \
  --out-dir artifacts/v42_readout_ab

# 1. Run Arm A only (Option 1: direct_pool_replace, alias: replace)
PYTHONPATH=src "$TORCH_PY" scripts/run_v42.py \
  --mode readout-ab \
  --arm direct_pool_replace \
  --segments 2 \
  --out-dir artifacts/v42_readout_ab

# 2. Run Arm B only (Option 3: balance_gate)
PYTHONPATH=src "$TORCH_PY" scripts/run_v42.py \
  --mode readout-ab \
  --arm balance_gate \
  --segments 2 \
  --out-dir artifacts/v42_readout_ab

# 3. Run both arms sequentially (emits side-by-side comparison report automatically on completion; do NOT pass --compare, which short-circuits without training)
PYTHONPATH=src "$TORCH_PY" scripts/run_v42.py \
  --mode readout-ab \
  --arm both \
  --segments 2 \
  --out-dir artifacts/v42_readout_ab

# 4. Re-generate comparison report from existing arm outputs without retraining
PYTHONPATH=src "$TORCH_PY" scripts/run_v42.py \
  --mode readout-ab \
  --out-dir artifacts/v42_readout_ab \
  --compare-only
```

> **Note on Hardware & Safety**: Never rebuild or overwrite `src/balatro_fsd/_native.abi3.so` while either pilot arm is running. Keep host RAM under 80% (stop if `> 85%` or swap growth `> 2GB`). Do not run Arm A and Arm B concurrently on the same GPU/MPS device.

---

## 4. Pre-Registered Decision Matrix (Arm A vs Arm B vs Fallback)

All targets are locked **before** launching the pilot. Evaluation uses development probes (`GOLD_BENCH_0..499`, `DIAG_PROBE_W_0..99` / `WHITE_100`). Sealed holdout prefixes (`GOLD_HOLDOUT1*`, `SEALED_HOLDOUT*`) remain strictly untouched.

### 4.1 Structural Health Targets (Representation Unblocking)

| Metric | V41 `seg6` Baseline | Pilot Target | Red-Flag Floor |
|---|---:|---:|---:|
| `policy_head_in_e90` | `13` | `>= 25` | `< 16` |
| `final_cls_e90` | `9` | `>= 20` | `<= 16` (`CLS_COLLAPSE`) |
| `cls_to_pool_ratio` | `0.4399` | `>= 0.70` | `< 0.60` (`CLS_COLLAPSE`) |
| `blind_shop_cos` | `0.9103` | `< 0.85` *(진단 목표)* | `>= 0.90` |
| `v42_readout_gate_mean` *(Arm B only)* | `N/A` | `> 0.30` | `<= 0.15` (gate stuck at init) |

> Note: `blind_shop_cos < 0.85` is a **pilot diagnostic target**, not a hard `6L+` scaling blocker (`AGENTS.md §8.3` governs scaling eligibility).

### 4.2 Performance, Calibration & Safety Targets

| Metric | Pilot Target / Requirement | Notes |
|---|---|---|
| `GOLD_BENCH_0..499` Win% | `>= 27.2%` *(or clear upward slope seg1 -> seg2)* | Recovery above V40/V41 plateau |
| `WHITE_100` (`DIAG_PROBE_W_0..99`) Win% | `>= 85.0%` | Guards against early-game competence regression |
| `mean_ante` | Tracked (`GOLD_BENCH_0..499`) | Higher is better; no regression vs baseline |
| `D1–3` death rate | Tracked (`GOLD_BENCH_0..499`) | Confirm no early-Ante shock collapse |
| `hl1_fatal` | Tracked (`hands_left == 1` fatal count) | Pair with Macro vs Subset `missed_oneshot` breakdown |
| `val_ece_pwin_g` | `< 0.08` | Game-weighted undiscounted `p_win_calib_head` ECE |
| `strategic_diversity.winning_hands` | `available == True` | Verified Stage 2 producer contract |
| `strategic_diversity` Spectral `c_*` | `used > 0` | Direct-use consumption telemetry (not passive offers) |
| `strategic_diversity.unclassified_keys` | `== 0` *(resolved in `0834f0c`)* | `c_base` excluded via `is_card_telemetry_set` allowlist (`metrics.rs:145-158`) |
| `sla.passed` | `True` | `softlocks == 0`, `refused_actions == 0`, `max_logit_diff == 0.0`, `latency_p95_ms <= 100.0` |
| Numerical integrity | `NaN == 0`, `Inf == 0` | Required across all 200 cycles and eval passes |

### 4.3 Explicit Tie-Break & Fallback Rules

| Outcome Pattern | Verdict | Rationale / Next Action |
|---|---|---|
| Both Arm A (`replace`) and Arm B (`balance_gate`) cleanly recover Gold Win% and clear structural targets | **Promote Arm A (`replace`)** | Permanently removes the `L3[0]` bottleneck with zero extra gate parameters and a simpler forward path. |
| Arm A suffers unrecovered collapse within 2 segments, while Arm B lifts `policy_head_in_e90 >= 22` and recovers Gold Win% | **Promote Arm B (`balance_gate`)** | Convex gating safely migrates readout authority without warm-start destabilization; continue tracking `v42_readout_gate_stats` in V42 main. |
| Arm A clears structural targets with a positive seg1→seg2 Win% slope (still recovering at seg2) and beats Arm B on `policy_head_in_e90` / `blind_shop_cos` | **Extend Arm A (+1–2 segs)** *(only if `WHITE_100 >= 85%` & `sla.passed=True`)* | Re-evaluate before committing to multi-deck main training. |
| Neither arm clears structural lift (`policy_head_in_e90 < 22` and `final_cls_e90 < 20`) or both fail safety/SLA gates | **STOP & Diagnose** | Do **not** launch V42 Tier-1 multi-deck main. Audit gradient flow across `v41_cls_readout_proj`, LR multipliers, `layer_e90`, `dormant_pct_mean`, and `module_update_ratios` before proposing a new readout hypothesis. |

---

## 5. Transition to V42 Tier-1 Multi-Deck + PLR Main Training

Once the winning readout mode (`WINNER_MODE ∈ {replace, balance_gate}`) is selected from the Decision Matrix, V42 main training combines that readout with the Rust-native Phase 1 multi-deck & PLR infrastructure (`docs/archive/plans/V42_PHASE1_MULTIDECK_PLR_IMPL.md`):

### 5.1 Next-Stage Configuration

| Component | Setting | Purpose |
|---|---|---|
| Readout mode | `--v42-readout-mode <WINNER_MODE>` | Carries forward the validated `L3[0]` fix (if `balance_gate`, inherit trained `v42_readout_gate` from pilot seg2) |
| Deck mixture | `--deck-mixture "<standard_backs_spec>"` | Tier-1 selected or all 15 standard backs (`b_red`, `b_blue`, `b_yellow`, ...; `b_challenge` rejected); deterministic FNV-1a + SplitMix64 seed hashing (`"{run_seed}\x1fdeck"`) ensures exact replay reproducibility |
| PLR / Weighted FDR | `--fdr-weighted-selection` (`--fdr-min-ante 1 --fdr-max-ante 5 --fdr-mix-ratio 0.25`) | Enables priority × staleness sampling weight: `weight = (max(priority, 0) + 1) * (1 + staleness)` |
| Calibration masking | `--pwin-calib-mask-fdr-replay` | Keeps `p_win_calib_head` BCE calibrated on natural (non-replay) episode distributions |
| Regularization | `--weight-decay 1e-4` | Matches pilot setting to stabilize long-horizon multi-deck scaling |
| Evaluation tracking | `by_deck_stake` telemetry (`"{deck}:s{stake}"`) | Per-deck/stake `episodes`, `wins`, `losses`, `truncated`, `win_rate_pct`, `mean_ante`, and `death_ante_buckets` in steering JSON and eval reports |
| Neural gate mode | `--neural-gate-mode block` | Escalated from pilot `warn` mode to fail-closed `block` for main training |

### 5.2 Representative Main Launch Shape

```bash
PYTHONPATH=src "$TORCH_PY" scripts/run_v42.py \
  --mode main \
  --resume artifacts/v42_readout_ab/<winner_arm>/entity_token_v42_<winner_arm>_seg2.pt \
  --obs-version v11_zero_drop_p2 \
  --physics-summary-version 2 \
  --v42-readout-mode <WINNER_MODE> \
  --weight-decay 1e-4 \
  --neural-gate-mode block \
  --deck-mixture "<tier1_or_all_standard_backs>" \
  --fdr-weighted-selection \
  --fdr-min-ante 1 \
  --fdr-max-ante 5 \
  --fdr-mix-ratio 0.25
```
> Note: `--pwin-calib-mask-fdr-replay` is trainer-only (`scripts/train_token_ppo.py:551`) and is injected automatically by `scripts/run_v42.py:197,478` via `--extra-train-flag` (do **not** pass it directly on `run_v42.py` CLI).

### 5.3 Mandatory Per-Segment Report Requirements

Every V42 pilot and main segment report must include:
1. Win & Death-Bucket table (`WHITE_100`, `GOLD_BENCH_0..499`, `mean_ante`, `D1–3` / `D4–5` / `D6–7` / `A7->W`; plus `by_deck_stake` in multi-deck main).
2. Combat Decision Audit (`missed_oneshot_total` split into Macro `Discard`/`SellJoker`/`Other` vs `Subset`, plus `hl1_fatal`).
3. Representation, Layer & Plasticity Health (`layer_e90`, `mean_pool_e90`, `final_cls_e90`, `policy_head_in_e90`, `value_head_in_e90`, `cls_to_pool_ratio`, `blind_shop_cos`, `dormant_pct_mean`, `v42_readout_gate_stats` for Arm B, 5-group `module_update_ratios`).
4. Policy, Critic & Calibration Health (`macro_ent`, `sub_ent`, `shop_ent`, `pack_ent`, `pre_ev_blind`, `pre_ev_shop`, `val_ece`, `val_ece_pwin_g`, `staleness_kl`).
5. Strategic Diversity & SLA (`winning_hands.available`, Spectral `used`, `unclassified_keys`, `sla.passed`, `NaN/Inf` counts) and active red-flags verdict.
