# AGENTS.md — Balatro FSD Engineering & Self-Improvement Rules

## 1. Python Environments & Repository Hygiene (Strict Rule)
Never install packages into system/global Python or modify source code in the external `jackdaw-balatro` engine repository.

- **Lightweight Python (`python`)**: Schema, Rust HTTP sidecar client, and non-Torch unit tests (`PYTHONPATH=src python -m unittest discover -s tests/unit -p "test_*.py" -v`). Does **not** require `torch` or `numpy`.
- **Torch Python (`TORCH_PY`)**: **Required interpreter for PyTorch + Metal(MPS)/CUDA + `balatro_fsd._native`**. Always run `scripts/train_token_ppo.py`, `scripts/run_v31c_converge.py`, `scripts/eval_token_transformer.py`, and PyTorch/MPS unit tests with this Python.
- **`.gitignore` Hygiene**: Keep `.venv/`, `.cache/`, `data/`, `artifacts/`, `reports/`, `.opencode/`, `.agents/`, `/target/` untracked.

## 2. Canonical Schema Parity Contract & Unified FSD Core
The following three locations share `SCHEMA_VERSION = "1.0.0"` and MUST stay 1:1 synchronized:
1. Rust: `crates/balatro-core/src/schema.rs` & `extract.rs`
2. Python: `src/balatro_fsd/schema.py`
3. Steamodded Lua Bridge: `mods/balatro_fsd_bridge/BalatroFSD.lua`

Any field addition or rename requires regenerating `tests/fixtures/*.json` (`balatro-infer --export-fixtures tests/fixtures`) and passing `fixtures_parity`, `test_schema_fixtures.py`, and `test_lua_schema_parity.py`.

All strategies emit decisions through `OperationMode` (`advisor`, `autopilot`, `fsd`) + `UXGuard` and must preserve:
- **Public-State-Only Contract** (no hidden RNG, future draw order, or unrevealed reroll leaks)
- **Safety & SLA Gates**: `softlocks == 0`, `refused_actions == 0`, `max_logit_diff == 0.0`, `latency_p95_ms <= 100.0`.

## 3. Active v3.0 Architecture & Strategy (Single Source of Truth: `MASTER_PLAN.md`)
- **Ultimate Goal**: **15-deck × 8-stake single-checkpoint Gold Stake mastery** (`50%+ → 70-80%+ → 90%+`), plus live Windows Lua bridge integration.
- **Pure Physics vs. Neural Strategy**:
  - `jackdaw-balatro` (pinned upstream git dependency): read-only game engine & scoring calculator (**0 lines modified**).
  - Rust (`crates/`): 100% pure physics (218-subset scoring, `optimize_order`, `K=4` deck probe, Combat Phase 0 & 1–2-ply Shop Lookahead, PLR reset queues). **0 strategy heuristics** (`scripts/verify_solver_signoff.py` `STATIC_GATE=PASS`).
  - Neural model: **`4L d=256 EntityTokenTransformer + pointer_v1 + SubsetScorerHead`** (`state_dict` keys invariant for legacy v31/v32: `165` when `play_score_prior_init=0.0`, `166` when `>0.0`; constant buffers `persistent=False`).
- **Current Milestone & Active Run**:
  - Verified Release: **`v36a-seg6`** (`GOLD_BENCH_0..499` EMA **`30.4%`, `152/500`**, Ante `5.132`, White-100 `89.0%` / `8.09`; `64d` nonlinear physics-skip residual MLP).
  - Active `v36b` (`d5852aa`): Context-Conditioned Physics-Skip FiLM MLP + training-only Auxiliary Survival Head (`clear_blind`, `survive_next_ante`) + `val_calib_coef=8.0` (Public-State-Only, `privileged=None` at inference).
- **Observation Versions**:
  - `v7 (186/666)`, `v8_physics (190/825)`, `v9_all_deck (211/825)` — all kept 1:1 Rust↔Python bit-exact (`max_abs_diff == 0.0`).
- **Sealed Holdout Hygiene**:
  - `GOLD_HOLDOUT1_0..999` and `SEALED_HOLDOUT2` are strictly reserved for final Stage D evaluation only.
  - Development evaluations use `DIAG_PROBE_W_0..99` (White 100), `STAKE_DIAG_0..99` (Stakes 4–8), and `GOLD_BENCH_0..499` (Gold 500).

## 4. Hardware Budget & Safety Guardrails
- **Device-Neutral Design**: Optimizations must work cleanly across CPU, MPS, and CUDA.
- **Memory Guard**: Keep total RAM within 80% of host memory; stop immediately if RAM usage exceeds 85% or SWAP grows by more than 2GB.
- **Execution Rules**:
  - Use long-running background processes with completion wakeups instead of `tmux`.
  - Avoid shell `sleep` polling or periodic crons; rely on completion/notification wakeups.
  - **Never rebuild or overwrite `src/balatro_fsd/_native.abi3.so` while training or evaluation is running.**
  - macOS PyO3 release build flags (required for clean dynamic loading):
    ```bash
    RUSTFLAGS="-C link-arg=-undefined -C link-arg=dynamic_lookup" cargo build --release -p balatro-py --features pyo3/extension-module
    ```
    Always verify `otool -L src/balatro_fsd/_native.abi3.so` contains no dynamic `libpython3.*` / `Python.framework` links.

## 5. Standard v3.0 Training & Evaluation Workflow
- **Online Async PPO**: `scripts/train_token_ppo.py` (`--async-ring-buffer --auto-hw --policy-head-mode pointer_v1 --enable-subset-scorer`).
- **Convergence Driver (Stage B `v31c`)**: `scripts/run_v31c_converge.py` built on `src/balatro_fsd/training/segment_runner.py` (3-stage LR ladder, White-100 guard, crash-safe partial resume, rolling milestones).
- **Evaluation**: `scripts/eval_token_transformer.py` (native batched `NativeEvalArena`, `--obs-version {v7,v8_physics,v9_all_deck}`).
- **Configs**: Preserve `configs/v15*`, `configs/v16*`, `configs/v17*`, `configs/v18*`, and all milestone checkpoints (`artifacts/entity_token_v*.pt`).
- **Privacy Rule**: Zero personal absolute paths, usernames, hostnames, or IPs in code, docs, or reports.

## 6. Standard Verification Commands
```bash
# Rust checks & tests (run only when no training process holds _native.abi3.so)
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Lightweight Python unit tests (no torch/numpy required)
PYTHONPATH=src python -m unittest discover -s tests/unit -p "test_*.py" -v

# Full Python + PyTorch/MPS + Native unit tests (TORCH_PY)
PYTHONPATH=src "$TORCH_PY" -m unittest discover -s tests/unit -p "test_*.py" -v

# Physics, parity, and solver sign-off audits
PYTHONPATH=src "$TORCH_PY" scripts/verify_r1_r2_audit.py
PYTHONPATH=src "$TORCH_PY" scripts/verify_solver_signoff.py
```

## 7. Performance Optimization & Audit Standard (Mandatory)
Every performance analysis, profiling, or optimization task MUST execute these 7 steps in order and report command-backed evidence. No estimates, skipped gates, or unverified changes.

1. **Hardware & Toolchain Measurement**: Measure directly via commands (`sysctl`, `uname`, `rustc --version`, `cargo --version`, `TORCH_PY` torch build, `llvm-profdata`, etc.): CPU P/E core topology, L1/L2/SLC cache, cache line size (e.g. 128B), GPU, RAM, OS version. Never assume.
2. **Latest Library & Changelog Gap Analysis**: Compare installed core stack (PyTorch, Rust/Cargo, PyO3, NumPy, mimalloc, key crates) against latest stable releases; review official changelogs for new native kernels, compiler optimizations, regressions, and breaking changes that affect current bottlenecks.
3. **Code + Training Log Correlation**: Read-only parse `artifacts/*_steering_report.txt` and latest `artifacts/entity_token_*.log`; correlate `s/cyc`, `collect_s`, `pre_ev`, `staleness_kl`, `sub_ent`, `shM`, rollout `gold_8`/`white_1` Ante, and death zones (`D1-3`/`D4-5`/`D6-7`/`A7->W`) with code hot paths before ranking priorities.
4. **Mechanical Static Analysis First**: Before manual code reading, run:
   ```bash
   uvx vulture src scripts tests --min-confidence 80
   uvx ruff check --select F,B,PERF,SIM,PIE src scripts tests
   CARGO_BUILD_JOBS=8 cargo clippy --workspace --all-targets -j 8 -- -W dead_code -W unreachable_code -W unused_imports -W clippy::perf -W clippy::redundant_clone
   ```
   Classify real bugs/dead code/perf anti-patterns separately from false positives. All Python static analysis MUST use `uvx` isolated only; never install into system/global/project `.venv`.
5. **Latest Official Docs & Benchmark Verification**: Cross-check every proposed optimization against current Apple Silicon / PyTorch MPS / CUDA / Rust official docs, issues, and benchmarks. Pre-block hardware traps: MPSGraph shape leaks, bf16 softmax NaN, 128B cache lines, Speed Bias, non-device-neutral paths, fp32 violations (`softmax`/KL/HL-Gauss MUST stay fp32).
6. **Pre/Post Bitwise (0-ULP) Verification Gate**:
   - **Rust changes**: 256 envs × 128 steps, 20 output buffers SHA-256 exact match (`hash_mismatches=[]`, `steering_exact=True`) + `verify_solver_signoff.py` (`STATIC_GATE=PASS`, `max_abs_diff=0.0`) + `cargo test --workspace` + `otool -L` clean (no dynamic `libpython3.*`/`Python.framework`) + clippy `-D warnings`.
   - **Python/model changes**: pre/post path-equivalence unit tests (exact transforms 0-ULP; algebraic fusion `allclose <= 1e-6`; non-equivalent, bf16, or RL-math changes require separate quality A/B) + 5-cycle MPS/CUDA A/B (`NaN/Inf/Error = 0`, flat RSS, normal `pre_ev`/`staleness_kl`/`sub_ent`).
7. **Live Training Non-Interference**: While any training process is alive, ONLY a separate git worktree + `CARGO_BUILD_JOBS=8` + CPU-only validation is allowed. Main merge, `_native.abi3.so` replacement, and GPU/MPS benchmarks MUST wait until the training segment ends. Never `git push`.

### 7.1 Rejected Optimizations & Closed Dead Ends (Do Not Re-Propose Unless HW or Major PyTorch/Rust Version Changes)
1. --producer-pingpong (128+128): Measured slower on M5 Ultra PyTorch 2.16 MPS (9.06s -> 11.66s/cyc). Keep default=False.
2. --producer-compile (torch.compile on MPS): Measured slower than eager on M5 Ultra PyTorch 2.16 MPS. Keep default=False.
3. mimalloc 3.7.3 (libmimalloc-sys 3.7.3): Measured +2.38% slower on 256x128 24T CPU bench (2069.70ms -> 2118.89ms vs 0.1.52/v3.3.2). Keep 0.1.52.
4. Python PLRBatchManager (plr.py): Forces async ring OFF (+1.5~3.0s/cyc regression). Replaced by Rust-native async-compatible FDR (fdr.rs, +0.003s/cyc).
5. FIXED_BUCKETS intermediate buckets: Rejected due to MPSGraph shape-cache leak risk.
6. Producer bf16 expansion: Rejected due to parity/numerical risk (keep softmax/KL/HL-Gauss/GAE fp32).
7. minibatch_size=8192: Rejected (alters RL optimization math).
8. Continuous Batching: Rejected (introduces Ante 1-2 PPO Speed Bias).
9. &Game direct token encoder rewrite: Rejected (<0.01s/cyc gain vs large maintenance surface).
10. Blind d_model scaling (d=256 -> 384+) while L0..L3 E90 << 160 and dorm% < 5%: Rejected; fix readout/credit assignment/search first (cf. SpireNet 4L d=224 79.7% vs 8L d=384 81.6%).
11. 1~2-ply Shop Lookahead default ON while valECE > 0.12: Tested on v32b_seg16 (24.6% -> 23.0~24.2%) and v33b_seg6 (28.0% -> 27.4~27.8%); keep OFF by default until valECE < 0.08 or multi-turn Closed-loop Rollout is built.
12. v35b 1-round shop_combat closed-loop rollout (v34_seg6 GOLD_BENCH_0..499: 28.80% -> 23.20%, -5.60%p): 미교정 Value Head(valECE 0.14~0.18) + 1라운드 근시안 편향으로 장기 스케일링·이자 과소평가.
   - combat_hl1_only 핀포인트 롤아웃 추가 검증 (v35a_ext_seg6 GOLD_BENCH_0..499: 29.60% -> 29.20%, -0.40%p, hl1F 235 -> 220, Arena p95 9.85ms -> 215.96ms): 미교정 valECE 0.1638 하에서는 핀포인트 롤아웃도 기본 OFF 유지.

## 8. RL Training Diagnostics, Telemetry & Report Standard (Mandatory)
1. **Mandatory Per-Segment & Eval Telemetry**:
   - **Win/Survival**: White%, Gold%, Avg Ante, Death Buckets (`D1-3`, `D4-5`, `D6-7`, `A7->W`)
   - **Combat Decision Audit**: `missed_oneshot_total` decomposed into Macro (`Discard` / `SellJoker` / `Other`) vs `Subset`, plus `hands_left==1` fatal count (`hl1_fatal`)
   - **Representation, Layer & Plasticity Health**: `final_cls` vs `mean_pool` Activation Effective Rank (centered/uncentered), `E90` dimension, `cls_to_pool_ratio`, `cos(Blind, Shop)`, per-layer `layer_eff_ranks` / `layer_e90`, FFN `dormant_pct_per_layer` / `dormant_pct_mean`, and 5-group `module_grad_norms` / `module_update_ratios` (`encoder`, `readout`, `macro_head`, `subset_head`, `value_head`)
   - **Policy & Critic Health**: `macro_ent`, `sub_ent`, `shop_ent`, `pack_ent`, `pre_ev`, `pre_ev_blind`, `pre_ev_shop`, `val_ece` (10-bin HL-Gauss ECE), `trainer_lr`, `staleness_kl`
2. **Mandatory Red-Flag & Escalation Rules**:
   - **`CLS_COLLAPSE`** (`final_cls_e90 <= 16` or `cls_to_pool_ratio < 0.60`): Do NOT blindly scale `d_model`; inspect/fix readout pooling or head separation first.
   - **`MACRO_MISS`** (`missed_oneshot_total >= 20` and `macro_miss_share >= 0.70`) or **`HL1_FATAL`**: Diagnose macro head / credit assignment (Two-timescale GAE, phase separation) before blaming subset scorer.
   - **`SUB_ENT_LOW`** (`sub_ent < 0.80`) or **`SHOP_ENT_NULL`**: Flag exploration collapse or logging regression immediately; never ignore null entropy fields.
   - **`DORMANT_HIGH`** (`dormant_pct_mean >= 0.20`): Plasticity loss / dead FFN neurons — investigate LR/reset/ReDo before scaling width.
   - **`FREEZE_WARN`** (`readout` or `macro_head` `update_ratio < 1e-5`): Stalled parameter group — diagnose gradient starvation or LR decay before declaring convergence.
3. **Capacity Saturation vs Fake Convergence Verdict Rule**:
   - **Scaling Eligibility (`6L × d=256` depth scaling A/B)**: `cls_to_pool_ratio >= 0.70` AND `policy_head_in_e90 >= 30` AND `val_ece < 0.08` AND `dormant_pct_mean < 5%` AND `update_ratio >= 1e-5`. Once these representation/calibration gates are cleared alongside a Win% plateau, `6L × d=256` depth scaling A/B is permitted (note: the earlier `L0..L3 & mean_pool E90 > 160` requirement is retired as unrealistic for well-formed low-rank Transformers).
   - **Fake Convergence**: `dormant_pct_mean >= 20%` OR `final_cls_e90 <= 16` OR `update_ratio < 1e-5` (`readout`/`macro_head`). Do NOT scale model size; fix readout, plasticity, or credit assignment first.
4. **Mandatory Report Format for All Training, Eval, and Architecture Audits**:
   - Every training milestone, eval summary, or architecture recommendation report MUST include: (a) Win & Death-Bucket table, (b) Macro vs Subset `missed_oneshot` + `hl1_fatal` breakdown, (c) Representation/Layer/Plasticity Health metrics (`final_cls` `E90`, `cls/pool` ratio, Blind-Shop cosine, `L0..L3 E90`, `dorm%`, `evB/evS`, `valECE`), (d) Active Flags and root-cause verdict.
   - Never conclude "model capacity ceiling" from Win% plateau alone without citing Weight Rank, Activation Effective Rank / `E90`, and `dormant_pct`.
5. **Discounted `V(s)` vs. Undiscounted `val_ece` Structural Gap (Critical Interpretation Rule)**:
   - `ValueCalibrationTracker` compares `gamma=0.996` discounted HL-Gauss `V(s)` (`E[gamma^(T-t) * win]`, typically `0.25–0.35` on mid-run winning trajectories) against **undiscounted** binary `{0, 1}` episode win outcomes.
   - This creates an irreducible **`~0.12–0.16` `val_ece` floor** even when `pre_ev >= 0.93`. Do **not** keep inflating `val_calib_coef` blindly on the discounted critic to chase `val_ece < 0.08`.
   - **Textbook Resolution (`v37a`)**: Keep `gamma=0.996` HL-Gauss `value_head` strictly for PPO GAE, and train the existing **`p_win_head` as an undiscounted (`gamma=1.0`) calibrated win-probability predictor** (masked binary MC win BCE, Public-State-Only) for true `val_ece < 0.08` and Tier-2/3 Search evaluation.

## 9. Checkpoint Distribution Policy (GitHub Releases)
- **No Checkpoints in Git History**: Large `.pt` checkpoints and `artifacts/` MUST NEVER be committed to Git history; keep them untracked via `.gitignore`.
- **Release Asset Distribution**: Milestone checkpoints (for Windows 11 live inference, backup, or sharing) are distributed as GitHub Releases assets via:
  ```bash
  gh release create <tag> <checkpoint.pt>
  ```
- **Required Release Note Fields**: Every checkpoint release note MUST record:
  1. `main` commit hash
  2. File SHA-256 and size (MB)
  3. `GOLD_BENCH_0..499` and `WHITE_100` win rates, mean Ante, and key flags
  4. Public-State-Only / EMA inference compatibility (`privileged=None` at inference)
