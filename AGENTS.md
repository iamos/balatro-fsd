# AGENTS.md — Balatro FSD Engineering & Self-Improvement Rules

## 1. Python Environments & Repository Hygiene (Strict Rule)
Never install packages into system/global Python or modify vendored upstream files under `vendor/jackdaw-balatro/` (preserve upstream bytes at the pinned commit; see `vendor/jackdaw-balatro/UPSTREAM.md`).

- **Lightweight Python (`python`)**: For explicitly selected non-Torch tests only (e.g. schema/Lua parity). Full `tests/unit` discovery imports `torch`/`numpy` in 43+ test modules, so use `TORCH_PY` for the full suite; do not advertise full discovery as torch/numpy-free.
- **Torch Python (`TORCH_PY`)**: Environment variable `TORCH_PY` must point to the Python interpreter with PyTorch + `balatro_fsd._native`. Always run `scripts/train_token_ppo.py`, `scripts/run_v32a_converge.py`, `scripts/run_v38_pipeline.py`, `scripts/eval_token_transformer.py`, and PyTorch unit tests with `"$TORCH_PY"`. Docs/reports/commits must use env vars or relative paths, never personal absolute paths.
- **`.gitignore` Hygiene**: Keep `.venv/`, `.cache/`, `data/`, `artifacts/`, `reports/`, `.opencode/`, `.agents/`, `/target/` untracked.
- **Single-Branch Push Policy**: Public repository uses single-branch `origin/main` fast-forward pushes only (no PRs). Never force-push and never push while active training working-tree patches are uncommitted.

## 2. Canonical Schema Parity Contract & Unified FSD Core
The following locations share `SCHEMA_VERSION = "1.0.0"` and MUST stay 1:1 synchronized:
1. Rust: `crates/balatro-core/src/schema.rs` & `extract.rs`
2. Python: `src/balatro_fsd/schema.py`
3. Steamodded Lua Bridge (legacy): `mods/balatro_fsd_bridge/BalatroFSD.lua`
4. Standalone Pure Lovely Lua Mods (S2/S3): `mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua`, `mods/BalatroFSD_ActionDispatcher/BalatroFSD_ActionDispatcher.lua`

Any field addition or rename requires regenerating `tests/fixtures/*.json` (`cargo run -p balatro-infer --features legacy-heuristic -- --export-fixtures tests/fixtures`) and passing `fixtures_parity` (`--features legacy-heuristic`), `test_schema_fixtures.py`, and `test_lua_schema_parity.py`.

All strategies emit decisions through `OperationMode` (`advisor`, `autopilot`, `fsd`) + `UXGuard` and must preserve:
- **Public-State-Only Contract** (no hidden RNG, future draw order, or unrevealed reroll leaks)
- **Safety & SLA Gates**: `softlocks == 0`, `refused_actions == 0`, `max_logit_diff == 0.0`, `latency_p95_ms <= 100.0`.

## 3. Active v4.0 Architecture & Strategy (Single Source of Truth: `MASTER_PLAN.md`)
- **Ultimate Goal**: **15-deck × 8-stake single-checkpoint Gold Stake mastery** (`50%+ → 70-80%+ → 90%+`), plus live Windows Lua bridge integration (default searchless, heuristic-free `~25ms` live Transformer).
- **Pure Physics vs. Neural Strategy**:
  - `jackdaw-balatro` (vendored path snapshot at `vendor/jackdaw-balatro`, pinned commit `8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975`): read-only game engine & scoring calculator (**0 lines modified; upstream bytes immutable**). Any future modification or upgrade of vendored crates requires a separate feature-specific commit with physics/bit-exact validation (`scripts/verify_solver_signoff.py`, `scripts/verify_bit_exact_256x128.py`).
  - Rust solver/RL pure paths (`crates/balatro-solver`, `lookahead.rs`, `live_order.rs`, `hybrid_env/*`, `closed_loop*`): pure physics (218-subset scoring, `optimize_order`, `K=4` deck probe, Combat Phase 0 & 1–2-ply Shop Lookahead, PLR reset queues). **0 strategy heuristics** in this scope (`scripts/verify_solver_signoff.py` `STATIC_GATE=PASS`, expanded to scan `live_order.rs`, `closed_loop*.rs`, and `hybrid_env/*` production files; `bl_flint` state-hash checks allowed in `hybrid_env/single.rs`).
  - Legacy HTTP sidecar/CLI strategy: `crates/balatro-infer/src/heuristic.rs` (`HeuristicStrategy`, shop/joker/voucher heuristics) is isolated behind Cargo feature `legacy-heuristic` (default OFF for `_native`; `fixtures_parity.rs` and legacy sidecar/CLI tests run with `--features legacy-heuristic`). Shared `action_helpers.rs` remains unconditional because pointer_v1 physics observations (`enrich_combat_features` `best_discard_ev`/`discard_upgrade_prob`), discard candidate slot 0, and shop lookahead depend on `smart_discard_indices`/`choose_consumable_targets`/`choose_pack_card_targets` for bit-exact parity; `env_common.rs` pointer resolution invokes `smart_discard_indices` on every pointer_v1 Discard action resolution (fallback candidate; invalid/empty card masks use it directly) and uses `resolve_pointer_action` validated target masks for consumables/packs, not the legacy strategy.
  - Neural model: **`4L d=256 EntityTokenTransformer + pointer_v1 + SubsetScorerHead`** (`state_dict` keys invariant for legacy v31/v32 scalar config: `165` when `play_score_prior_init=0.0`, `166` when `>0.0`; **current production `v11_zero_drop_p2` + V43 contract: `285-key state_dict`**; optional training-only detached auxiliary heads must add `0` inference keys unless explicitly bumped to versioned schema v2 during `6L d=384~512` scale-up; constant buffers `persistent=False`).
- **Current Milestone & Verified Baselines (`origin/main @ d6fa829`, 2027-01-02)**:
  - Current `main` baseline: **`d6fa829`** (`_native.abi3.so` `0.39ms` / `p95 0.40ms`, 120-snapshot parity `0.0`; V43 + S2/S3 standalone Pure Lovely & TCP Action Dispatcher merged; see `MASTER_PLAN.md` §9 and `docs/RL_METHODOLOGY_PLAYBOOK.md`).
  - Verified Releases & Checkpoints:
    - **`model-v43-best-gold`** (Red flagship release, permanently preserved): Red Gold-500 `28.6%`, W100 `91.0%`, `clsE90=18`.
    - **`w5_b_ann_seg4`** (working protected parent): 15-Deck `GOLD_BENCH_` `26.47%`, Red `29.0%`, W100 `91.0%`, `clsE90=24`, `rf=0`.
    - **`model-auto40h-w8-red28p-all15-27p`** (`w8_a_gae_seg3`, first autonomous 15-Deck GitHub Release): 15-Deck `GOLD_BENCH_` `26.67%` (400/1500), unseen `GOLD_HOLDOUT_` `25.47%` (382/1500, Ante `5.52`), Mid-Stake `Stake 6` `56.00%` (168/300), Red `27.6%`, W100 `89.0%`, `clsE90=25`, `rf=0`, Windows 11 live auto-sync verified.
    - **Wave 9 Slot A `seg3`** (current 15-Deck peak): 15-Deck `GOLD_BENCH_` `27.00%` (405/1500), Red `26.4%`, W100 `91.0%`, `clsE90=25`, `rf=0`, `Weak3: b_black 11%, b_plasma 11%, b_green 20%`.
  - **Next-Gen 3-Pillar Direction (`MASTER_PLAN.md` §9.2)**:
    1. **KataGo-style**: Pure win/loss reward (+1/0) + detached training-only multi-horizon Auxiliary Heads (`aux_econ_head` and expansions, 0 inference overhead) + bottleneck A/B resolution before gated `6L d=384~512` scale-up.
    2. **ReBeL / Student of Games-style**: After 15-deck Critic calibration (`val_ece_pwin < 0.03`), build **Belief-Aware Macro Value Search** over 1–3 Ante shop/economy/boss decisions on `0.39ms` Rust simulator (zero hidden-deck peeking / oracle illusion).
    3. **Searchless Chess / MuZero Reanalyze-style**: Use Rust Belief-Aware Macro Search as an offline/background Teacher and **Self-Distill** back into the fast `~25ms` searchless, heuristic-free live Transformer.
  - **Fighting-spirit standard defaults (v38h-promoted)**: after v38h seg7 `PROMOTE` over `v38g_seg11`, `FIGHTING_SPIRIT_DEFAULTS` is now the standard ON mapping: `--loss-terminal-score-coef=0.01`, `--value-v-min=-0.1` (checkpoint support transitions require metadata-checked safe reprojection), `--critic-warmup-updates=2`, `--score-ratio-tie-tau=0.03`. Explicit CLI flags can still override each numeric value (e.g. `--loss-terminal-score-coef 0.0`, `--value-v-min 0.0`, `--critic-warmup-updates 0`, `--score-ratio-tie-tau 0.15`).
- **Self-Improvement Design Principles (Mandatory)**:
  1. **Permanent Pure RL Guardrail (Non-Negotiable)**:
     - **Zero inference-time heuristics or action overrides**: Never hard-code action rules (e.g. "if lethal force PlayHand", hard-coded shop/joker/reroll rules).
     - **Zero human-injected arbitrary reward-shaping penalties**: Never inject manual penalties for `Discard`, `Sell`, or `cSell` (keep `cSell` reward term strictly `0` so legitimate combat sells such as Verdant Leaf, Luchador, Diet Cola, Invisible Joker, or Campfire slot clearing are never suppressed).
     - **Preserve pure learnable neural wiring**: Differentiable architectural skip pathways (`v43_combat_macro_gate`, `physics_skip`, `mean_pool_skip`) are pure representation wiring, not heuristics, and remain allowed.
     - **Lexicographic Optimization**: Primary objective stays pure Ante 8 win (`+1.0`). Any tie-breaker must satisfy: (a) dominance invariance (`ε << 1`), (b) gamma-direction consistency (no incentive for early death), (c) non-hackability (no denominator-shrinking illusion).
  2. **Metric/Reward Red-Team Rule**: before adding any auxiliary metric or reward, check whether the bot can shrink the denominator via the immediately preceding action (e.g. selling a joker) to manufacture a fake `1.0`. Combat-effort diagnostics must never use `effort_current` alone; offline diagnostics must jointly report `final_hand_effort_retained` + `joker_count_drop` + `final_blind_score_ratio` from the blind-entry snapshot. Training rewards may only use a full-round ratio negative penalty: `-coef * (1 - clamp(chips/required, 0, 1))`. Treat `cSell` / `dignity_guard` strictly as a **read-only diagnostic stethoscope** (`--dignity-guard-mode warn` recommended over blanket `block` so legitimate combat sells are never blocked from promotion).
  3. **Theory-First & Safe Migration**: do not compromise theory for legacy code constraints (e.g. HL-Gauss `v_min=0.0`, mixed legacy heuristic) via hacks such as positive loss bonuses or narrowed doc scope. Fix code to match theory, always paired with checkpoint metadata, safe migration (`reproject_hl_gauss_value_head`, Cargo feature isolation), and numerical unit tests.
  4. **Promote Validated Flags to Default**: new experimental flags stay opt-in only until one-generation live validation; once an advantage is proven, immediately promote them to standard defaults (single source of truth: `STANDARD_DEFAULTS`) and aggressively remove retired legacy flags.
- **Observation Versions**:
  - `v7 (186/666)`, `v8_physics (190/825)`, `v9_all_deck (211/825)`, `v10_zero_drop (211/1497)`, `v11_zero_drop_p2 (252/1497)` — all kept 1:1 Rust↔Python bit-exact (`max_abs_diff == 0.0`).
- **Python Module Map (Phase 1–3 decomposition)**:
  - `src/balatro_fsd/training/ppo_trainer.py`: thin orchestration facade (`ppo_update`/`run_ppo`) re-exporting `ppo_ckpt_ops.py`, `ppo_eval_telemetry.py`, `ppo_gae.py`, `ppo_heads.py`, `ppo_optim.py`, and `ppo_pwin.py`; training CLI parser lives in `training/cli_parser.py` (`scripts/train_token_ppo.py` entrypoint).
  - `src/balatro_fsd/training/exit_distill.py`: public facade (`ExitDistillationDataset`, `compute_gise_soft_target`, `compute_exit_ce_loss_and_acc`) re-exporting `exit_distill_guards.py` and `exit_distill_losses.py`.
  - Shared SSOT helpers: `training/schemas.py` (typed update/eval/steering payloads), `eval/deck_spec.py` (15-deck × 8-stake mixture spec), `eval/reporting.py` (JSONL I/O, multi-deck summaries, CPU eval thread pinning).
- **Sealed Holdout Hygiene**:
  - `GOLD_HOLDOUT1_0..999` and `SEALED_HOLDOUT2` are strictly reserved for final Stage D / sealed evaluation only.
  - `SEALED_HOLDOUT*` / `GOLD_HOLDOUT*` seed prefixes are blocked in `postmortem.py` (`build_postmortem_record` / `write_postmortem_record`) and `eval_token_transformer.py --save-postmortem`; `FSD_BENCH_`, `GOLD_BENCH_`, `EXIT_TRAIN_`, `TEST_*` flows remain allowed.
  - Development evaluations use `DIAG_PROBE_W_0..99` (White 100), `STAKE_DIAG_0..99` (Stakes 4–8), `GOLD_BENCH_0..499` (Gold 500), and 15-Deck `GOLD_BENCH_` (1,500 games). Unseen `GOLD_HOLDOUT_` (1,500 games) is reserved strictly for pre-release verification.

## 4. Hardware Budget & Safety Guardrails
- **Device-Neutral Design**: Optimizations must work cleanly across CPU, MPS, and CUDA.
- **Memory Guard**: Keep total RAM within 80% of host memory; stop immediately if RAM usage exceeds 85% or SWAP grows by more than 2GB. This is an operator/host rule (`hardware.py` enforces CUDA 0.85 memory fraction and VRAM 0.80 probe only; no host RAM/SWAP monitor is built in).
- **Panic Isolation**: Root `Cargo.toml` `[profile.release] panic = "unwind"` MUST remain; worker `catch_unwind` panic recovery (`upstream_panic_resets`, `tests/unit/test_panic_hardening.py`) depends on it. Never switch to `panic = "abort"`.
- **Execution Rules**:
  - Use long-running background processes with completion wakeups instead of `tmux`.
  - Avoid shell `sleep` polling or periodic crons; rely on completion/notification wakeups.
  - **Never rebuild or overwrite `src/balatro_fsd/_native.abi3.so` while training or evaluation is running.**
  - **Pre-Run Readiness Gate**: Before launching any long training run, verify hardware utilization saturation, clean up orphaned idle `multiprocessing` workers, and run telemetry integrity checks (no NaN/Inf, split fresh vs replay counts, finite KL/ECE).
  - macOS PyO3 release build flags (required for clean dynamic loading):
    ```bash
    RUSTFLAGS="-C link-arg=-undefined -C link-arg=dynamic_lookup" cargo build --release -p balatro-py --features pyo3/extension-module
    ```
    Always verify `otool -L src/balatro_fsd/_native.abi3.so` contains no dynamic `libpython3.*` / `Python.framework` links.

## 5. Standard v4.0 Training & Evaluation Workflow
- **Online Async PPO**: `scripts/train_token_ppo.py` (`--async-ring-buffer --auto-hw --policy-head-mode pointer_v1 --enable-subset-scorer`).
- **Convergence Drivers**:
  - Active segment/experiment drivers: `scripts/run_v32a_converge.py` built on `src/balatro_fsd/training/segment_runner.py` (LR ladder, White-100 guard, crash-safe partial resume stripping one-shot startup flags, explicit CLI override on `progress.json` resume, steering reports), plus orchestrators `scripts/run_v41.py` and `scripts/run_v42.py` (`--compare-only` for report-only mode). Use `--preset v43-{auto,mps,cuda,cpu}` (`src/balatro_fsd/cli_presets.py`) as the Pure-RL v43 standard preset instead of repeating `--extra-train-flag` bundles.
  - End-to-end v38 pipeline: `scripts/run_v38_pipeline.py` (GRVC -> `review_lost_games.py` -> `train_token_ppo.py`). Supports `--seeds-start`, `--num-seeds`, `--exit-seed-max-index` with dynamic GRVC/review artifact names (default 0..1999 compatible), resolves interpreter via `TORCH_PY`/`sys.executable`, propagates `--preset` consistently to all stages, and enforces `audit_exit_dataset` `must_pass: true` as a `status == "PASS"` gate (`--fail-on-warn`).
  - Training-only auxiliary foresight head: `src/balatro_fsd/training/run_foresight.py` (`RunForesightHead`, `compute_run_foresight_targets`, `--run-foresight-coef`; `--katago-aux-*` kept temporarily as deprecated aliases for running 24h Phase B compatibility).
  - Checkpoint Schema v2 (`6L d=384~512`): `CHECKPOINT_SCHEMA_VERSION_V1/V2` in `checkpoint.py`, dynamic `N-2` tap in `token_model.py`, dynamic S&P layer tiers in `ppo_trainer.py`, and `v44-6l-d384` preset in `cli_presets.py`.
- **GRVC / Exit Review**: `scripts/calibrate_pwin_grvc.py collect|train` (EXIT_TRAIN seed validation), `scripts/review_lost_games.py`, `scripts/audit_exit_dataset.py`.
- **Evaluation & 14-Worker Flat CPU Standard**:
  - `scripts/eval_token_transformer.py` (native batched `NativeEvalArena`, `--obs-version {v7,v8_physics,v9_all_deck,v10_zero_drop,v11_zero_drop_p2}`; pointer_v1 can opt into `--save-postmortem` diagnostic sidecar).
  - For 15-Deck multi-checkpoint and `GOLD_HOLDOUT_` CPU evaluations on M5 Ultra (30 cores), use the **14-worker flat `(checkpoint, deck)` pool** with `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `VECLIB_MAXIMUM_THREADS=2`, `NUMEXPR_NUM_THREADS=2`, `RAYON_NUM_THREADS=2`, `--n-threads 2 --torch-threads 2` (slashes 15-deck eval ~2× and Holdout ~7× vs 6-worker checkpoint pool).
- **Postmortem Diagnostics (offline, diagnostic-only)**: `scripts/eval_token_transformer.py --policy-head-mode pointer_v1 --save-postmortem <path>.jsonl.gz`, then `scripts/inspect_postmortem.py` (`--verify-replay`, `--diff`) or `scripts/probe_postmortem_solvability.py`. Sidecar is never read by model/search/training; sealed holdout seed prefixes are rejected.
- **Configs**: Preserve `configs/reward_default.json` and all milestone checkpoints (`artifacts/entity_token_v*.pt`). Legacy `v15~v18` unused reward configs and `scripts/run_v31c_converge.py` were removed in the v4.0 cleanup.
- **Privacy Rule**: Zero personal absolute paths, usernames, hostnames, or IPs in code, docs, or reports.

## 6. Standard Verification Commands
```bash
# Rust checks & tests (run only when no training process holds _native.abi3.so)
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
# Legacy heuristic feature ON (fixtures_parity, legacy sidecar/CLI tests)
cargo clippy --workspace --all-targets --features legacy-heuristic -- -D warnings
cargo test --workspace --features legacy-heuristic

# Full Python + PyTorch + Native unit tests (TORCH_PY env var; CPU-only validation)
PYTHONPATH=src "$TORCH_PY" -m unittest discover -s tests/unit -p "test_*.py" -v

# Physics, parity, and solver sign-off audits (expanded STATIC_GATE)
PYTHONPATH=src "$TORCH_PY" scripts/verify_r1_r2_audit.py
PYTHONPATH=src "$TORCH_PY" scripts/verify_solver_signoff.py
PYTHONPATH=src "$TORCH_PY" scripts/verify_luajit_oracles.py --mode fast
PYTHONPATH=src "$TORCH_PY" scripts/verify_sim2sim_diff.py

# Rust bit-exact 20-buffer SHA-256 gate (256 envs x 128 steps)
PYTHONPATH=src "$TORCH_PY" scripts/verify_bit_exact_256x128.py --so src/balatro_fsd/_native.abi3.so --out artifacts/bitexact.json
```
Use the lightweight Python interpreter only for explicitly selected non-Torch test modules; the full `tests/unit` discovery requires `torch`/`numpy` and therefore `TORCH_PY`.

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
5. **Latest Official Docs & Benchmark Verification**: Cross-check every proposed optimization against current Apple Silicon / PyTorch MPS / CUDA / Rust official docs, issues, and benchmarks. Pre-block hardware traps: MPSGraph shape leaks, bf16 softmax NaN, 128B cache lines, Speed Bias, non-device-neutral paths, fp32 violations (`softmax`/KL/HL-Gauss/GAE MUST stay fp32; `policy_math.masked_distribution`/`masked_teacher_kl`/`masked_entropy` force `.float()` internally and are covered by `tests/unit/test_policy_math_fp32.py`).
6. **Pre/Post Bitwise (0-ULP) Verification Gate**:
   - **Rust changes**: 256 envs × 128 steps, 20 output buffers SHA-256 exact match (`hash_mismatches=[]`, `steering_exact=True`) + `verify_solver_signoff.py` (`STATIC_GATE=PASS`, `max_abs_diff=0.0`) + `cargo test --workspace` (default OFF) and `cargo test --workspace --features legacy-heuristic` + `otool -L` clean (no dynamic `libpython3.*`/`Python.framework`) + clippy `-D warnings` (both feature sets).
   - **Python/model changes**: pre/post path-equivalence unit tests (exact transforms 0-ULP; algebraic fusion `allclose <= 1e-6`; non-equivalent, bf16, or RL-math changes require separate quality A/B) + 5-cycle MPS/CUDA A/B (`NaN/Inf/Error = 0`, flat RSS, normal `pre_ev`/`staleness_kl`/`sub_ent`).
7. **Live Training Non-Interference**: While any training process is alive, ONLY a separate git worktree + `CARGO_BUILD_JOBS=8` + CPU-only validation is allowed. Main merge, `_native.abi3.so` replacement, and GPU/MPS benchmarks MUST wait until the training segment ends. Never `git push`.

### 7.1 Rejected Optimizations & Closed Dead Ends (Do Not Re-Propose Unless HW or Major PyTorch/Rust Version Changes)
1. --producer-pingpong (128+128): Measured slower on M5 Ultra PyTorch 2.16 MPS (9.06s -> 11.66s/cyc). Removed from `train_token_ppo.py` (do not re-introduce).
2. --producer-compile (torch.compile on MPS): Measured slower than eager on M5 Ultra PyTorch 2.16 MPS. Removed from `train_token_ppo.py` (do not re-introduce).
3. mimalloc 3.7.3 (libmimalloc-sys 3.7.3): Measured +2.38% slower on 256x128 24T CPU bench (2069.70ms -> 2118.89ms vs 0.1.52/v3.3.2). Keep 0.1.52.
4. Python PLRBatchManager (plr.py): Forces async ring OFF (+1.5~3.0s/cyc regression). Replaced by Rust-native async-compatible FDR (fdr.rs, +0.003s/cyc).
5. FIXED_BUCKETS intermediate buckets: Rejected due to MPSGraph shape-cache leak risk.
6. Producer bf16 expansion: Rejected due to parity/numerical risk (keep softmax/KL/HL-Gauss/GAE fp32).
7. minibatch_size=8192: Rejected (alters RL optimization math).
8. Continuous Batching: Rejected (introduces Ante 1-2 PPO Speed Bias).
9. &Game direct token encoder rewrite: Rejected (<0.01s/cyc gain vs large maintenance surface).
10. Blind d_model scaling (d=256 -> 384+) while readout collapse or credit-assignment bottlenecks are unresolved and dorm% < 5%: Rejected; fix readout/credit assignment/search first (cf. SpireNet 4L d=224 79.7% vs 8L d=384 81.6%).
11. 1~2-ply Shop Lookahead default ON while valECE > 0.12: Tested on v32b_seg16 (24.6% -> 23.0~24.2%) and v33b_seg6 (28.0% -> 27.4~27.8%); keep OFF by default until valECE < 0.08 or multi-turn Closed-loop Rollout is built.
12. v35b 1-round shop_combat closed-loop rollout (v34_seg6 GOLD_BENCH_0..499: 28.80% -> 23.20%, -5.60%p): 미교정 Value Head(valECE 0.14~0.18) + 1라운드 근시안 편향으로 장기 스케일링·이자 과소평가.
   - combat_hl1_only 핀포인트 롤아웃 추가 검증 (v35a_ext_seg6 GOLD_BENCH_0..499: 29.60% -> 29.20%, -0.40%p, hl1F 235 -> 220, Arena p95 9.85ms -> 215.96ms): 미교정 valECE 0.1638 하에서는 핀포인트 롤아웃도 기본 OFF 유지.
13. Single-deck `b_red` Shrink & Perturb (`cd=1`) and single-deck `b_red` moving-anchor L2-Init (Waves 0–3): Confirmed dead end for 15-deck Gold generalization.
14. `VICReg 0.005 + SP cd=2` (Wave 4): Statistically worse (`p=0.0135`); do not combine S&P perturbation with VICReg readout regularization.
15. Weak-deck over-weighting (`RedWeakCurric`): Collapsed `b_black` to `6%`; keep balanced 15-deck sampling unless paired with structural credit-assignment fixes.
16. Steady `LR 3e-6` on converged `W4 seg3` parent (Wave 5 Slot A: `24.13%`), `Parent-KL 0.01` (Wave 6 Slot A: `25.47%`), and `DetachValTrunk` (Wave 6 Slot B: `24.47%`): All regressed below `w5_b_ann_seg4` (`26.47%`); do not retry.
17. Combat-only short-horizon PIMC with noisy Critic (`--live-overlap-pimc` default OFF): Suffers from oracle illusion (strategy fusion) and uncalibrated Critic noise; replace with Belief-Aware Macro Value Search only after `val_ece_pwin < 0.03`.

## 8. RL Training Diagnostics, Telemetry & Report Standard (Mandatory)
1. **Mandatory Per-Segment & Eval Telemetry**:
   - **Win/Survival**: White%, Gold%, 15-Deck `Weak3/Top3/min-median-max`, Avg Ante, Death Buckets (`D1-3`, `D4-5`, `D6-7`, `A7->W`)
   - **Combat Decision Audit**: `missed_oneshot_total` decomposed into Macro (`Discard` / `SellJoker` / `Other`) vs `Subset`, plus `hands_left==1` fatal count (`hl1_fatal`)
   - **Representation, Information-Pathway & Plasticity Health**: `final_cls` vs `mean_pool` Activation Effective Rank (centered/uncentered), `E90` dimension (`clsE90` healthy range `19~35`, no forced inflation), `cls_to_pool_ratio`, `cos(Blind, Shop)`, per-layer `layer_eff_ranks` / `layer_e90`, **`query_readout_e90`**, **`pol_combat`/`val_combat` `skip_l2_ratio`**, **`counterfactual_tv`**, FFN `dormant_pct_per_layer` / `dormant_pct_mean`, and 5-group `module_grad_norms` / `module_update_ratios` (`encoder`, `readout`, `macro_head`, `subset_head`, `value_head`)
   - **Policy & Critic Health**: `macro_ent`, `sub_ent`, `shop_ent`, `pack_ent`, `pre_ev`, `pre_ev_blind`, `pre_ev_shop`, `val_ece` (10-bin HL-Gauss ECE), `val_ece_pwin`, `trainer_lr`, `staleness_kl`
   - **Strategic Play Diversity**: `strategic_diversity` (joker/hand/consumable/deck usage diversity alongside entropy health) — evaluated jointly with Pure Win% as a primary quality signal so single-meta collapse is detected early.
   - **Postmortem Physical Effort Metrics (opt-in diagnostic sidecar)**: `final_blind_score_ratio`, `final_hand_effort_current`, `final_hand_effort_retained`, `joker_count_drop`, plus `effort_gap_summary`/distributions via `inspect_postmortem.py`; diagnostic-only, never model/search input or hard promotion blocker.
2. **Mandatory Red-Flag & Escalation Rules**:
   - **`CLS_COLLAPSE`** (`final_cls_e90 <= 16` or `cls_to_pool_ratio < 0.60`): Do NOT blindly scale `d_model`; inspect/fix readout pooling or head separation first.
   - **`MACRO_MISS`** (`missed_oneshot_total >= 20` and `macro_miss_share >= 0.70`) or **`HL1_FATAL`**: Diagnose macro head / information pathways (`pol_combat skip_l2`, `layer_e90[3]`, `query_readout_e90`) and credit assignment before blaming subset scorer.
   - **`SUB_ENT_LOW`** (`sub_ent < 0.80`) or **`SHOP_ENT_NULL`**: Flag exploration collapse or logging regression immediately; never ignore null entropy fields.
   - **`DORMANT_HIGH`** (`dormant_pct_mean >= 0.20`): Plasticity loss / dead FFN neurons — investigate LR/reset/ReDo before scaling width.
   - **`FREEZE_WARN`** (`readout` or `macro_head` `update_ratio < 1e-5`): Stalled parameter group — diagnose gradient starvation or LR decay before declaring convergence.
3. **Capacity Saturation vs Fake Convergence Verdict Rule**:
   - **Scaling Eligibility (`6L × d=256~512` scaling — next step, not final ceiling)**: `cls_to_pool_ratio >= 0.70` AND `policy_head_in_e90 >= 30` AND `val_ece_pwin_g < 0.08` (target `< 0.03` before Belief-Aware Macro Search; discounted `val_ece` retains a structural ~0.12–0.16 floor) AND `dormant_pct_mean < 5%` AND `update_ratio >= 1e-5`. Once these representation/calibration gates are cleared alongside a Win% plateau, `6L × d=256~512` scaling (with versioned checkpoint schema v2) is permitted. Extra diagnostic metrics (`bsCos`, `MACRO_MISS`, `cSell`) do not act as hard scaling blockers (note: the earlier `L0..L3 & mean_pool E90 > 160` requirement is retired as unrealistic for well-formed low-rank Transformers).
   - **Fake Convergence**: `dormant_pct_mean >= 20%` OR `final_cls_e90 <= 16` OR `update_ratio < 1e-5` (`readout`/`macro_head`). Do NOT scale model size; fix readout, plasticity, or credit assignment first.
4. **Mandatory Report Format for All Training, Eval, and Architecture Audits**:
   - Every training milestone, eval summary, or architecture recommendation report MUST include: (a) Win & Death-Bucket table (including 15-Deck `Weak3/Top3/min-median-max`), (b) Strategic Play Diversity summary (joker/hand/consumable/deck diversity + entropy health), (c) Macro vs Subset `missed_oneshot` + `hl1_fatal` breakdown (diagnostic), (d) Representation/Information-Pathway/Plasticity Health metrics (`final_cls` `E90`, `cls/pool` ratio, Blind-Shop cosine, `L0..L3 E90`, `query_readout_e90`, `pol_combat/val_combat skip_l2`, `counterfactual_tv`, `dorm%`, `evB/evS`, `valECE`, `valECEp`), (e) Active Flags and root-cause verdict.
   - Never conclude "model capacity ceiling" from Win% plateau alone without citing Weight Rank, Activation Effective Rank / `E90`, and `dormant_pct`.
5. **Discounted `V(s)` vs. Undiscounted `val_ece` Structural Gap (Critical Interpretation Rule)**:
   - `ValueCalibrationTracker` compares `gamma=0.996` discounted HL-Gauss `V(s)` (`E[gamma^(T-t) * win]`, typically `0.25–0.35` on mid-run winning trajectories) against **undiscounted** binary `{0, 1}` episode win outcomes.
   - This creates an irreducible **`~0.12–0.16` `val_ece` floor** even when `pre_ev >= 0.93`. Do **not** keep inflating `val_calib_coef` blindly on the discounted critic to chase `val_ece < 0.08`.
   - **Textbook Resolution (`v37a`)**: Keep `gamma=0.996` HL-Gauss `value_head` strictly for PPO GAE, and train **`p_win_calib_head`** (`--use-p-win-head`, emits calibrated `p_win_prob` / `p_win_calib_logit`) as the undiscounted (`gamma=1.0`) calibrated win-probability predictor (masked binary MC win BCE, Public-State-Only) for true `val_ece < 0.08` (and `< 0.03` for Macro Search) evaluation. Do not confuse it with the separate auxiliary `p_win_head` (`p_win_logit`).

## 9. Checkpoint Distribution Policy (GitHub Releases)
- **No Checkpoints in Git History**: Large `.pt` checkpoints and `artifacts/` MUST NEVER be committed to Git history; keep them untracked via `.gitignore`.
- **Pre-Release Verification Gate (Mandatory for 15-Deck Releases)**:
  1. 15-Deck `GOLD_BENCH_` (1,500 games) + unseen **`GOLD_HOLDOUT_`** (1,500 games) + Mid-Stake **`Stake 6`** smoke (300 games).
  2. CPU strict EMA load check (`285-key` or active schema, `determinism diff == 0.0`, `rf == 0`, `nan/inf == 0`).
  3. Zero personal paths/usernames/hostnames/IPs grep check across release notes and assets.
  4. Never overwrite or delete `model-v43-best-gold` (permanently preserved Red flagship).
- **Release Asset Distribution**: Milestone checkpoints (for Windows 11 live inference, backup, or sharing) are distributed as GitHub Releases assets via:
  ```bash
  gh release create <tag> <checkpoint.pt>
  ```
- **Required Release Note Fields**: Every checkpoint release note MUST record:
  1. `main` commit hash
  2. File SHA-256 and size (MB)
  3. 15-Deck `GOLD_BENCH_`, unseen `GOLD_HOLDOUT_`, Mid-Stake `Stake 6`, `GOLD_BENCH_0..499` (Red), and `WHITE_100` win rates, mean Ante, `Weak3/Top3`, Strategic Play Diversity summary, and key flags
  4. Public-State-Only / EMA inference compatibility (`privileged=None` at inference)

## 10. Backlog Tracker & Parallel Worktree Operations
- **Backlog Tracking**: 차기/장기 과제 및 발견된 백로그는 `MASTER_PLAN.md`를 비대화하지 말고 `docs/BACKLOG.md`에 상태, 빌드 유형, 파일 영역, 선행 조건과 함께 기록하며, main 머지 완료 시 `[x]`와 커밋 해시로 갱신한다.
- **Parallel Worktrees**: 병렬 서브에이전트+워크트리 실행 시 파일 영역이 겹치는 항목은 순차(또는 동일 워크트리 체이닝)로, 서로 다른 영역만 병렬로 실행한다. `Rust-rebuild` 항목은 단일 빌드, PGO, bit-exact 검증 사이클로 묶는다.

## 11. Main Agent Orchestration & Subagent Delegation (Context Preservation)
- **역할 분리 (Main Agent = Orchestrator / Subagent = Executor)**:
  - **Main Agent**: 목표와 설계 결정, 작업 분해 및 브리프 작성, Subagent 결과 검증(게이트, 교차 충돌, 리스크 판정), 추가 위임/재작업 지시, 최종 통합 및 사용자 보고에 집중한다.
  - **Subagent**: 광범위한 코드 탐색, 세세한 구현/리팩터링, 단위 테스트 작성/수정, 반복 디버깅/로그 분석, 독립 Read-Only QA를 전담한다.
- **Main Context 보존 원칙**:
  - Main Agent는 다수 파일의 세부 편집, 대용량 파일 전문 열람, 장황한 빌드/테스트 원문 로그 적재로 컨텍스트를 소모하지 않는다(자명한 1~2줄 수정이나 핵심 상태 확인 같은 소작업만 직접 처리).
  - Subagent 브리프에는 완료 시 **변경 요약, 브랜치/커밋 해시, 수정 파일 목록, 검증 명령 및 PASS/FAIL 결과, 잔여 리스크/차단 이슈**만 압축 반환하도록 명시한다.
- **결과 검증 및 후속 위임 루프**:
  - Subagent 완료 보고를 받으면 Main Agent는 핵심 게이트와 트랙 간 파일 겹침/충돌 여부를 검증한 뒤, (a) 수용 및 다음 단계 진행, (b) 기존 Subagent에게 후속 수정 재위임, (c) 독립 Read-Only QA Subagent 투입 중 하나를 결정한다.
