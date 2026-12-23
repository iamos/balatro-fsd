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
  - Neural model: **`4L d=256 EntityTokenTransformer + pointer_v1 + SubsetScorerHead`** (`state_dict` keys invariant: `165` when `play_score_prior_init=0.0`, `166` when `>0.0`; constant buffers `persistent=False`).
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
