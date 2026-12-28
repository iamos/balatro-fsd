# Balatro FSD Architecture

## 1. Overview
- **Goal**: Build an autonomous Full Self-Driving (FSD) AI system for *Balatro* capable of clearing Ante 8 Boss Blinds across all Stakes (White → Gold).
- **Execution Environments**:
  - **Workstation (Headless, macOS/Linux)**: Rust simulation (`vendor/jackdaw-balatro` pinned path snapshot of `jackdaw-balatro`), canonical schema & golden parity tests, solver/heuristic baseline, and PyTorch MPS / CUDA training.
  - **Windows 11 PC**: Steam Balatro (`1.0.1o`), Steamodded thin Lua bridge (`mods/balatro_fsd_bridge/`), connected to the local `balatro-infer` HTTP sidecar.

## 2. Unified Core + 3 Operation Modes (`OperationMode`)
All decisions flow through a single FSD core (`DecisionEngine` + `UXGuard`), while the mode gate controls execution authority:

| Mode | Combat (Hand Play / Discard / Joker Order) | Shop / Blind / Consumables | Purpose |
|---|---|---|---|
| `advisor` | Recommend only (`should_execute = false`) | Recommend only | Top-K HUD + expected score + $P(\text{Win})$ |
| `autopilot` | **Auto-execute** (`should_execute = true`) | User decides manually | Hand/joker execution autopilot |
| `fsd` | **Auto-execute** (`should_execute = true`) | **Auto-execute** (`should_execute = true`) | Full autonomous play |

## 3. Two-Layer Hybrid Decision Engine + UXGuard
1. **Layer 1 — Deterministic Combat & Ordering Solver (`crates/balatro-solver`)**
   - Uses vendored `jackdaw-core`'s (`vendor/jackdaw-balatro/crates/jackdaw-core`) bit-exact scoring engine (`Game::clone_from` + `step_in_place`) to evaluate 1..5 card play subsets (respecting `forced_selection` / Cerulean Bell) and optimize Joker ordering (`+Mult` before `×Mult`, `Blueprint`/`Brainstorm`).
   - Also provides a snapshot-only fallback (`solve_from_snapshot`) for stateless HTTP clients.
2. **Layer 2 — Pluggable Strategy Policy (`StrategyPolicy`)**
   - Decides Blind Skip, Discard vs Play, Shop purchases/upgrade-sells/rerolls, Economy (`$25` interest floor), Vouchers, Consumables, and Booster Pack picks.
   - Implemented in Rust by `HeuristicStrategy` (`crates/balatro-infer`) and in Python by `EntityTransformerPolicy` (`src/balatro_fsd/strategy/rl_policy.py`, SpireNet-style Entity Transformer with Policy, Value, $P(\text{Win})$, and Ante heads).
3. **Safety Guardrails (`UXGuard`)**
   - Prevents infinite joker-swap, shop-sell, or shop-reroll loops, enforces Cerulean Bell `forced_selection` on both `PlayHand` and `Discard`, validates against `ActionMask`, and enforces `OperationMode` authority.

## 4. Windows Steamodded Bridge (`mods/balatro_fsd_bridge/`)
- `BalatroFSD.json` + `BalatroFSD.lua`: thin Lua bridge matching `SCHEMA_VERSION = "1.0.0"` (`REQUIRED_SNAPSHOT_KEYS` & `REQUIRED_MASK_KEYS` parity-tested in CI).
- **Quiescence Guard (`is_quiescent()`)**: waits for `G.STATE_COMPLETE`, `!G.CONTROLLER.locked`, empty `G.E_MANAGER.queues.base`, and `0.25s` cooldown before reading/acting.
- Hotkeys: `F8` cycle mode (`advisor`/`autopilot`/`fsd`), `F9` single-step, `F10` toggle auto, `F7` live snapshot JSON dump (`balatro_fsd_dump.json`).

## 5. Rust vs Python Boundary (Performance & Ownership)

**Rust (hot path / deterministic / thread-parallel):**
- `jackdaw-core` game stepping and `balatro-solver` exact hand/joker-order search.
- Observation encoding (`obs_v4`), action masking (`macro_v3`), reward computation (`reward_v3.1`, `RewardConfig`), and `NativeHybridVecEnv` stepping across Rust threads with zero IPC/JSON.
- Batched `NativeEvalArena` (Fixed/Blind 500 game evaluation) including failure telemetry and **per-seed `outcomes`** (`seed`, `won`, `ante`). Telemetry extracts real Blind lost seeds directly from this output for hard-seed replay.
- Canonical schema extraction and `balatro-infer` HTTP sidecar / benchmark binary.

**Python (PyTorch / orchestration / reporting):**
- Policy networks and PPO update (`AnchorKlMaskablePPO`, `learn_async` double-buffer, MPS training) — requires PyTorch/MPS.
- Training orchestration, telemetry-driven auto-tuning, PBT (`scripts/pbt_auto_loop.py`), rollout/exploit/explore and checkpoint snapshots.
- Evaluation arena driver (batched policy inference over `NativeEvalArena`), handoff report generation, SQLite experiment DB (`reports/experiments.db`) and `docs/EXPERIMENT_LOG.md`.

**Optimization rules applied:**
- Keep game simulation/reward/eval aggregation in Rust; only send policy observations/actions across the PyO3 boundary in bulk (`write_batch_into` / `step_batch_i64` / `step_batch_zero_copy`).
- Avoid per-seed Python reruns for hard-seed mining: Rust emits outcomes in one arena pass.
- Keep reward defaults 1:1 between Rust `RewardConfig` and Python `DEFAULT_REWARD_CONFIG` (`win_bonus=100.0`, `zero_discard_penalty=0.0`).
- **Native extension build (macOS, abi3, no Python framework link)**:
  ```bash
  PYO3_BUILD_EXTENSION_MODULE=1 RUSTFLAGS="-C link-arg=-undefined -C link-arg=dynamic_lookup" \
    cargo build --release -p balatro-infer -p balatro-py
  cp target/release/lib_native.dylib src/balatro_fsd/_native.abi3.so
  ```
  Do not rebuild without `PYO3_BUILD_EXTENSION_MODULE=1`; otherwise the `.so` links the wrong Python runtime and can segfault when loaded.

## 6. Entity-Token 2L Transformer Pipeline (Phase 3D)

**Token schema (`obs_v5` / entity-token v2, 47 tokens = legacy v1 44 + 3 context tokens):**
- Sequence layout: index `0` = GLOBAL token (`obs_v4[:177]` + 4 solver hints = 181 dims), followed by 46 entity/context tokens in group order `hand(16) -> jokers(10) -> consumables(4) -> shop(8) -> pack(5) -> boss(1) -> hand_levels(1) -> deck_summary(1)` (`ENTITY_SLOTS=46`, `TOKEN_SEQ_LEN=47`, `GROUP_FLAT_DIM=503`).
- Legacy 5 entity groups are unchanged (`hand:8, jokers:10, consumables:1, shop:8, pack:7` continuous dims; 7 catalog IDs). The 3 appended singleton context groups keep append-only offsets so 44-token checkpoints remain a prefix (`ENTITY_SLOTS_V1=43`):
  - `boss` (dim 64, `cat_ids=0`): active boss one-hot 28 (`idx 0..27`) + upcoming boss one-hot 28 (`idx 28..55`) + flags (`is_boss`/`disabled`/`blind_present` idx 56/57/58, blind on deck Small/Big/Boss idx 59/60/61, `upcoming_present` idx 62).
  - `hand_levels` (dim 60, `cat_ids=0`): 12 poker hands in canonical order (`Flush Five`..`High Card`) × 4 = level `/8` (cap 2), `log1p(chips*mult)/12` (cap 3), `played/20` (cap 1.5), round-played flag; `most_played_hand` one-hot at idx 48..59.
  - `deck_summary` (dim 48, `cat_ids=0`): suit counts 4 / deck_total, 8 deck stats, full rank counts 13 / deck_total, remaining suit counts 4 / max(1, deck_remaining), remaining rank counts 13 / max(1, deck_remaining), `deck_remaining/deck_total` at idx 42, `hand_size/12` at idx 43.
- Each entity/context token carries per-group continuous features, a learned type + per-group slot/position embedding, and 7 catalog IDs (`item_id, subtype, rank, suit, edition, enhancement, seal`).
- Padding uses `pad_mask` (`True` = empty/padded slot; GLOBAL and the 3 context tokens are never masked) fed to `src_key_padding_mask`. Slots beyond group caps are counted as truncation per 8 groups (`token_truncation_counts` keys `hand/jokers/consumables/shop/pack/boss/hand_levels/deck_summary`); context groups never truncate.
- `obs_v4` (769 dims) and the action mask remain the canonical contract for UXGuard/macro action semantics; token training/online PPO use the same 36 macro-action indices.
- **Context gate design (function-preserving expansion 44→47)**: three context tokens are appended as readout queries whose key columns are blocked in both self-attention and cross-row attention (`_context_key_mask`, additive `-1e4`), so the trunk output for all old tokens is identical to the 44-token source. Their trunk outputs are fused into the CLS readout through `context_fuse: Linear(3*d, d)` zero-initialized, giving non-zero fusion gradients from the first update. `scripts/expand_token_context_tokens.py` copies all shared/legacy weights and verifies `max_abs_diff < 1e-4` on synthetic and fixture snapshots. `model_kwargs_from_config` detects legacy 44-token checkpoints (`obs_version=entity_token_v1`) and `fill_anchor_logits` slices 47-token rollout buffers for a legacy 44-token frozen KL anchor.

**Model & training boundary:**
- `BalatroEntityTokenTransformer` (`L=2, d_model=256, nhead=4, head_dim=64, FFN=1024`, `phase_multi` heads matching the MLP teacher: `blind/combat/shop/pack/action_net`).
- Offline teacher BC/distillation (`scripts/distill_token_transformer.py`) builds a cache of `global`, `group_*`, `cat_ids`, `pad_mask`, `action_mask`, teacher logits/values from canonical snapshot/mask/combat rows.
- Step 1 moves token encoding and rollout/eval batching into Rust: `balatro-core` encodes the same token arrays bit-exactly, `NativeHybridVecEnv`/`RustHybridVecEnv` expose zero-copy ping-pong token buffers alongside `obs_v4` (`write_token_batch_into(...)`), and `NativeEvalArena` evaluates token policies without Python per-step encoding/IPC.

**Determinism / SLA gates:**
- Evaluation uses canonical `FSD_BENCH_0..499` + `BLIND_GEN{N}_0..499` (500+500 screening, 1000+1000 paired confirmation, separate sealed holdout for promotion) with `softlocks == 0`, `refused_actions == 0`, `max_logit_diff == 0.0`, `latency_p95_ms <= 100.0`.

## 7. Monorepo Layout
```text
balatro-fsd/
├── Cargo.toml                           # Rust workspace (balatro-core, balatro-solver, balatro-infer)
├── pyproject.toml                       # Python 3.14 project (uv, ruff)
├── crates/
│   ├── balatro-core/                    # Canonical StateSnapshot, ActionMask, ActionDecision + jackdaw extractor
│   ├── balatro-solver/                  # Bit-exact hand & joker-order solver
│   └── balatro-infer/                   # StrategyPolicy, HeuristicStrategy, UXGuard, HTTP/1.1 sidecar, --bench, --export-trajectories
├── vendor/jackdaw-balatro/              # Pinned read-only upstream snapshot (jackdaw-core, jackdaw-data; see UPSTREAM.md)
├── mods/balatro_fsd_bridge/             # Steamodded thin Lua bridge + Quiescence guard
├── src/balatro_fsd/
│   ├── schema.py                        # 1:1 Python mirror of balatro-core JSON schema
│   ├── strategy/                        # StrategyPolicy Protocol, UXGuard, SidecarClient, EntityTransformerPolicy
│   └── training/                        # Entity encoder, BalatroEntityTransformer, MPS BC trainer
└── tests/
    ├── fixtures/                        # Golden JSON fixtures across 5 active Balatro phases
    ├── unit/                            # Schema, Lua parity, and Entity encoder unit tests
    └── integration/                     # Live HTTP sidecar E2E tests across all 3 modes
```
