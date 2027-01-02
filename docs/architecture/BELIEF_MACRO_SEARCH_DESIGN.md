# Belief-Aware Macro Value Search & Searchless Self-Distillation Design (Phase D)

> **Status**: Architecture Specification & Python Contract Scaffold (`feat/belief-macro-search-spec`)
> **Single Source of Truth**: Aligned with `MASTER_PLAN.md` §9.2 (Pillars 2 & 3) and `AGENTS.md` §3
> **Scope**: Offline Teacher Search & Async Reanalyze Self-Distillation (no runtime search or heuristics in live play)

---

## 1. Motivation & Failure Mode of Naive Combat PIMC

Prior short-horizon combat PIMC (`--live-overlap-pimc`, disabled by default) suffered from two structural flaws:

1. **Oracle Illusion (Strategy Fusion)**: Fixing a single hidden draw order (`Game::clone()` of the live engine state) lets the search evaluate actions as if the future deck sequence, face-down card identities, and upcoming shop/voucher rolls were known. In imperfect-information Balatro, a single deterministic future induces *strategy fusion* — the search over-values brittle lines that exploit hidden information unavailable at decision time.
2. **Uncalibrated Critic Noise**: Evaluating 1-round rollouts with a noisy or biased value head (`val_ece_pwin > 0.12`, notably pessimistic bias on `b_plasma`) amplifies variance and misranks economy/scaling investments against immediate chip survival.

### Public-State Belief Resampling (`public_reseed.rs`)

To eliminate hidden-deck peeking completely, every teacher rollout world MUST be reconstructed exclusively through `crates/balatro-core/src/public_reseed.rs`:

- **Projection**: `public_player_view(game, key)` projects the run into the public `jackdaw.player_view/1` document (`PublicSnapshot::capture` / `PublicSnapshot::capture_default`). Face-down cards, Stone hidden properties, RNG streams, unrevealed draw order, and future shop/voucher rolls are stripped.
- **Independent Reseeding (`K >= 16`)**: For each candidate macro branch, the teacher spawns **`K >= 16` independent determinized rollout worlds** using fresh, uncorrelated episode seeds (never reusing the original run seed):
  - `restore_game_from_public_view(view, new_seed)` rebuilds a determinized `Game` from the public view and `new_seed`.
  - `restore_rollout_game_from_public_view(view, new_seed)` additionally resets `game.gs.rng = Rng::new(new_seed)` and reshuffles only the hidden remaining draw pile (`AreaId::Deck`) while keeping every public field exact.
  - `reseed_game_from_public_view(game, new_seed)` performs safe in-place replacement while advancing `next_sort_id` above the prior maximum so sort ids cannot leak hidden state.
- **Multi-Ante Rewind Buffer**: `PublicSnapshotRing<const N: usize>` (with `RecentAnteRing = PublicSnapshotRing<DEFAULT_RECENT_ANTE_CAPACITY>`, `N = 3`) stores only `PublicSnapshot` entries. `record_ante_if_changed(game, key)` retains distinct Ante checkpoints without letting intra-Ante branch pushes evict older Ante context, and `clear()` resets between episodes.

This guarantees **0% hidden-state leakage**: every belief world agrees with the observable `PlayerView` (`PublicSnapshot::matches_game`) while independently sampling hidden draws, face-down identities, and future shop rolls.

---

## 2. High-Leverage Macro Branches vs. Unsearched Tactical Execution

Wave 8–9 15-deck forensic audits (`MASTER_PLAN.md` §9.1) established that low-level tactical card subset selection (`SubsetScorer`) is already near-complete (`blind_clear_miss_rate 1.63%–5.72%`, `mean_score_ratio 0.91–0.945`), whereas the vast majority of lost runs stem from macro-level economic, sequencing, and boss-counterplay bleeding (`missed_oneshot_total = 7,001 / 18,747`, `HL1_FATAL = 677–761`, `near_loss_rate 40.6%–47.7%`).

Accordingly, the Belief-Aware Macro Value Search **focuses compute on 1–3 Ante macro branch points** and **leaves routine tactical subset selection unsearched** (handled directly by the `SubsetScorer` policy during teacher rollouts):

| Branch Category | Primary Phases | Pointer Action Types (`crates/balatro-core/src/pointer.rs`) | Rationale |
| :--- | :--- | :--- | :--- |
| `shop_buy_sell_reroll` | `shop` | `5` (`buy_shop_item`), `6` (`buy_and_use_shop_item`), `7` (`buy_voucher`), `8` (`buy_pack`), `9` (`reroll_shop`), `13` (`sell_joker`), `14` (`sell_consumable`), `15` (`use_consumable`) | High-leverage scaling & economy pivots across 1–3 Antes. |
| `booster_pack` | `pack_opening` | `11` (`pick_pack_item`), `12` (`skip_pack`) | Long-horizon deck fixing, Spectral/Tarot/Planet/Joker synergy. |
| `blind_skip` | `blind_select` | `0` (`select_blind`), `1` (`skip_blind`) | Tag EV vs. shop/interest loss over upcoming Ante curve. |
| `interest_preservation` | `shop` | `5`, `7`, `8`, `9`, `10` (`next_round`), `13`, `14` | Decisions crossing `$5` interest thresholds (up to `$25+` cap). |
| `joker_swap` | `shop`, `selecting_hand` | `5`, `13` | Slot-constrained Joker replacement and build transitions. |
| `boss_counterplay` | `blind_select`, `shop`, `selecting_hand` | `1`, `13`, `15`, `16` (`reroll_boss`) | Surviving fatal boss constraints (Needle, Wall, Eye, Verdant Leaf). |

**Unsearched**: Routine `selecting_hand` states where the decision reduces purely to `play_subset` (`3`) / `discard_subset` (`4`) with no boss-counterplay, joker-swap, or consumable action leverage.

> **Pure RL Guardrail**: Macro branch classification (`src/balatro_fsd/search/belief_macro_spec.py`) filters **which offline states receive background teacher search compute**. It never imposes hard-coded action rules, never overrides the student policy at inference time, and introduces zero reward-shaping penalties.

---

## 3. Mandatory Entry Gate Before Enabling the Teacher

Teacher search MUST remain gated OFF until all of the following conditions pass on the candidate parent checkpoint:

1. **All-15-Deck Critic Calibration**:
   - `val_ece_pwin < 0.03` across **every one of the 15 standard decks** (`EntryCalibrationGate` / `check_entry_calibration_gate`).
2. **No Deck-Specific Pessimistic Bias**:
   - Signed calibration bias (`mean_pred - empirical_win_rate`) bounded within `|bias| <= 0.05` per deck, explicitly resolving the Wave 8–9 `b_plasma` pessimistic bias (`val_pwin_mean_pred 0.152` vs. `target 0.273`, `val_ece_pwin = 0.1278`).
3. **Representation Readiness (Phase C Prerequisite)**:
   - `polE90 >= 30` and `clsR >= 0.70`, completed alongside the versioned v2 backbone scale-up (`6L d=384~512`).
4. **Native Engine Parity**:
   - Zero hidden-state leaks verified across `PublicSnapshot` restore and `max_abs_diff == 0.0` parity between live `PlayerView` and simulator re-entry.

---

## 4. Async Reanalyze & Self-Distillation Flywheel Architecture

Designed for high-memory unified architectures (e.g., 256 GB unified memory hosts) while remaining device-neutral for CPU/MPS/CUDA:

```
┌─────────────────────────────────────────────────────────────────────────┐
│                   256GB Unified-Memory Snapshot Ring                    │
│   PublicSnapshotRing entries (PlayerView JSON + metadata, NO RNG seed)  │
└───────────────┬─────────────────────────────────────────┬───────────────┘
                │                                         │
                ▼                                         ▼
┌───────────────────────────────┐        ┌────────────────────────────────┐
│   Spare CPU Cores (Async)     │        │     GPU / MPS Learner Loop     │
│   Rust Reanalyze Teacher      │        │  Pure Policy Transformer (π_θ) │
│   - 0.39ms/step simulator     │        │  - KL(π_search || π_θ) [fp32]  │
│   - K >= 16 public_reseed     ├───────►│  - Value regression (v_search) │
│   - 1–3 Ante macro horizon    │        │  - KataGo aux targets (train)  │
│   - Emits BeliefMacroRecord   │        │  - Pure +1/0 win/loss RL loss  │
└───────────────────────────────┘        └────────────────┬───────────────┘
                ▲                                         │
                │        Periodic weight sync             │
                └─────────────────────────────────────────┘
```

### Flywheel Stages

1. **Self-Play Snapshot Collection**: The current pure policy Transformer plays `EXIT_TRAIN_` episodes and pushes eligible macro branch `PublicSnapshot` entries into the in-memory ring buffer.
2. **Async Background Reanalyze**: Spare CPU cores run the `0.39ms` Rust simulator (`jackdaw-core`) to evaluate each macro branch across `K >= 16` independent `restore_rollout_game_from_public_view` worlds over a 1–3 Ante horizon, using the latest policy prior and calibrated `p_win` critic at the leaves.
3. **Validated Record Emission**: Each evaluated branch produces a `BeliefMacroRecord` carrying:
   - Normalized teacher policy distribution `pi_search` (validated finite, non-negative, simplex sum `= 1.0`, zero mass on illegal actions).
   - Aggregated belief value target `v_search` in `[0.0, 1.0]`.
   - `belief_k >= 16`, `public_state_only=True`, and validated `EXIT_TRAIN_` seed.
4. **Strict `fp32` Self-Distillation**: The learner minimizes:
   - `L_distill = belief_macro_kl_loss(student_logits, pi_search, legal_mask)` — strictly computed in `fp32` (`KL(pi_search || pi_theta)`) even if backbone activations use `bf16`/`fp16`.
   - Value regression toward `v_search` (with HL-Gauss / calibrated `p_win` heads).
   - Detached training-only KataGo auxiliary targets (0 inference overhead).
5. **Iterative Improvement**: As `pi_theta` and `V_theta` improve, refreshed snapshots are reanalyzed under the stronger network (MuZero Reanalyze), lifting the teacher ceiling across generations rather than saturating on a static offline dataset (unlike the retired `v30` one-shot distillation).

---

## 5. Live Deployment Contract (Searchless-First)

Regardless of how much offline/background search compute feeds the training flywheel, the **default live Windows Steam Balatro deployment** remains strictly searchless:

- **Search calls at live inference**: **`0`**
- **Strategy heuristics / action overrides**: **`0`**
- **Inference latency**: **`~25ms`** typical (`p95 <= 100ms` Tier 1 SLA)
- **Model footprint**: Pure distilled `EntityTokenTransformer + pointer_v1 + SubsetScorerHead` checkpoint (no detached training-only auxiliary heads exported, no runtime tree search dependencies).

Optional Tier 2/3 think-mode search remains strictly opt-in behind explicit flags for offline tournaments or analysis only.

---

## 6. Seed Isolation & Statistical Significance Gates

### Strict Seed Namespace Isolation

Following `src/balatro_fsd/review/postmortem.py` (`FORBIDDEN_POSTMORTEM_SEED_PREFIXES`) and `src/balatro_fsd/review/seed_registry.py`:

- **Allowed for teacher search & distillation**: **`EXIT_TRAIN_`** only (by default, via `validate_search_seed_prefix`).
- **Strictly forbidden (hard exception)**: **`GOLD_HOLDOUT*`** (including `GOLD_HOLDOUT1_`) and **`SEALED_HOLDOUT*`** (including `SEALED_HOLDOUT2_`).
- **Evaluation-only namespaces (excluded from default `EXIT_TRAIN_` allowlist)**: `UNSEEN_`, `GOLD_BENCH_`, `WHITE_BENCH_`, `DIAG_PROBE_W_`, `STAKE_DIAG_`.

### Statistical Promotion Gate

Any distilled generation must pass paired statistical comparison (`evaluate_paired_significance`) against its pre-distillation parent on isolated evaluation windows before promotion:

- Paired win-rate delta `delta_win_rate >= 0.05` (or generation-configured threshold).
- Paired z-score `z >= 1.645` (one-sided 95% confidence).
- Pre-release verification on unseen `GOLD_HOLDOUT_` (1,500 games) with `refused_actions == 0`, `softlocks == 0`, `nan_count == 0`, `inf_count == 0`, and `max_logit_diff == 0.0`.
