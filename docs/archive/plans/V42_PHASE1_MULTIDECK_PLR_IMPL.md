# V42 Phase 1 — Rust Multi-Deck / PLR / F5 Implementation Notes

Scope: opt-in Rust/PyO3 infrastructure for 15-deck × 8-stake mixed training. All new
features default OFF; the legacy single-`b_red`, uniform-FDR, v11 layout path is
byte-identical (20-buffer SHA-256 + steering SHA-256 match pre-change baseline).

## 1. `deck_mixture` and per-episode deck sampling

- `HybridEnvCore` / `HybridVecEnvCore` gain `deck_mixture: Vec<(CenterId, f64)>`
  (via `new_with_back_fdr_and_decks` / `new_with_back_fdr_and_deck_mixture`).
  Default empty = fixed `back` (`b_red`).
- Per-episode deck selection is deterministic from the run seed using the same 64-bit
  FNV-1a + SplitMix64 hash as stake sampling with domain separation
  (`"{run_seed}\x1fdeck"`), so replaying `reset(seed)` reproduces both stake and deck.
- `parse_deck_mixture` validates keys through `parse_deck_back` (15 standard backs only;
  `b_challenge`/unknown rejected) and filters non-finite/non-positive weights.
- PyO3 `NativeHybridVecEnv(..., deck_mixture=None)` and
  `NativeTokenRolloutState(..., deck_mixture=None)` / `collect_rollout_native` /
  `shared_ring` config forwarding.

## 2. `reset_queue` deck dimension

- Queue entries are `ResetTask { seed, stake, deck: Option<CenterId> }`.
- `push_reset_seed(env_idx, seed, stake[, deck])` keeps the 3-arg Python/Rust signature
  compatible; `deck=None` resolves deterministically from the seed (fixed `back` when no
  mixture). Explicit `deck` overrides the sampled deck. Panic-safe peek/commit semantics
  are preserved (commit checks seed/stake/deck).

## 3. Episode telemetry and `by_deck_stake`

- `StepOutcome.episode_deck: Option<String>` on terminal steps; PyO3 ended-info emits
  `"deck"` only when `Some`.
- `SteeringEpisode.deck: Option<String>` and `SteeringMetrics.by_deck_stake` JSON map keyed
  `"{deck}:s{stake}"` with `episodes/wins/losses/truncated/win_rate_pct/mean_ante/`
  `death_ante_buckets`. Both are omitted for legacy default `b_red` single-deck runs so
  default steering JSON stays byte-identical.

## 4. FDR PLR metadata and opt-in weighted selection

- `FdrSnapshot` stores `priority` (default 1.0), `last_generation`, and `deck`.
  `FdrRestoreMeta` exposes `priority`, `staleness`, `last_generation`, `deck` alongside
  `source_ante`.
- `FdrSnapshotRing` maintains a monotonic clock advanced on capture/restore;
  `staleness = generation - last_generation`. `FdrConfig.weighted_selection`
  (PyO3 `fdr_weighted_selection`, default `false`) enables
  `weight = (max(priority, 0) + 1) * (1 + staleness)`. Default `false` uses the legacy
  uniform `pick_index` path and RNG draw sequence unchanged.
- PyO3 `set_fdr_priority(priority, deck=None)`: validates finite priority and deck key,
  updates existing snapshots and future capture defaults/per-deck overrides (ring lock,
  pure infrastructure; no strategy logic). `fdr_stats_json` adds
  `weighted_selection`, `generation`, `default_priority`, `deck_priorities`,
  `ring_by_deck`.

## 5. F5 shop overflow contract within v11 invariant

- v11 layout is unchanged: `GLOBAL_TOKEN_DIM_V11=252`, `GROUP_FLAT_DIM_V11=1497`,
  `GROUP_MAX_SLOTS=[16,10,4,8,5,1,1,1,1,1]`.
- Canonical shop emission order remains `shop_items -> shop_vouchers -> shop_boosters`;
  overflow beyond 8 slots drops later entries (vouchers/boosters first when items fill
  the region) and increments `EntityTokens.truncation[SHOP]`, surfaced through
  `StepOutcome.token_truncation` / `HybridVecEnvCore.token_truncation_totals`.
- Pointer masks use the same offsets/caps, so dropped slots have no entity bits/action
  type dangling (F24 parity). Rust regression tests cover both token ordering/truncation
  and partial-overflow pointer masks.

## Gates

- `cargo fmt --all -- --check`
- `cargo clippy --workspace --all-targets -- -D warnings` (default and `--features legacy-heuristic`)
- `cargo test --workspace` (default and `--features legacy-heuristic`)
- `scripts/verify_solver_signoff.py`, `scripts/verify_bit_exact_256x128.py`, `otool -L`
- Python targeted suites (`test_v42_multideck_plr.py`, FDR, R2 deck/shop, collector,
  zero-drop sensitivity, v11 checkpoint load).
