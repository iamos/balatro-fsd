# Rust Deep Audit (Read-Only) — `feat/phase-cd-ready` @ `ecf3d92`

> **Scope**: Read-only clippy and source audit of `token_encoder.rs`, `combat.rs`, `hybrid_env/`, `closed_loop_pool.rs`, and `crates/balatro-py/src/`. Zero Rust files were modified during this audit. All recommendations preserve **0-ULP bit-exact parity**, **pure physics** (`STATIC_GATE=PASS`), and avoid all rejected dead ends in `AGENTS.md §7.1` (no `mimalloc 3.7.3`, no `&Game` direct encoder rewrite, no continuous batching, no bf16 expansion).

## 1. Clippy Summary Stats

| Command | Target / Features | Warnings | Errors | Notes |
| --- | --- | ---: | ---: | --- |
| `cargo clippy --workspace --all-targets -j 6 -- -W clippy::all -W clippy::perf -W clippy::correctness -W clippy::suspicious` | `--all-targets`, default (`legacy-heuristic` OFF) | **0** | 0 | Output logged to `/tmp/audit_rust_deep.txt` (56 lines, build finished in 6.79s). |
| `cargo clippy --workspace --lib -j 6 --features legacy-heuristic -- -W clippy::all -W clippy::perf -W clippy::correctness -W clippy::suspicious` | `--lib`, `--features legacy-heuristic` | **0** | 0 | Clean under legacy feature set (1.81s). |
| `cargo clippy --workspace --lib -j 6 -- -W clippy::unwrap_used -W clippy::expect_used` | `--lib`, default | **1** | 0 | Single `expect()` in `crates/balatro-infer/src/live_frame.rs:116` (thread-local cache). |

- `clippy::all`: 0 warnings
- `clippy::perf`: 0 warnings
- `clippy::correctness`: 0 warnings
- `clippy::suspicious`: 0 warnings
- `clippy::unwrap_used` (lib): 0 warnings
- `clippy::expect_used` (lib): 1 warning (non-hot live-bridge helper, outside `hybrid_env/` hot path)

The workspace's clippy hygiene is already strong; remaining gains come from **per-call heap allocations in hot paths** and **minor panic-hardening cleanup**.

## 2. Detailed Findings Table

| # | Location (`file:line`) | Severity | Category | Root Cause | Recommended Fix (0-ULP Safe) | Expected Impact |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `crates/balatro-solver/src/combat.rs:1111-1136` | High | alloc / perf | In `search_gate_joker_order` (`n >= 4`, up to `8` jokers), each of up to 3 passes allocates `BTreeSet<Vec<usize>>` and, for every `(i, j)` pair inside every unpinned block, allocates `candidates = Vec::with_capacity(3)`, `swapped = current.clone()`, `shifted_ij = current.clone()`, `shifted_ji = current.clone()`, plus `cand.clone()` on every `seen.insert(...)`. | Replace `Vec<usize>` keys with fixed-size stack `[u8; 8]` (or packed `u64` permutation key, since `n_jokers <= 8`) and evaluate the 3 candidate permutations in place from stack buffers. Use a small `FxHashSet<u64>` or pre-allocated reusable `Vec<u64>` buffer. | Eliminates `O(n^2)` heap allocations + BTree node allocs per joker-order search; identical traversal order and 0-ULP scores. |
| 2 | `crates/balatro-solver/src/combat.rs:1550` | Medium | alloc / perf | Inside `solve_combat_internal`, the `optimize_order && !fast_probe` branch calls `build_play_subsets(game, &buf.scored, subsets)` (allocating fresh `entries` and `required` `Vec`s at lines 771–772), whereas the `!optimize_order` branch directly above (`combat.rs:1377`) already reuses `buf.subset_entries` and `buf.subset_required` via `build_play_subsets_into`. | Switch line 1550 to `build_play_subsets_into(game, &buf.scored, subsets, &mut buf.subset_entries, &mut buf.subset_required, false)`. | Removes 2 `Vec` allocations per `optimize_order` combat solve; exact same output bytes. |
| 3 | `crates/balatro-py/src/vec_env.rs:291-313, 410-438` | Medium | alloc / perf | `step_batch_pointer_zero_copy` and `step_batch_pointer_full_zero_copy` allocate `spans = vec![...]` (13–25 `Span` entries) on every batched step solely for `disjoint(&spans)`. In addition, `step_batch_pointer_zero_copy` (`vec_env.rs:310-313`) copies `action_types`, `entity_slots`, `card_masks`, and `target_masks` into 4 fresh `Vec`s via `.to_vec()` (unlike `step_batch_pointer_full_zero_copy` lines 440–443, which already borrows slices directly). | Store `Span`s in a fixed stack array `[Span; N]` (with a slice `&spans[..len]` when `physics_summary` is `Some`), and borrow the 4 action input slices directly in `step_batch_pointer_zero_copy` (holding read-only slices is safe because `disjoint` already validated non-overlap). | Eliminates 1–5 heap allocations per Python↔Rust step boundary call; pure FFI plumbing, 0-ULP. |
| 4 | `crates/balatro-solver/src/combat.rs:1631-1638` | Low-Med | alloc / perf | `eval_saved_play` allocates a fresh `Vec<usize>` via `indices.to_vec()` on every `w.step_in_place(&Action::PlayHand(indices.to_vec()))` call. | Pass a caller-owned reusable `play_buf: &mut Vec<usize>` (`clear` + `extend_from_slice`) mirroring `evaluate_subset_on_base`. | Avoids per-call heap alloc during saved-play re-evaluation; 0-ULP. |
| 5 | `crates/balatro-core/src/token_encoder.rs:852-877, 1301-1316` | Low | perf | `push_row` calls `tokens.version.group_dims()` and `tokens.version.group_flat_offsets()` on every entity row inside loops instead of hoisting once per `encode_entity_tokens_impl`. Separately, `encode_entity_tokens_into` fills the full max-sized backing arrays unconditionally. | Hoist `dims` and `offsets` once in `encode_entity_tokens_impl` and pass them into `push_row` (or make `push_row` a closure capturing them). Keep full zeroing intact for strict 0-ULP parity across version switches. | Minor reduction in per-row branch/lookup overhead inside the token encoder loop; strictly 0-ULP. |
| 6 | `crates/balatro-py/src/eval_arena.rs:772-786, 890-905` | Low | alloc | `write_combat_lookahead_into` and companion lookahead bindings allocate `spans = vec![...]` and 2–3 `.to_vec()` action copies per call. | Same stack-array `[Span; N]` + borrowed slice pattern as Finding #3. | Small cleanup for lookahead/eval paths (non-PPO-training hot path); 0-ULP. |
| 7 | `crates/balatro-solver/src/combat.rs:253-303` | Low | alloc / readability | `build_play_candidates` declares 4 `Vec<bool>` locals (`protected_vec`, `face_vec`, `glass_vec`, `black_vec`) unconditionally; when `n <= 16` (almost always) they never allocate, so runtime cost is near-zero, though the branch duplicates loop logic. | Optional cleanup: replace the 4 `bool` arrays/vecs with a single `u16` bitmask (or `u64` for hands up to 64 cards) when `n <= 64`, removing the fallback branch cleanly. | Negligible `collect_s` gain; cleaner stack layout and simpler code. |
| 8 | `crates/balatro-infer/src/live_frame.rs:116` | Low | panic-safety | Only `expect()` in the entire workspace `--lib` build: `cache.as_ref().expect("public game cache populated")` after unconditionally populating the thread-local `LIVE_PUBLIC_CACHE`. | Return the `(game, snapshot)` reference via an `if let Some(cached) = cache.as_ref()` returning `Result` so no panic path exists even under future refactors. | Removes the last `clippy::expect_used` warning in `--lib`. (Note: outside `hybrid_env/` hot path.) |
| 9 | `crates/balatro-infer/src/hybrid_env/single.rs:1822-1823, 1945-1961` | Info | alloc | Episode-end telemetry allocates `boss_key`/`boss_name` `String`s; truncated episodes box `TerminalTokenObs` with two `to_vec()` copies. Only executes once per episode / truncation. | Leave as-is unless profiling shows episode-reset overhead. | Negligible vs per-step `collect_s`. |
| 10 | `crates/balatro-infer/src/closed_loop_pool.rs:1090-1121` | Info | alloc / perf | `write_free_row` calls `clear_row` (filling all 20 slice buffers). Already zero-allocation and only runs when freeing a slot. Production code before `#[cfg(test)]` has 0 `unwrap`/`expect`/`panic!`. | Leave as-is; already clean. | N/A. |

### Production Panic-Safety Notes
- Across all audited production paths (`token_encoder.rs`, `combat.rs`, `hybrid_env/`, `closed_loop_pool.rs`, `crates/balatro-py/src/`), `cargo clippy --workspace --lib -- -W clippy::unwrap_used -W clippy::expect_used` found **0** `unwrap()` and **0** `expect()` warnings (the sole lib-wide `expect()` is in `crates/balatro-infer/src/live_frame.rs:116`).
- `crates/balatro-infer/src/hybrid_env/vec_pool.rs` worker threads already wrap `steal_loop` in `std::panic::catch_unwind` (`vec_pool.rs:2287-2295`) and recover cleanly via `reset_env_guarded` (`vec_pool.rs:1720-1740`).

## 3. Prioritized Top 5 Candidates (Single Rust Build Cycle)

1. **`combat.rs:1111-1136` — Stack-keyed `search_gate_joker_order` (`[u8; 8]` / `u64` instead of `BTreeSet<Vec<usize>>` + 4 `Vec` allocs per `(i, j)` pair)**
   - Highest algorithmic allocation density in the solver when `n_jokers >= 4`. Pure physics, deterministic traversal order, 0-ULP.
2. **`combat.rs:1550` — Reuse `buf.subset_entries` / `buf.subset_required` via `build_play_subsets_into`**
   - 2-line change matching the existing `!optimize_order` branch at `combat.rs:1377`. Eliminates 2 `Vec` allocations per `optimize_order` solve.
3. **`vec_env.rs:291-313, 410-438` — Stack `[Span; N]` for `disjoint` + borrow action slices in `step_batch_pointer_zero_copy`**
   - Eliminates 1–5 heap allocations on every Python↔Rust step boundary call. Pure FFI, zero math change.
4. **`combat.rs:1631-1638` — Reusable `play_buf: &mut Vec<usize>` in `eval_saved_play`**
   - Removes per-call `indices.to_vec()` allocation during saved-play re-scoring.
5. **`token_encoder.rs:852-877, 1318-1503` — Hoist `group_dims()` and `group_flat_offsets()` out of `push_row`**
   - Trivial, zero-risk cleanup reducing per-row metadata lookup in every token encoding call.

*(Optional bonus during the same build cycle: `live_frame.rs:116` to bring workspace `--lib` `clippy::expect_used` to 0.)*

## 4. Verification Checklist (For Tomorrow's Single Build Cycle)

Run **only** when no training/eval process holds `src/balatro_fsd/_native.abi3.so`:

- [ ] `cargo fmt --all -- --check`
- [ ] `cargo clippy --workspace --all-targets -- -D warnings`
- [ ] `cargo clippy --workspace --all-targets --features legacy-heuristic -- -D warnings`
- [ ] `cargo test --workspace`
- [ ] `cargo test --workspace --features legacy-heuristic`
- [ ] Build release `_native.abi3.so` with macOS dynamic lookup flags:
  ```bash
  RUSTFLAGS="-C link-arg=-undefined -C link-arg=dynamic_lookup" cargo build --release -p balatro-py --features pyo3/extension-module
  otool -L src/balatro_fsd/_native.abi3.so  # confirm no dynamic libpython3.* / Python.framework
  ```
- [ ] **256 envs × 128 steps bit-exact 20-buffer SHA-256 gate**:
  ```bash
  PYTHONPATH=src "$TORCH_PY" scripts/verify_bit_exact_256x128.py --so src/balatro_fsd/_native.abi3.so --out artifacts/bitexact.json
  # Expect: hash_mismatches=[], steering_exact=True
  ```
- [ ] `PYTHONPATH=src "$TORCH_PY" scripts/verify_solver_signoff.py` (`STATIC_GATE=PASS`, `max_abs_diff=0.0`)
- [ ] Re-measure 256×128 CPU throughput pre/post to quantify actual `collect_s` delta.

## 5. Next Single Rust Build Cycle Deletion Candidates (Read-Only Inventory)

No Rust files were modified during this audit. The following legacy `v7`/`v8_physics`/`v9_all_deck` encoder and compatibility paths should be evaluated for deletion in the next single Rust build cycle (after confirming no remaining fixture or external caller depends on them):

| File & Lines | Legacy Symbol / Path | Rationale |
|---|---|---|
| `crates/balatro-core/src/token_encoder.rs:53-92` | `v7` (`186/666`) & `v8_physics` (`190/825`) layout constants (`GLOBAL_TOKEN_DIM_V8`, `GROUP_DIMS_V8`, `GROUP_FLAT_OFFSETS_V8`, `GROUP_FLAT_DIM_V8`, `DECK_SUMMARY_FEAT_DIM_V8`) | Superseded by production `v11_zero_drop_p2` (`252/1497`). |
| `crates/balatro-core/src/token_encoder.rs:94-123` | `v9_all_deck` (`211/825`) layout constants (`GLOBAL_TOKEN_DIM_V9`, `GLOBAL_TOKEN_DIM_V10`, `V9_DECK_KEYS`, `V9_DECK_RULE_DIM`) | Retain only the deck-key/rule tables still shared by `v11_zero_drop_p2`; drop redundant versioned aliases. |
| `crates/balatro-core/src/token_encoder.rs:200-245` | `TokenVersion::{V7, V8Physics, V9AllDeck}` parse/match arms | Removes dead branching once Python and fixtures standardize exclusively on `v11_zero_drop_p2` (keep `v10_zero_drop` only while needed for `WT-Z` parity). |
| `crates/balatro-infer/src/eval_arena/` | Legacy `v7`/`v8`/`v9` version-dispatch checks | Simplifies arena setup and matches Python `v1~v30` purge. |
| `crates/balatro-core/src/token_encoder.rs` | `v7`/`v8`/`v9` docstrings & prefix comments | Sync comments with `v11_zero_drop_p2` as the canonical layout. |

*Note: Do NOT remove `crates/balatro-infer/src/heuristic.rs` behind `--features legacy-heuristic` until `fixtures_parity.rs` migrates off it.*
