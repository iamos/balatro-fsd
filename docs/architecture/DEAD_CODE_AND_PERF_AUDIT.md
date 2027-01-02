# Dead Code & Performance Audit

> Scope: Isolated staging worktree (`feat/post40h-stage`), Python (`src/`, `scripts/`, `tests/`) and read-only Rust (`cargo clippy --workspace --all-targets`).  
> Non-interference: Active training processes, Wave 10 conflict files (`scripts/train_token_ppo.py`, `scripts/run_v32a_converge.py`, `src/balatro_fsd/training/ppo_trainer.py`, `src/balatro_fsd/training/policy_math.py`, `src/balatro_fsd/training/token_model.py`), calibration staging files, vendored crates (`vendor/`), and all Rust sources were **not** modified.

## 1. Static Analysis Commands & Raw Totals

All tool outputs were redirected to `/tmp` logs before aggregation:

```bash
uvx vulture src scripts tests --min-confidence 80 > /tmp/audit_vulture.txt 2>&1 || true
uvx ruff check --select F,B,PERF,SIM,PIE src scripts tests > /tmp/audit_ruff.txt 2>&1 || true
CARGO_TARGET_DIR=/tmp/balatro-fsd-clippy-audit CARGO_BUILD_JOBS=6 \
  cargo clippy --workspace --all-targets -j 6 -- \
  -W dead_code -W unreachable_code -W unused_imports -W clippy::perf -W clippy::redundant_clone \
  > /tmp/audit_clippy.txt 2>&1 || true
```

| Analyzer | Scope | Total Findings | Notes |
| --- | --- | ---: | --- |
| `vulture` (`--min-confidence 80`) | `src/`, `scripts/`, `tests/` | 7 | 5 unused imports, 2 unused variables in tests |
| `ruff` (`F,B,PERF,SIM,PIE`) | `src/`, `scripts/`, `tests/` | 483 | 211 auto-fixable, 180 unsafe fixes (`F401`: 163, `SIM105`: 83, `SIM117`: 53, `B905`: 45, `SIM102`: 26, `PERF401`: 23, `F841`: 17, `SIM114`: 17, `SIM108`: 10, `SIM103`: 9, `F405`: 9, `B007`: 6, `SIM118`: 4, `B904`: 4, `SIM201`: 2, `SIM210`: 2, `B010`: 2, `B023`: 2, `SIM300`: 2, `PERF403`: 1, `SIM110`: 1, `SIM401`: 1, `F811`: 1) |
| Python `ast` reachability scan | 323 `.py` files, 7,922 defs (`syntax_errors=0`) | 326 unreferenced candidates | `src`: 53, `scripts`: 5, `tests`: 268 (excludes `__*__`, `test_*`, `Test*`, `main`, `cli`) |
| `cargo clippy` (read-only) | Rust workspace (`--all-targets`) | 31 unique warnings | `dead_code`: 0, `unreachable_code`: 0, `unused_imports`: 0, `clippy::perf`: 0, `clippy::redundant_clone`: 31 (1 production, 30 test-only) |

## 2. Grade A — Safe Immediate Cleanup / Micro-Optimizations Applied (14 Files)

All 14 Grade A edits are strictly behavior-identical (removed provably unused imports/locals, redundant `dict.get(..., None)`, redundant `range(0, ...)`, and unused loop key unpacking):

| File | Diff Stat | Change Summary | Safety Rationale |
| --- | --- | --- | --- |
| `scripts/audit_gold_losses.py` | `+2 / -2` | `ID_TO_BOSS.get(int(...), None)` -> `ID_TO_BOSS.get(int(...))` | `dict.get` defaults to `None` in Python |
| `scripts/verify_r1_r2_audit.py` | `-6` | Removed unused `hashlib`, `math`, `jsdrop`, `shopsdrop`, `parent_pad`, `parent_cat` | No side effects; none read after assignment |
| `scripts/win11/lovely_anchor.py` | `-1` | Removed unused `import sys` | Unused stdlib import |
| `scripts/win11/setup_zero_shell.py` | `-1` | Removed unused `import sys` | Unused stdlib import |
| `src/balatro_fsd/bridge/player_view_adapter.py` | `-5` | Removed 5 unused private import aliases (`_ABILITY_BOOL_FIELDS`, `_ABILITY_NUMERIC_FIELDS`, `_ABILITY_OPTIONAL_NUMERIC_FIELDS`, `_normalize_key`, `_snapshot_pack_cards`) | Private `_`-prefixed aliases not referenced in module |
| `src/balatro_fsd/eval/promotion_stats.py` | `+1 / -1` | `range(0, min(b, c) + 1)` -> `range(min(b, c) + 1)` | Identical integer sequence |
| `src/balatro_fsd/review/postgame_review.py` | `+1 / -1` | `for _sid, grp in by_seed.items():` -> `for grp in by_seed.values():` | `_sid` unused; avoids unpacking key tuple |
| `src/balatro_fsd/training/exit_distill.py` | `-1` | Removed unused `COMBAT_CATEGORIES` import | Unused import |
| `src/balatro_fsd/training/shared_ring.py` | `-2` | Removed unused `Path` and `rollout_buffer_field_specs` imports | Unused imports |
| `tests/unit/test_bit_exact_hotpath_opt.py` | `-4` | Removed unused `ENTITY_SLOTS`, `NUM_CAT_FIELDS`, `TOKEN_SEQ_LEN`, and duplicate local `Path` import | Unused imports inside test methods |
| `tests/unit/test_deck_stake_film_and_anchor_l2_init.py` | `-3` | Removed unused `torch.nn as nn`, `POINTER_ENTITY_SEQ_LEN`, `POINTER_NUM_ACTION_TYPES` | Unused imports |
| `tests/unit/test_entity_token_encoder.py` | `+1 / -2` | Removed unused `ENTITY_TOKEN_GROUPS` and `GLOBAL_TOKEN_DIM` imports | Unused imports |
| `tests/unit/test_live_boundary_hardening.py` | `-4` | Removed unused `os`, `re`, `socket`, `threading` imports | Unused stdlib imports |
| `tests/unit/test_native_token_collector.py` | `-2` | Removed unused `GROUP_DIMS` and local `json` import | Unused imports |

## 3. Grade B — False Positives / Dynamic Calls / Backwards-Compat Preserved

Intentionally **not** modified in this audit pass:

- **AST reachability candidates (`326` total: `src=53`, `scripts=5`, `tests=268`)**: Primarily public/protocol methods, base-class hooks (`StrategyPolicy`, `log_message`, `do_GET`), PyO3/bridge helpers (`translate_mask`, `classify_joker_arithmetic`, `as_mapping`, `to_float`, `to_int`, `to_bool`, `to_str`), and unit test helpers invoked indirectly or exported for compatibility.
- **Re-export / facade imports (`F401`, especially `src/balatro_fsd/training/token_online.py` (9), `native_collector.py` (52), `ppo_trainer.py` (31), `rollout_buffer.py` (15), `checkpoint.py` (21 total warnings))**: `scripts/train_token_ppo.py` and external callers/tests perform star-imports or compat imports from these modules. Wait until Wave 10 merges before pruning unused re-exports with explicit `__all__` verification.
- **Vulture findings in Wave 10 conflict / test files (`7` total)**: `scripts/compare_checkpoints.py:84` (`TWO_STAGE_STAGE1_NUM_SEEDS`), `native_collector.py:156` (`phase_index_from_global`), `ppo_trainer.py:108` (`phase_index_from_global`), `rollout_buffer.py:73` (`encode_step`, `phase_index_from_global`), `tests/unit/test_rl_phantom_td_and_critic_calib.py:476` (`with_pwin`), `tests/unit/test_v39_pipeline_wiring_fixes.py:586` (`old_ref`). Preserved to avoid conflicts with active training branches.
- **Remaining Ruff warnings on the 14 Grade A files (`64` total)**:
  - `B905` (25): `zip()` without explicit `strict=` — changing can alter behavior if lengths ever differ; treat separately with test coverage.
  - `SIM105` (13 in `src/balatro_fsd/training/shared_ring.py`): `try/except Exception: pass` during IPC/cleanup teardown — kept as-is to avoid adding `contextlib.suppress` call overhead/churn in teardown paths.
  - `F841` (8), `SIM117` (6), `PERF401` (4), `SIM102` (3), `SIM114` (3), `B007` (1), `SIM108` (1): style/refactor items deferred outside minimal Grade A scope.
- **Rust test-only `clippy::redundant_clone` (`30` of `31` unique warnings)**: Located in `#[cfg(test)]` blocks or `tests/` (`crates/balatro-solver/src/combat_tests.rs`: 9, `crates/balatro-infer/src/hybrid_env/tests.rs`: 7, `crates/balatro-infer/src/eval_arena/tests.rs`: 4, `crates/balatro-core/src/token_encoder.rs` test mod: 3, `crates/balatro-solver/tests/all_deck_solver_regressions.rs`: 2, `crates/balatro-infer/src/live_order.rs` test mod: 1, `crates/balatro-infer/src/anytime_pimc.rs` test mod: 1, `crates/balatro-infer/src/lib.rs` test mod: 1, `crates/balatro-core/src/encoder.rs` test mod: 1, `crates/balatro-core/tests/public_field_contract.rs`: 1). Zero production runtime impact.

## 4. Grade C — Post-40h Candidates (Require Rust Rebuild or 0-ULP / 5-Cycle MPS A/B Gate)

### Top 5 Candidates

| Rank | Location | Finding | Expected Impact | Verification Gate |
| ---: | --- | --- | --- | --- |
| 1 | `crates/balatro-infer/src/live_order.rs:600` | Production `clippy::redundant_clone`: `let initial_hand_type = base_sol.hand_type.clone();` (only non-test Rust warning in entire workspace) | Eliminates one redundant allocation/clone on live joker-reorder evaluation path | Single post-40h Rust rebuild + `cargo clippy --workspace --all-targets -- -D warnings` (both feature sets) + `verify_bit_exact_256x128.py` (0-ULP) |
| 2 | `src/balatro_fsd/training/ppo_trainer.py:1384` | `F811`: Parameter `subset_entropy` shadows imported unused `subset_entropy` from line 146; plus `31` `F401` unused imports (Wave 10 conflict file) | Removes symbol shadowing risk and shrinks module import graph | Post-Wave-10 cleanup + CPU unit tests + 5-cycle MPS A/B (`NaN/Inf/Error = 0`) |
| 3 | `src/balatro_fsd/training/native_collector.py:245` | `PERF401`: Loop `entries.append((int(stake), float(share)))` -> `entries.extend(...)` (plus `B010` at lines `1881`, `1886` using `setattr` with constant `"truncated_values"`, and `52` `F401` unused imports) | Slightly cleaner/faster stake-mixture setup and direct attribute assignment in rollout buffer commit | Unit test parity on `native_collector` + 5-cycle MPS A/B |
| 4 | `src/balatro_fsd/live/anomaly_logger.py:1388`, `1842`, `2290` | `PERF403` (dict-comp opportunity at L1388) and `PERF401` (list-comp/`extend` opportunities at L1842, L2290) | Minor CPU overhead reduction in live anomaly snapshot formatting | Live boundary unit tests (`test_live_boundary_hardening.py` + `test_live_state_source.py`) |
| 5 | `tests/unit/test_exporter_playhand_stall_fix.py:311`, `402` | `B023`: Function definition inside loop captures loop variable `receiver` without binding default arg | Prevents latent closure bug if loop executes multiple iterations | Unit test run for `test_exporter_playhand_stall_fix.py` |

Additional lower-priority Grade C items deferred behind Top 5:
- Remaining `PERF401` sites (18 outside `native_collector.py` and `anomaly_logger.py`): `scripts/eval_shop_search.py:281`, `scripts/run_balatrobot_agent.py:2017`, `scripts/run_v32a_converge.py:495`, `593`, `scripts/run_v41.py:793`, `scripts/verify_sim2sim_diff.py:378`, `scripts/verify_solver_signoff.py:316`, `src/balatro_fsd/bridge/player_view_adapter.py:454`, `476`, `495`, `src/balatro_fsd/eval/promotion_gate.py:954`, `1036`, `src/balatro_fsd/review/exit_dataset_audit.py:971`.
- Remaining `F841` unused local variables (17 across `scripts/eval_shop_search.py`, `scripts/verify_batch_a_physics.py`, `src/balatro_fsd/review/exit_dataset_audit.py`, `src/balatro_fsd/review/postgame_review.py`, `tests/unit/test_live_boundary_hardening.py`, `tests/unit/test_live_state_source.py`).

## 5. Verification Results (Worktree, CPU-Only)

- **`uvx ruff check --select F,B,PERF,SIM,PIE` on the 14 Grade A files**: `64` remaining warnings (all classified Grade B/C above: `B905`: 25, `SIM105`: 13, `F841`: 8, `SIM117`: 6, `PERF401`: 4, `SIM102`: 3, `SIM114`: 3, `B007`: 1, `SIM108`: 1). Zero `F401`, `F811`, `F821`, or syntax errors.
- **`$TORCH_PY -m py_compile` on 9 non-test Grade A files**: `PY_COMPILE=OK`.
- **CPU-only `$TORCH_PY -m unittest`**:
  - `tests/unit/test_entity_token_encoder.py` + `tests/unit/test_live_boundary_hardening.py`: `Ran 34 tests in 2.416s — OK`.
  - Combined 5-file run (`test_bit_exact_hotpath_opt.py`, `test_deck_stake_film_and_anchor_l2_init.py`, `test_entity_token_encoder.py`, `test_live_boundary_hardening.py`, `test_native_token_collector.py`): `Ran 59 tests in 2.666s` — 42 passed, 17 errors, **all 17** strictly `ModuleNotFoundError: No module named 'balatro_fsd._native'` (untracked `.abi3.so` intentionally absent in isolated staging worktree).
- **Personal-path hygiene check**: Verified `0` matches for personal home-directory or username patterns in this document and the 14 modified files.
