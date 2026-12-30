# Math & Library Audit (`MATH-AND-LIBRARY-AUDIT`)

- **Audit Date**: 2026-12-30
- **Base Commit**: `main` @ `ba0b6ab` (strictly read-only static audit; zero edits to `crates/`, `Cargo.toml`, `vendor/`, or `_native.abi3.so`; zero GPU/MPS interference with `task-848`)
- **Non-duplication**: Complements `docs/architecture/ACADEMIC_RIGOR_AND_DESIGN_AUDIT.md` by focusing on concrete numerical bugs, precision edge cases, MPS/PyTorch backend suitability, Python hot loops, and Rust crate hygiene.

## 1. Combined Severity Counts

| Severity | Python | Rust | Total |
|---|---:|---:|---:|
| **`[P0-MathBug]`** | 1 | 0 | **1** |
| **`[P1-NumericalRisk]`** | 6 | 2 | **8** |
| **`[P2-LibOpt]`** | 5 | 3 | **8** |
| **`[OK]`** | 10 | 5 | **15** |

---

## 2. Python Math & Numerical Precision Findings (`SUB-MATH-AUDIT`)

### 2.1 GAE & Rollout Boundaries
| Severity | Item | Location (`file:line`) | Detail & Fix Direction |
|---|---|---|---|
| **`[P0-MathBug]`** | `TimeLimit.truncated` bootstraps `V(s_0_of_next_episode)` instead of `V(s_truncated)` | `src/balatro_fsd/training/native_collector.py:543-548, 1402-1438`; `src/balatro_fsd/training/policy_math.py:1349-1354`; Rust auto-reset: `crates/balatro-infer/src/hybrid_env/single.rs:1885-1895` | When `dones_2d[e, t] & truncated_2d[e, t]`, `terminal_2d` is `False`, so `next_2d` bootstraps `values_2d[e, t+1]` (or `boot` at `t=steps-1`), which belongs to the **new auto-reset episode** (`s_0` at Ante 1). GAE recursion stops correctly at the boundary, so the sole defect is cross-episode bootstrap contamination. Full fix requires capturing `V(s_final_truncated)` before Rust auto-reset (Rust-rebuild backlog) — or masking truncation bootstrap safely to avoid cross-episode leakage when pre-reset obs is unavailable. |
| **`[OK]`** | Welford `update_running_std` & zero-bootstrap MC scale | `policy_math.py:1138-1156, 1365-1367`; `native_collector.py:562-564` | Exact `float64` parallel variance merge with finite filtering and `min_std=1e-3` floor. |

### 2.2 Probability / Log / Entropy / KL / Autoregressive Heads
| Severity | Item | Location (`file:line`) | Detail & Fix Direction |
|---|---|---|---|
| **`[P1-NumericalRisk]`** | Unchecked all-False masks & `x * 0.0` `NaN` propagation | `policy_math.py:124-126` (`masked_type_teacher_kl`), `496-516` (`pointer_entity_log_prob_and_entropy` non-`active_idx`), `888-891` (`masked_distribution`), `901-909` (`masked_teacher_kl`), `912-917` (`masked_entropy`) | Uses `masked_fill(~mask, -1e9)` without `has_valid` row guard; non-`active_idx` branch computes `lp`/`ent` on inactive rows then multiplies by `active = use_entity.float()`, risking `NaN * 0.0 = NaN` in backward. Use `has_valid` + `torch.where(mask, ..., 0.0)`. |
| **`[P1-NumericalRisk]`** | Autoregressive `card_target` uses `* active_f` instead of `torch.where` | `token_model.py:2375-2381` (`pointer_card_log_prob_and_entropy`), `2567-2590` (`sample_pointer_card_targets`) | `total_logp = total_logp + lp_t * active_f` propagates `NaN` if any inactive step yields `NaN`/`Inf`. Replace with `torch.where(step_active, lp_t, 0.0)`. |
| **`[P1-NumericalRisk]`** | Unclamped `torch.exp(log_ratio)` in `approx_kl` / `staleness_kl` | `ppo_trainer.py:3435-3438, 4202` | `log_ratio > 88.7` in `fp32` overflows `exp` to `inf`, polluting KL telemetry. Clamp `log_ratio` (e.g. `[-20.0, 20.0]`) for telemetry or guard `isfinite`. |
| **`[OK]`** | Zero raw `torch.log(softmax(...))` & joint PPO factorization | `policy_math.py:109, 185-417`; `ppo_trainer.py:2884-2903` | All log-probs use `F.log_softmax`; joint `logp_act = type_logp + ent_lp + card_lp + subset_lp` matches sampling. |

### 2.3 Distributional & Statistical Edge Cases
| Severity | Item | Location (`file:line`) | Detail & Fix Direction |
|---|---|---|---|
| **`[P1-NumericalRisk]`** | `hl_gauss_target_probs` silently turns `NaN` targets into uniform `1/num_bins` | `policy_math.py:2085-2104` | `row_sum > 1e-12` evaluates `False` for `NaN`, silently substituting uniform `1/51`. Raise/fail-fast (or explicitly guard non-finite targets) so corrupted returns cannot silently flatten critic targets. |
| **`[P1-NumericalRisk]`** | `svd_effective_rank` fixed absolute `1e-12` floor | `repr_health.py:482-509` | Large-magnitude constant matrices leave float32 centering noise `~1e-4 >> 1e-12`, inflating `eff_rank_ctr`/`e90`. Use relative tolerance (`max(n, d) * finfo(float32).eps * s_max`). |
| **`[OK]`** | ECE boundary bins (`p=0.0`, `p=1.0`) | `repr_health.py:1027, 1098, 1143, 1169` | Clipped `[0, 1]`, `min(num_bins - 1, floor(p * num_bins))`, sums in `float64`. |
| **`[OK]`** | McNemar / Wilson / Newcombe guards | `promotion_stats.py:102-157, 293-309` | `total == 0 -> 1.0`, exact `Fraction` (overflow-safe), `phi_den > 0` guard, `max(0.0, ...)` before `sqrt`. |

---

## 3. Python Library, MPS & Hot-Loop Findings (`SUB-LIB-AUDIT`)

| Severity | Item | Location (`file:line`) | Detail & Fix Direction |
|---|---|---|---|
| **`[P1-NumericalRisk]`** | `AdamW(fused=True)` on MPS dtype constraint | `ppo_trainer.py:447-453, 569, 4639-4643` | MPS fused `AdamW` Metal kernels support **`float32` / `float16` only** (no `bfloat16`/`float64`; raises runtime error). Guard `fused` so it is enabled only when all trainable params are `float32`/`float16`. |
| **`[P2-LibOpt]`** | `Categorical` without `validate_args=False` | `policy_math.py:991, 2389` | Subset sampling pays validation overhead per step; consider `validate_args=False` or direct `F.log_softmax` + `torch.multinomial`. |
| **`[P2-LibOpt]`** | Host sync `.item()` in CPU-only PMA branch | `token_model.py:1633` | GPU/MPS path already avoids host sync via `torch.where`; CPU-only low impact. |
| **`[P2-LibOpt]`** | Unconsolidated `.item()` syncs in V41 block-utilization stats | `ppo_trainer.py:3562, 3566, 3572` | Once per update; could consolidate into one `torch.stack(...).cpu().tolist()`. |
| **`[P2-LibOpt]`** | Unfused D2H copies & extra `.astype(np.float32, copy=True)` | `native_collector.py:1048-1083` | Minor per-step copy overhead on non-fused path. |
| **`[P2-LibOpt]`** | Weight-sync staging copy into `SharedMemory` | `shared_ring.py:118-136` | Batched D2H per dtype, then extra reshape copy into `shm.buf`. |
| **`[OK]`** | fp32 reductions & MPS-safe ops | `policy_math.py:1101-1102, 2513-2534`; `token_model.py:743-747, 2349, 2376-2382, 2923-2928`; `ppo_trainer.py:691, 718` | `enable_nested_tensor=False`, fp32 sparse subset/card-target/HL-Gauss, consolidated grad norm syncs, zero-sync `scatter_`/`scatter_add_`. |

---

## 4. Rust Game Math, Crates & PyO3 Findings (Deferred to Next Rust Cycle)

| Severity | Item | Location (`file:line`) | Detail & Backlog Note |
|---|---|---|---|
| **`[P1-NumericalRisk]`** | `loss_terminal_score_penalty` `inf / inf -> NaN` | `crates/balatro-infer/src/hybrid_env/reward.rs:103-112` | Guard `blind_required.is_finite() && chips_scored.is_finite()` before division (`f64::clamp(NaN, 0, 1)` returns `NaN`). |
| **`[P1-NumericalRisk]`** | Unchecked `f64::round() as i64/i32/u32` casts | `crates/balatro-core/src/extract.rs:319, 618, 666, 821-827, 886-891, 907-930` | Saturates safely (no UB) but silently masks `NaN`/`Inf`/`> i64::MAX` from Lua without diagnostic flag. |
| **`[P2-LibOpt]`** | `sample_stake` `u64 -> f64` rounding edge | `crates/balatro-infer/src/hybrid_env/single.rs:703` | Can round to `1.0` (`~5.5e-17`); use `(z >> 11) as f64 * (1.0 / (1u64 << 53) as f64)` matching `fdr.rs:427`. |
| **`[P2-LibOpt]`** | Eval telemetry SipHash & per-step `to_string()` | `crates/balatro-infer/src/eval_arena/metrics.rs:37, 189-205`; `slot.rs:72-73` | Switch to `rustc_hash::FxHashMap/FxHashSet` (already in `Cargo.lock`) and check `&str` before allocating. |
| **`[P2-LibOpt]`** | Small action-input `.to_vec()` before `py.detach` | `crates/balatro-py/src/vec_env.rs:180, 310-313, 865, 941`; `eval_arena.rs:236-240, 424-888` | Large output buffers already zero-copy; small action slices low priority. |
| **`[OK]`** | Clean `Cargo.lock`, `FxHasher`, `splitmix64`, `rules.rs` | `Cargo.lock` (0 duplicate versions); `fdr.rs:421-428`; `physics_probe.rs:8-64`; `rules.rs:55-89` | Zero duplicate crates; exact 53-bit `draw_unit` RNG (zero modulo bias); exact Lua `f64` interest/rental math. |
