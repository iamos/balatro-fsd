# TELEMETRY-INTEGRITY-AUDIT Report

- **Scope**: Read-only audit of live `artifacts/v42_readout_ab/` (`balance_gate` live 54 cycles, `direct_pool_replace` seg1–seg2) and completed `artifacts/v41_run/` (`main` seg1–seg8, `pilot` seg1–seg2, `pilot_combat_ent` seg1–seg2, `mps4_multideck`), cross-checked against logging/diagnostic code.
- **Files Audited**: 15 `.steering.jsonl` (1,448–1,453 rows), 14 `.summary.json` (1,400 cycles), 36 eval JSONs (26 with `strategic_diversity`, 36 with `repr_health`).
- **Safety**: Strictly read-only. Zero code edits, zero builds, zero GPU/MPS usage, zero interference with live `task-848`. Zero personal paths, usernames, hostnames, or IPs.

---

## 1. Required Metric Coverage Matrix (4 Domains)

Status tags: **`[존재]`** (implemented & populated), **`[부분]`** (partial / stdout-only / opt-in / missing split / sparse null), **`[누락]`** (not logged).

### 1.1 Hardware & Timing
| Metric | Status | Code Citation (`file:line`) | Populated in `v42` / `v41` Logs? | Notes |
|---|---|---|---|---|
| `rollout_s` (`collect_elapsed_s`) | `[존재]` | `ppo_trainer.py:7110, 7864` | Yes | Producer-side wall time, NOT learner stall time under `lag1`. |
| `env_step_s` | `[누락]` | — | No | Bundled inside `collect_elapsed_s`. |
| `inference_s` | `[누락]` | — | No | Only `latency_p50_ms`/`p95_ms`; no cumulative cycle `inference_s`. |
| `transfer_sync_s` | `[누락]` | — | No | SHM/MPS transfer & sync not instrumented separately. |
| `ppo_update_s` | `[누락]` | `ppo_trainer.py:5317` | No | Computed locally for overlap, not serialized. |
| `eval_s` | `[부분]` | `eval_token_transformer.py:646, 1750` | Eval JSON only | Not recorded inside segment training summary. |
| `ckpt_io_s` | `[누락]` | — | No | Absorbed into `3.46–3.77s` segment startup/save gap. |
| Pure training SPS (excl. Eval/IO) | `[부분]` | `ppo_trainer.py:7739-7740` | Partial (`throughput_steps_per_s`) | No explicit `pure_train_sps` key (`wall` vs `cyc` differs `~0.3–0.4%`). |
| MPS memory | `[부분]` | `ppo_trainer.py:7830-7859` | No (`cuda_peak_allocated_mb=null`) | Gated behind `BFSD_LOG_MEM_STATS=1` (stdout only). |
| `async_ring_wait_ratio` | `[누락]` | `ppo_trainer.py:7098-7133` | No | Only `overlap_saved_s` logged; blocking wait ratio missing. |

### 1.2 Training Dynamics
| Metric | Status | Code Citation (`file:line`) | Populated in `v42` / `v41` Logs? | Notes |
|---|---|---|---|---|
| `policy_loss` | `[존재]` | `ppo_trainer.py:2938, 3666` | Yes (1,400/1,400) | — |
| `value_loss` (public/privileged split) | `[부분]` | `ppo_trainer.py:2959-2965, 3667` | Total only | `vf_loss_priv` / `vf_loss_pub` summed; EV split IS logged. |
| Per-phase entropy (`combat`/`shop`/`pack`) | `[존재]` | `ppo_trainer.py:3039-3043, 3676-3683` | Yes | `combat_entropy` not separate (`macro_entropy` covers all phases). |
| `approx_kl` | `[존재]` | `ppo_trainer.py:424-431, 3692` | Yes | Overflow-safe `_safe_approx_kl_and_ratio_m1`. |
| `clip_frac` | `[존재]` | `ppo_trainer.py:3524, 3693` | Yes (1,400/1,400) | — |
| `explained_variance` | `[존재]` | `ppo_trainer.py:4876-4946` | Yes | `metrics_post` only on final cycle of each segment (14/1,400). |
| `grad_norm` (pre/post clip) | `[부분]` | `ppo_trainer.py:3365, 3509, 3631` | Pre-clip last minibatch only | Post-clip norm & epoch mean/max not logged. |
| Per-group `lr` / `wd` | `[부분]` | `ppo_trainer.py:552-589, 6031` | Scalar `cycles[].lr` only | Per-group values printed at startup stdout only. |
| `critic_warmup_updates_done` | `[부분]` | `ppo_trainer.py:2280, 2637, 3665` | Only `remaining` (`0` on all 1,400) | `done` count not serialized. |

### 1.3 Repr, Calib & Diversity
| Metric | Status | Code Citation (`file:line`) | Populated in `v42` / `v41` Logs? | Notes |
|---|---|---|---|---|
| `layer_e90(L0..L3)` | `[존재]` | `repr_health.py:789-800` | Yes (36/36 evals) | Eval-only (`probe_elapsed_s=0.17s`). |
| `final_cls`/`mean_pool`/`policy_head_in`/`value_head_in` `e90` | `[존재]` | `repr_health.py:766-786` | Yes (36/36 evals) | Plus `query_readout_e90`. |
| `blind_shop_cos` | `[존재]` | `repr_health.py:753-757` | Yes (36/36 evals) | — |
| `readout_branch_norms` | `[누락]` | `repr_health.py:2161-2186` | **No (0 callers)** | Helper exists, never invoked by eval or trainer. |
| `dormant_ratio` | `[존재]` | `repr_health.py:812-813` | Yes (36/36 evals) | — |
| `cfTV_nf` / `h3` | `[존재]` | `eval_token_transformer.py:1686, 1813` | Yes | v42 seg2: `nf=0.01264`, `h3=0.001092`. |
| `val_ece_pwin_g` | `[존재]` | `eval_token_transformer.py:1647, 1660, 1779`; `repr_health.py:977-978` | Yes (eval); **null** in PPO cycles | `ppo.pwin_calib_ece=null` on all 1,400 training cycles. |
| `strategic_diversity` | `[부분]` | `strategic_diversity.py:37-39, 200-247, 463-529` | 26/36 evals; `top1_hand_share` null in 22/26 | v42 seg1–2 populated (`Pair=67.06%`, `MONO_BUILD_WARN=False`); `unclassified_keys=1` (`c_base`). |

### 1.4 Multi-Deck, PLR & Safety
| Metric | Status | Code Citation (`file:line`) | Populated in `v42` / `v41` Logs? | Notes |
|---|---|---|---|---|
| `by_deck_stake` | `[누락]` | `ppo_trainer.py:302-313`; `segment_runner.py:937-939, 966` | 0/36 evals, 0/1,400 cycles | Single-deck `b_red` omits it. |
| PLR (`priority`/`staleness`/sampling ratio) | `[부분]` | `ppo_trainer.py:302-313` | `weighted_selection=False`, `default_priority=1.0` | No per-entry priority/staleness histogram. |
| FDR vs fresh episode split | `[부분]` | `ppo_trainer.py:2520-2541` | FDR counts only | `fresh_episodes`/`fresh_wins`/`fresh_win_rate` omitted. |
| `softlocks` / `refused` / `truncated` / `nan` / `inf` / `latency_p95_ms` | `[존재]` | `eval_token_transformer.py:234-237, 633-638, 1737-1742` | Yes (all safety faults = `0`) | — |

---

## 2. Data Pollution, Distortion & Dead-Metric Scan

### 2.1 Dead / Constant-Locked / Anomalous Fields
- **Always `null` (1,400/1,400 training cycles)**: `cuda_peak_allocated_mb`, `ppo.pwin_calib_ece` (`valid=0`), `rollout.mc_return_std`, `rollout.value_std_state`, `schedule.decay_start_progress`.
- **Partially `null`**: `metrics_post` / `cell_weighted_ev_post` (`1386/1400`, final cycle only), `winning_hands.top1_hand_share` (`22/26` pre-Stage2 evals), `won_runs_with_hand_telemetry` (`4/26`).
- **Always `0` / `0.0`**: `ppo.{exit_ce, exit_acc, exit_beta}`, `ppo.val_calib_loss`, `ppo.critic_warmup_updates_remaining`, `score_ratio_buckets.ge_1.0`, `truncated`, `upstream_panic_resets`, `refused_actions`, `subset_rollout.missing`, `fdr.discarded_truncated`, `pwin_full_episode.discarded_envs`.
- **Constant non-zero**: `fdr.default_priority=1.0`, `fdr.weighted_selection=False`, `consumables.unclassified_keys=1` (`c_base`).
- **Severe Anomaly (`[P0]`)**: `entity_token_v41_pilot_seg2.summary.json` cycle `900` recorded **`metrics_post.overall.kl_t1 = 87,221,059.25`**, `kl_t15 = 130,831,592.49` (vs `2.37–3.76` on other 12 segments) — stale/mismatched reference distribution in `metrics_post` KL logging.

### 2.2 Pollution / Denominator Distortion
- **FDR Hard-Replay Win-Rate Pollution (`-1.38%p` to `-6.69%p` downward bias)**:
  - `steering_final.win_rate_pct` mixes FDR hard-replay (`~33%` of episodes, `13.92–15.69%` win rate) with fresh episodes (`30.15–33.92%`).
  - `v41_main` seg8: overall `27.56%` vs fresh **`33.52%`** (`-5.96%p`); seg4 worst **`-6.69%p`**.
  - `v42_direct_pool_replace` seg1: overall `8.19%` vs fresh `9.57%` (`-1.38%p`); seg2: overall `13.73%` vs fresh `16.53%` (`-2.80%p`).
  - `p_win_calib_head` **is** protected (`pwin_calib_fdr_mask_enabled=True`).
- **Eval/Ckpt I/O Timing**: Eval runs in separate subprocess (zero leak into training `elapsed_s`). `elapsed_s - sum(cycle_elapsed_s)` is tightly `3.46–3.77s` (`~0.3–0.4%` gap).
- **Resume / Cumulative Integrity**: `steering_final.episodes_finished == sum(cycles[].rollout.episodes_completed)` matched **100%** across checked segments.

---

## 3. Mathematical Invariant Cross-Checks

| Invariant | Result | Exact Evidence |
|---|---|---|
| `sum(by_deck_stake.episodes) == total_episodes` | **N/A (omitted)** | Omitted on single-deck `b_red`; `sum(stake_telemetry.episodes) == rollout.episodes_completed` matched (`159==159`, `258==258`, `233==233`). |
| Consumables: `used <= picks <= offers` | **FAIL (281 violations)** | e.g. `c_death (792, 8, 32)`, `c_planet_x (0, 0, 1)`, `c_strength (106, 0, 3)` — generated/direct-use cards increment `used` without `picks`/`offers`. |
| Jokers: `picks <= offers` | **FAIL (7 violations)** | All 7 are `j_blackboard` on White-100 evals (e.g. `offers=20, picks=21`). |
| `D1-3 + D4-5 + D6-7 + A8_death + Win == 100%` | **PASS** | Eval **`36/36` exact**, steering **`1,453/1,453` exact**. |
| Sub-step timing sum ≈ total cycle time | **PARTIAL** | Segment wall gap `3.46–3.77s`; internal collector sub-timers not serialized. |
| Probabilities / ratios in `[0, 1]` (`*_pct` in `[0, 100]`) | **PASS** | `0` out-of-range values. |

---

## 4. Lightweight 10-Line Validator Spec (`telemetry_sanity_check`)

Runs in `< 1s` at segment/eval end on `.summary.json`, `.steering.jsonl`, and `eval_*.json` (pure stdlib, zero GPU/MPS):
1. **Schema & Finite Gate**: Zero `NaN`/`Inf` in numeric leaves; warn on `null` required metrics (`pwin_calib_ece`, MPS mem, `winning_hands.top1_hand_share`).
2. **Safety Zero Gate**: Assert `softlocks == 0`, `refused_actions == 0`, `truncated_games == 0`, `nan_count == 0`, `inf_count == 0`.
3. **Partition Sum Gate**: Assert `sum(death_ante_buckets) + wins == episodes` and `sum(stake_telemetry.episodes) == episodes_completed`.
4. **Multi-Deck Gate**: If `by_deck_stake` present, assert `sum(v.episodes) == games`; warn if absent on multi-deck runs.
5. **FDR Split Gate**: Assert `0 <= fdr_episodes_completed <= episodes_completed`; compute/emit `fresh_win_rate_pct` and warn if `|combined - fresh| > 2.0%p`.
6. **Probability Bounds Gate**: Assert `*_rate/*_ece*/*_brier*/*_share/*_ratio/*_fraction ∈ [0, 1]` and `*_pct ∈ [0, 100]`.
7. **KL Spike Gate**: `WARN` if `metrics_post.overall.kl_t1 > 10.0` (catches `87.2M` anomaly).
8. **Timing Consistency Gate**: Assert `elapsed_s >= sum(cycle_elapsed_s)`, gap `<= 30.0s`, and `0 <= overlap_saved_s <= collect_elapsed_s`.
9. **Card Monotonicity Gate**: `INFO` for `consumable.used > picks` (generated/direct-use); `WARN` for `joker.picks > offers` (`j_blackboard`).
10. **Dead-Metric Diff Report**: Emit single-line JSON `{status, errors, warnings, dead_const_zero_keys, fdr_win_delta_pp}`; non-zero exit only on `errors`.
