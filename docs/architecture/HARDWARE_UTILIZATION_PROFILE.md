# Hardware Utilization Profile (`task-848`, Read-Only Live Snapshot)

> Strictly read-only observation of live `task-848` (`v42_readout_ab/balance_gate` seg1 on MPS). No signals, pauses, extra GPU workloads, code edits, or builds were executed. Zero personal paths, usernames, hostnames, or IPs.

## 1. Hardware & Toolchain Baseline

| Metric | Measured Value |
|---|---|
| Host SoC / CPU | Apple M5 Ultra, **30 cores** (**10 P-cores** / **20 E-cores**) |
| Cache Hierarchy | 128 B cache line; P-core L1I/L1D/L2 = 192 KB / 128 KB / 16 MB; E-core L1I/L1D/L2 = 128 KB / 64 KB / 8 MB |
| Unified Memory | **256 GB** (`274,877,906,944` bytes) |
| GPU | **64-core Apple M5 Ultra GPU** (Metal 4) |
| OS / Kernel | macOS `27.0.1` (`26A434`), Darwin `27.0.0` arm64 |
| Rust Toolchain | `rustc 1.101.0`, `cargo 1.101.0` |
| Python ML Stack | `torch 2.16.0`, `numpy 2.5.4` (checked without MPS init) |

---

## 2. Live CPU · Memory · MPS GPU Sampling (12 samples @ 2s = ~22s)

Active job flags: `n_envs=256`, `rollout_steps=32768`, `minibatch_size=4096`, `n_epochs=4`, `async_ring_buffer`, `async_prefetch_mode=lag1`, `public_baseline_source=collector`, `auto_hw`, `device=mps`, `torch_threads=2`, `amp_bf16`, `post_eval_interval=100`, `obs_version=v11_zero_drop_p2`.

| Metric | Mean | Min | p50 | p95 | Max | Notes |
|---|---:|---:|---:|---:|---:|---|
| Learner CPU (`train_token_ppo`, %) | 17.28 | 5.7 | 18.6 | 24.07 | 24.9 | Single-thread control + MPS dispatch |
| Producer CPU (`mp` child, %) | ~1,251.5 | ~1,154.2 | ~1,232.4 | ~1,341.2 | ~1,369.1 | Derived (`all - train`); ~**12.5 cores** avg of 30 |
| Total job CPU (`all_cpu_pct`, %) | 1,268.77 | 1,159.9 | 1,250.95 | 1,365.23 | 1,394.0 | **42.3% mean** of 3,000% (30 cores) |
| Learner RSS (MB) | 3,580.41 | 3,572.6 | 3,575.9 | 3,590.3 | 3,590.3 | Flat (+17.7 MB jitter across 22s) |
| Total tracked RSS (MB) | 8,110.88 | 8,103.0 | 8,106.3 | 8,120.9 | 8,120.9 | Learner (3.50 GB) + producer (2.16 GB) + drivers (0.37 GB) + 1 orphaned idle `mp` (`ppid=1`, `0.0%` CPU, `1.85 GB`) |
| GPU `Device Utilization %` | **91.67** | **14** | **99.0** | **99.0** | **99** | 11/12 samples at `97–99%`; 1 dip to `14%` (producer wait) |
| GPU `Renderer Utilization %` | 14.08 | 0 | 8.5 | 40.05 | 45 | Graphics queue metric; compute drives `Device Utilization %` |
| GPU `Tiler Utilization %` | 0 | 0 | 0.0 | 0.0 | 0 | Expected for compute-only MPS |
| GPU `In use system memory` (GB) | 23.78 | 21.79 | 23.90 | 24.25 | 24.27 | ~9.3% of 256 GB unified memory |
| System `vm_used` (GB, active+wired+comp) | 67.63 | 67.46 | 67.61 | 67.89 | 67.91 | ~26.4% of 256 GB; free+spec ~106 GB |
| Swap used (MB) | 873.56 | 873.56 | 873.56 | 873.56 | 873.56 | **Zero swap churn** (`swapins`/`swapouts` delta = `0`) |

---

## 3. Cycle Time Breakdown (`artifacts/v42_readout_ab/`)

| Run (Steering JSONL) | Cycles | `cyc_dt` mean / p50 / p95 (s) | SPS (`32768 / cyc_dt`) mean / p50 | `collect_elapsed_s` mean / p50 (s) | `overlap_saved_s` mean / p50 (s) | `cyc_dt - collect_elapsed_s` mean / p50 (s) | Lag dist |
|---|---:|---:|---:|---:|---:|---:|---|
| `balance_gate/seg1` (live) | 1501→1538 (`n=37`) | 10.64 / 10.59 / 11.12 | **3,083 / 3,094** | **10.54 / 10.51** | **8.58 / 8.84** | 0.08 / 0.05 | `lag0:1, lag1:37` |
| `direct_pool_replace/seg1` | 1501→1600 (`n=99`) | 10.25 / 10.22 / 11.25 | **3,340 / 3,206** | **10.14 / 10.14** | **8.52 / 8.84** | 0.09 / 0.04 | `lag0:1, lag1:99` |
| `direct_pool_replace/seg2` | 1601→1700 (`n=99`) | 10.49 / 10.43 / 11.94 | **3,335 / 3,142** | **10.41 / 10.40** | **8.41 / 8.83** | 0.06 / 0.04 | `lag0:1, lag1:99` |

**% Breakdown (steady-state `balance_gate/seg1` lag-1 cycle, ~10.59s wall time):**
- **Producer Rollout (critical path — Rust step + H2D + MPS infer + D2H/shm)**: **~99.5%** (`10.54s / 10.59s`)
- **Learner PPO Update + Weight Publish (overlapped behind producer)**: **`~8.84s`** (**83.5%** of cycle), fully hidden behind `collect_elapsed_s`
- **Non-overlapped Ring Wait / Finalize / Handoff / Logging**: **~0.5%** (`~0.05s` p50)
- **Learner Idle Wait on Producer**: `10.54s - 8.84s ≈` **`1.70s/cycle` (~16.1%)**
- Note: `--profile-collector` was OFF in `v42_readout_ab` runs, so internal collector sub-timers (`t_rust_step` vs `t_h2d_pack` vs `t_gpu_fwd` vs `t_card_targets` vs `t_d2h_shm`) are not yet decomposed.

---

## 4. Bottleneck Verdict & Idle Resource Diagnosis

- **Verdict: `[Producer/CPU-Rust-bound on the critical path]`** (secondary: learner MPS GPU runs near saturation at `99%` during its overlapped `8.84s` window, leaving a **`~1.7s/cycle` producer deficit**).
- **Producer / Consumer ratio**: `10.54s / 8.84s = 1.19×`. Because `lag1` hides the entire learner update, **100% of steady-state SPS gains come from shortening the `10.54s` producer critical path**.
- **CPU headroom**: Producer uses ~**12.5 / 30 physical cores** (`42.3%`). `src/balatro_fsd/training/hardware.py:87` hard-caps Apple Silicon at `min(20, max(ncpu - 10, 8)) = 20` threads, leaving 10 cores unbudgeted.
- **Memory headroom**: 23.8 GB GPU in-use, 67.6 GB system used, ~106 GB free / 256 GB total, zero swap churn.

---

## 5. Pure-System Optimization Levers (Top 3)

Zero RL-math or model-dynamics changes; respects `AGENTS.md` §7.1 rejected dead ends.

| # | Lever | Target `file:line` | Expected SPS Gain (%) | Difficulty | Risk | Rationale |
|---:|---|---|---:|---|---|---|
| 1 | **Unblock M5 Ultra `--auto-hw` Rayon thread cap (`20 -> 24–28` sweep post-run)** | `src/balatro_fsd/training/hardware.py:86-94` | **+5% to +12%** (caps ~16% when producer matches `8.84s`) | Low | Low | Leaves 10 of 30 cores unbudgeted while producer runs on the critical path at ~12.5 cores avg. |
| 2 | **Remove redundant per-step `np.ascontiguousarray` copies & fuse producer D2H syncs** | `src/balatro_fsd/training/native_collector.py:868-915, 959-964, 1024-1052` | **+2% to +6%** | Medium | Low | Cuts repeated per-step copies (`priv_buf`, `phys_summary_buf`, `at_bool`) and driver syncs inside `collect_elapsed_s`. |
| 3 | **1-cycle `--profile-collector` breakdown + optimize `write_state_dict_to_shared`** | `src/balatro_fsd/training/ppo_trainer.py:6831, 7290-7299`; `src/balatro_fsd/training/shared_ring.py:125-141` | **0% (diag) + 0.5–2%** | Low | Very Low | Exposes exact `t_rust_step` vs `t_h2d_pack` vs `t_gpu_fwd` vs `t_d2h_shm` shares; also reclaim orphaned idle `mp` worker (`1.85 GB` RSS). |
