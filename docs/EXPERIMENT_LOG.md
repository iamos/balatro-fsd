# Balatro FSD — 누적 실험 로그 (EXPERIMENT LOG)

> 기준 문서: [`MASTER_PLAN.md`](../MASTER_PLAN.md) (v1.1) | 핸드오프 JSON: 로컬 생성 `reports/handoff_latest.json`

## 1. Phase 1–2 초기 베이스라인 (White Stake / Red Deck, 500판 아레나)
- 평가 시드: Rust/BC/Laya `FSD_BENCH_0..499` / SB3 MaskablePPO `10000000..10000499` (`deterministic=True`, `max_steps=2000`)
- 전 모델 안정성: `softlocks = 0`, `refused_actions = 0`

| 순위 | 모델 / 트랙 | 학습 방식 & 규모 | Ante 8 승률 | 최대 Ante | 평균 Ante | 평균 돌파 블라인드 | 평균 에피소드 길이 | 추론 지연(ms) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **Hybrid v3 (Rust 솔버 + 휴리스틱)** | 무학습 (Bit-exact 솔버 + $25 이자/업그레이드) | **2.8% (14/500)** | 10 | **3.588** | **9.120** | 83.74 | 0.001 |
| 2 | PPO 25m-bigbatch (384,384, batch=8192) | 순수 PPO 25.0M 스텝 | 0.0% (0/500) | 6 | 2.150 | 4.718 | 68.36 | ~0.2 |
| 3 | PPO 25m-base (256,256, batch=4096) | 순수 PPO 25.0M 스텝 | 0.0% (0/500) | 6 | 2.118 | 4.664 | 65.19 | ~0.2 |
| 4 | PPO 25m-deep (512,512, ent=0.015) | 순수 PPO 25.0M 스텝 | 0.0% (0/500) | 6 | 2.116 | 4.654 | 75.97 | ~0.3 |
| 5 | PPO 25m-blind-heavy (256,256) | 순수 PPO 25.0M 스텝 | 0.0% (0/500) | 6 | 2.098 | 4.538 | 66.86 | ~0.2 |
| 6 | 19M Entity Transformer BC + Rust 솔버 | MPS BC 109.5k 스텝 (`val_acc 81.80%`) | 0.0% (0/500) | 7 | 1.952 | 3.856 | 35.15 | 7.41 |
| 7 | 4.8M Entity Transformer BC + Rust 솔버 | MPS BC 109.5k 스텝 (`val_acc 82.46%`) | 0.0% (0/500) | 7 | 1.814 | 3.388 | 30.50 | 6.94 |
| 8 | Laya + MLX LoRA + Rust 솔버 | MLX LoRA 12k 분기 (`val_acc 35.1%→90.25%`) | 0.0% (0/500) | 6 | 1.592 | 2.590 | 24.91 | 11.13 |
| 9 | Base Laya (zero-shot) + Rust 솔버 | 무학습 (`convaiinnovations/laya`) | 0.0% (0/500) | 6 | 1.478 | 2.288 | 22.15 | 11.05 |

## 2. Phase 3A 세대별 요약 (Dual-Gate: Fixed 500 + Blind 500)

| 세대 | 시각(KST) | 모델 / 트랙 | Fixed 500 승률 / 평균 Ante | Blind 500 승률 / 평균 Ante | 지연 p50 / p95 (ms) | Softlocks / Refused | 승격 | 종료 트리거 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Gen 1 | 2026-12-16T00:20:25+09:00 | laya_lora_gen1 (Laya+LoRA) | 0.4% (2) / 2.806 | 0.6% (3) / 2.950 | 13.08 / 18.92 | 0 / 0 | NO | none |
| Gen 1 | 2026-12-16T00:20:25+09:00 | bc_19m_gen1 (19M-ET-BC) | 0.2% (1) / 1.888 | 0.0% (0) / 1.876 | 3.90 / 4.71 | 0 / 0 | NO | none |
| Gen 2 | 2026-12-16T00:46:36+09:00 | laya_lora_gen2 (Laya+LoRA) | 0.0% (0) / 2.104 | 0.0% (0) / 2.144 | 19.45 / 25.27 | 0 / 0 | NO | plateau |
| Gen 2 | 2026-12-16T00:46:36+09:00 | bc_19m_gen2 (19M-ET-BC) | 0.2% (1) / 1.708 | 0.0% (0) / 1.898 | 4.50 / 5.92 | 0 / 0 | NO | plateau |
| Gen 3 | 2026-12-16T01:13:06+09:00 | hybrid_ppo_gen3 (Hybrid-Env-PPO) | 0.0% (0) / 3.552 | 1.0% (5) / 3.548 | 0.17 / 0.22 | 0 / 0 | NO | none |
| Gen 4 (5M) | 2026-12-16T01:22:30+09:00 | hybrid_ppo_5m (Hybrid-Env-PPO) | 0.4% (2) / 3.612 | 0.4% (2) / 3.510 | 0.17 / 0.22 | 0 / 0 | NO | none |
| Gen 8 | 2026-12-16T01:44:17+09:00 | hybrid_ppo_gen8 (Hybrid-Env-PPO) | 0.0% (0) / 3.644 | 1.6% (8) / 3.638 | 0.24 / 0.42 | 0 / 0 | NO | none |
| Gen 5 (10M) | 2026-12-16T01:48:15+09:00 | hybrid_ppo_10m (Hybrid-Env-PPO) | 0.6% (3) / 3.672 | 0.4% (2) / 3.692 | 0.28 / 0.46 | 0 / 0 | NO | none |
| Gen 9 | 2026-12-16T02:04:58+09:00 | hybrid_ppo_gen9 (Hybrid-Env-PPO) | 0.0% (0) / 2.732 | 0.2% (1) / 2.724 | 12.84 / 16.07 | 0 / 0 | NO | none |
| Gen 6 (15M) | 2026-12-16T02:16:23+09:00 | hybrid_ppo_15m (Hybrid-Env-PPO) | 0.6% (3) / 3.700 | 0.6% (3) / 3.652 | 0.21 / 0.28 | 0 / 0 | NO | none |
| Gen 10 | 2026-12-16T02:23:02+09:00 | hybrid_ppo_gen10 (Hybrid-Env-PPO) | 0.4% (2) / 3.776 | 0.6% (3) / 3.910 | 0.21 / 0.29 | 0 / 0 | NO | none |
| Gen 11 (5M) | 2026-12-16T02:54:38+09:00 | mlp_v2_macrov2_5m (Hybrid-Env-PPO (mlp_v2)) | 0.2% (1) / 3.058 | 0.2% (1) / 3.136 | 0.28 / 0.37 | 0 / 0 | NO | none |
| Gen 12 (10M) | 2026-12-16T03:08:58+09:00 | mlp_v2_macrov2_10m (Hybrid-Env-PPO (mlp_v2)) | 0.4% (2) / 3.188 | 0.2% (1) / 3.310 | 0.23 / 0.27 | 0 / 0 | YES | none |
| Gen 13 (15M) | 2026-12-16T03:22:45+09:00 | mlp_v2_macrov2_15m (Hybrid-Env-PPO (mlp_v2)) | 0.2% (1) / 3.418 | 0.8% (4) / 3.538 | 0.23 / 0.27 | 0 / 0 | NO | none |
| Gen 14 | 2026-12-16T11:08:56+09:00 | hybrid_ppo_gen14 (Hybrid-Env-PPO) | 0.6% (3) / 3.456 | 1.0% (5) / 3.512 | 0.23 / 0.27 | 0 / 0 | NO | none |
| Gen 15 (5M) | 2026-12-16T11:22:22+09:00 | mlp_v2_macrov2_5m (Hybrid-Env-PPO (mlp_v2)) | 1.0% (5) / 3.766 | 0.8% (4) / 3.706 | 0.23 / 0.28 | 0 / 0 | NO | none |
| Gen 16 | 2026-12-16T11:32:50+09:00 | hybrid_ppo_gen16 (Hybrid-Env-PPO) | 0.8% (4) / 3.336 | 0.2% (1) / 3.250 | 0.25 / 0.29 | 0 / 0 | NO | none |
| Gen 17 (5M) | 2026-12-16T11:46:44+09:00 | mlp_v2_macrov2_5m (Hybrid-Env-PPO (mlp_v2)) | 2.2% (11) / 3.742 | 1.0% (5) / 3.664 | 0.25 / 0.29 | 0 / 0 | NO | none |
| Gen 18 (10M) | 2026-12-16T12:01:02+09:00 | mlp_v2_macrov2_10m (Hybrid-Env-PPO (mlp_v2)) | 2.0% (10) / 3.948 | 2.4% (12) / 3.924 | 0.28 / 0.47 | 0 / 0 | NO | none |
| Gen 19 (15M) | 2026-12-16T12:15:12+09:00 | mlp_v2_macrov2_15m (Hybrid-Env-PPO (mlp_v2)) | 4.0% (20) / 4.186 | 1.0% (5) / 3.934 | 0.28 / 0.51 | 0 / 0 | NO | none |
| Gen 20 (20M) | 2026-12-16T12:30:40+09:00 | mlp_v2_macrov2_20m (Hybrid-Env-PPO (mlp_v2)) | 3.8% (19) / 4.304 | 3.6% (18) / 4.334 | 0.28 / 0.44 | 0 / 0 | YES | none |
| Gen 21 (25M) | 2026-12-16T12:45:29+09:00 | mlp_v2_macrov2_25m (Hybrid-Env-PPO (mlp_v2)) | 4.8% (24) / 4.308 | 3.0% (15) / 4.340 | 0.28 / 0.44 | 0 / 0 | NO | none |
| Gen 22 (30M) | 2026-12-16T13:00:21+09:00 | mlp_v2_macrov2_30m (Hybrid-Env-PPO (mlp_v2)) | 4.4% (22) / 4.434 | 2.4% (12) / 4.416 | 0.28 / 0.44 | 0 / 0 | NO | none |
| Gen 23 (35M) | 2026-12-16T13:15:14+09:00 | mlp_v2_macrov2_35m (Hybrid-Env-PPO (mlp_v2)) | 4.0% (20) / 4.414 | 3.6% (18) / 4.466 | 0.28 / 0.45 | 0 / 0 | NO | none |
| Gen 25 | 2026-12-16T13:19:24+09:00 | hybrid_ppo_gen25 (Hybrid-Env-PPO) | 5.0% (25) / 4.418 | 3.8% (19) / 4.504 | 0.28 / 0.44 | 0 / 0 | YES | none |
| Gen 26 (30M) | 2026-12-16T13:37:18+09:00 | mlp_v2_macrov2_30m (Hybrid-Env-PPO (mlp_v2)) | 6.0% (30) / 4.740 | 5.4% (27) / 4.782 | 0.29 / 0.45 | 0 / 0 | YES | none |
| Gen 28 (5M) | 2026-12-16T14:12:47+09:00 | mlp_v2_macrov2_5m (Hybrid-Env-PPO (mlp_v2)) | 0.4% (2) / 3.304 | 0.0% (0) / 3.322 | 0.30 / 0.50 | 0 / 0 | NO | none |
| Gen 29 (10M) | 2026-12-16T14:32:14+09:00 | mlp_v2_macrov2_10m (Hybrid-Env-PPO (mlp_v2)) | 0.6% (3) / 3.530 | 0.2% (1) / 3.390 | 0.30 / 0.48 | 0 / 0 | YES | none |
| Gen 31 (2M) | 2026-12-16T14:47:30+09:00 | mini_entity_macrov2_2m (Hybrid-Env-PPO (mini_entity)) | 0.6% (3) / 3.194 | 0.0% (0) / 3.176 | 1.51 / 2.00 | 0 / 0 | NO | none |
| Gen 30 (15M) | 2026-12-16T14:52:12+09:00 | mlp_v2_macrov2_15m (Hybrid-Env-PPO (mlp_v2)) | 0.4% (2) / 3.508 | 1.0% (5) / 3.656 | 0.30 / 0.49 | 0 / 0 | NO | none |
| Gen 32 (4M) | 2026-12-16T15:02:10+09:00 | mini_entity_macrov2_4m (Hybrid-Env-PPO (mini_entity)) | 0.0% (0) / 3.292 | 0.0% (0) / 3.434 | 1.45 / 1.90 | 0 / 0 | NO | none |
| Gen 37 (20M) | 2026-12-16T15:05:17+09:00 | mlp_v2_macrov2_20m (Hybrid-Env-PPO (mlp_v2)) | 0.8% (4) / 3.646 | 0.2% (1) / 3.670 | 0.30 / 0.52 | 0 / 0 | NO | none |
| Gen 33 (6M) | 2026-12-16T15:13:06+09:00 | mini_entity_macrov2_6m (Hybrid-Env-PPO (mini_entity)) | 0.4% (2) / 3.398 | 0.2% (1) / 3.504 | 1.50 / 1.94 | 0 / 0 | YES | none |
| Gen 38 (25M) | 2026-12-16T15:14:03+09:00 | mlp_v2_macrov2_25m (Hybrid-Env-PPO (mlp_v2)) | 0.6% (3) / 3.684 | 0.8% (4) / 3.778 | 0.31 / 0.53 | 0 / 0 | NO | none |
| Gen 39 (30M) | 2026-12-16T15:22:30+09:00 | mlp_v2_macrov2_30m (Hybrid-Env-PPO (mlp_v2)) | 0.4% (2) / 3.740 | 0.4% (2) / 3.712 | 0.31 / 0.52 | 0 / 0 | NO | none |
| Gen 34 (8M) | 2026-12-16T15:23:46+09:00 | mini_entity_macrov2_8m (Hybrid-Env-PPO (mini_entity)) | 0.4% (2) / 3.442 | 0.2% (1) / 3.446 | 1.44 / 1.90 | 0 / 0 | NO | none |
| Gen 40 (35M) | 2026-12-16T15:30:59+09:00 | mlp_v2_macrov2_35m (Hybrid-Env-PPO (mlp_v2)) | 0.8% (4) / 3.742 | 0.6% (3) / 3.830 | 0.31 / 0.52 | 0 / 0 | NO | none |
| Gen 35 (10M) | 2026-12-16T15:34:25+09:00 | mini_entity_macrov2_10m (Hybrid-Env-PPO (mini_entity)) | 0.2% (1) / 3.446 | 0.2% (1) / 3.484 | 1.45 / 1.90 | 0 / 0 | NO | none |
| Gen 41 (40M) | 2026-12-16T15:39:33+09:00 | mlp_v2_macrov2_40m (Hybrid-Env-PPO (mlp_v2)) | 0.6% (3) / 3.720 | 0.8% (4) / 3.852 | 0.31 / 0.51 | 0 / 0 | YES | none |
| Gen 36 (12M) | 2026-12-16T15:44:12+09:00 | mini_entity_macrov2_12m (Hybrid-Env-PPO (mini_entity)) | 0.2% (1) / 3.406 | 0.6% (3) / 3.484 | 1.15 / 1.79 | 0 / 0 | NO | none |
| Gen 47 (2M) | 2026-12-16T15:52:19+09:00 | mini_entity_macrov2_2m (Hybrid-Env-PPO (mini_entity)) | 0.4% (2) / 3.408 | 0.4% (2) / 3.398 | 5.10 / 5.92 | 0 / 0 | NO | none |
| Gen 42 (5M) | 2026-12-16T15:53:00+09:00 | mlp_v2_macrov2_5m (Hybrid-Env-PPO (mlp_v2)) | 0.6% (3) / 3.704 | 0.4% (2) / 3.722 | 0.81 / 1.27 | 0 / 0 | NO | none |
| Gen 58 (2M) | 2026-12-16T16:08:38+09:00 | mini_entity_macrov2_2m (Hybrid-Env-PPO (mini_entity)) | 0.4% (2) / 3.514 | 0.2% (1) / 3.600 | 4.56 / 5.23 | 0 / 0 | NO | none |
| Gen 53 (5M) | 2026-12-16T16:08:57+09:00 | mlp_v2_macrov2_5m (Hybrid-Env-PPO (mlp_v2)) | 0.0% (0) / 3.602 | 1.0% (5) / 3.658 | 0.81 / 1.31 | 0 / 0 | NO | none |
| Gen 59 (4M) | 2026-12-16T16:14:58+09:00 | mini_entity_macrov2_4m (Hybrid-Env-PPO (mini_entity)) | 0.2% (1) / 3.544 | 0.2% (1) / 3.604 | 4.55 / 5.29 | 0 / 0 | NO | none |
| Gen 54 (10M) | 2026-12-16T16:16:14+09:00 | mlp_v2_macrov2_10m (Hybrid-Env-PPO (mlp_v2)) | 0.6% (3) / 3.742 | 0.2% (1) / 3.750 | 0.81 / 1.31 | 0 / 0 | NO | none |
| Gen 60 (6M) | 2026-12-16T16:21:17+09:00 | mini_entity_macrov2_6m (Hybrid-Env-PPO (mini_entity)) | 0.4% (2) / 3.550 | 0.0% (0) / 3.572 | 4.57 / 5.36 | 0 / 0 | NO | none |
| Gen 55 (15M) | 2026-12-16T16:23:30+09:00 | mlp_v2_macrov2_15m (Hybrid-Env-PPO (mlp_v2)) | 0.0% (0) / 3.616 | 1.4% (7) / 3.692 | 0.83 / 1.17 | 0 / 0 | YES | none |
| Gen 61 (8M) | 2026-12-16T16:27:35+09:00 | mini_entity_macrov2_8m (Hybrid-Env-PPO (mini_entity)) | 0.4% (2) / 3.502 | 0.4% (2) / 3.612 | 4.47 / 5.28 | 0 / 0 | NO | none |
| Gen 56 (20M) | 2026-12-16T16:30:47+09:00 | mlp_v2_macrov2_20m (Hybrid-Env-PPO (mlp_v2)) | 0.4% (2) / 3.634 | 0.2% (1) / 3.684 | 0.81 / 1.29 | 0 / 0 | NO | none |
| Gen 62 (10M) | 2026-12-16T16:33:54+09:00 | mini_entity_macrov2_10m (Hybrid-Env-PPO (mini_entity)) | 0.0% (0) / 3.490 | 0.4% (2) / 3.676 | 4.59 / 5.48 | 0 / 0 | NO | none |
| Gen 57 (25M) | 2026-12-16T16:38:01+09:00 | mlp_v2_macrov2_25m (Hybrid-Env-PPO (mlp_v2)) | 0.8% (4) / 3.688 | 0.6% (3) / 3.718 | 0.83 / 1.16 | 0 / 0 | NO | none |
| Gen 63 (12M) | 2026-12-16T16:39:58+09:00 | mini_entity_macrov2_12m (Hybrid-Env-PPO (mini_entity)) | 0.6% (3) / 3.464 | 0.0% (0) / 3.598 | 3.33 / 3.67 | 0 / 0 | NO | none |
| Gen 64 (2M) | 2026-12-16T16:56:45+09:00 | entity_2l_macrov2_2m (Hybrid-Env-PPO (entity_2l)) | 0.0% (0) / 2.528 | 0.0% (0) / 2.500 | 8.68 / 10.09 | 0 / 0 | NO | none |
| Gen 70 (5M) | 2026-12-16T17:01:31+09:00 | mlp_v2_macrov2_5m (Hybrid-Env-PPO (mlp_v2)) | 2.8% (14) / 4.086 | 2.4% (12) / 4.112 | 1.15 / 1.50 | 0 / 0 | YES | none |
| Gen 65 (4M) | 2026-12-16T17:02:56+09:00 | entity_2l_macrov2_4m (Hybrid-Env-PPO (entity_2l)) | 0.0% (0) / 2.238 | 0.0% (0) / 2.314 | 8.59 / 9.99 | 0 / 0 | NO | none |
| Gen 71 (10M) | 2026-12-16T17:11:07+09:00 | mlp_v2_macrov2_10m (Hybrid-Env-PPO (mlp_v2)) | 3.2% (16) / 4.262 | 2.2% (11) / 4.140 | 1.18 / 1.92 | 0 / 0 | NO | none |
| Gen 75 (2M) | 2026-12-16T17:20:00+09:00 | entity_2l_macrov2_2m (Hybrid-Env-PPO (entity_2l)) | 0.0% (0) / 3.474 | 0.2% (1) / 3.450 | 8.62 / 10.34 | 0 / 0 | NO | none |
| Gen 72 (15M) | 2026-12-16T17:20:52+09:00 | mlp_v2_macrov2_15m (Hybrid-Env-PPO (mlp_v2)) | 2.0% (10) / 4.300 | 2.8% (14) / 4.198 | 1.19 / 1.82 | 0 / 0 | NO | none |
| Gen 76 (4M) | 2026-12-16T17:28:11+09:00 | entity_2l_macrov2_4m (Hybrid-Env-PPO (entity_2l)) | 0.0% (0) / 2.806 | 0.0% (0) / 2.938 | 8.46 / 9.90 | 0 / 0 | NO | none |
| Gen 73 (20M) | 2026-12-16T17:30:33+09:00 | mlp_v2_macrov2_20m (Hybrid-Env-PPO (mlp_v2)) | 3.0% (15) / 4.332 | 2.6% (13) / 4.274 | 1.19 / 1.85 | 0 / 0 | NO | none |
| Gen 77 (6M) | 2026-12-16T17:36:20+09:00 | entity_2l_macrov2_6m (Hybrid-Env-PPO (entity_2l)) | 0.0% (0) / 2.882 | 0.0% (0) / 2.978 | 8.41 / 10.19 | 0 / 0 | NO | none |
| Gen 74 (25M) | 2026-12-16T17:40:19+09:00 | mlp_v2_macrov2_25m (Hybrid-Env-PPO (mlp_v2)) | 4.2% (21) / 4.472 | 3.2% (16) / 4.316 | 1.19 / 1.68 | 0 / 0 | YES | none |
| Gen 79 (2M) | 2026-12-16T17:51:28+09:00 | entity_2l_macrov2_2m (Hybrid-Env-PPO (entity_2l)) | 0.0% (0) / 3.518 | 0.2% (1) / 3.644 | 6.57 / 6.77 | 0 / 0 | NO | none |
| Gen 80 (4M) | 2026-12-16T17:58:42+09:00 | entity_2l_macrov2_4m (Hybrid-Env-PPO (entity_2l)) | 0.0% (0) / 2.518 | 0.0% (0) / 2.662 | 8.16 / 9.82 | 0 / 0 | NO | none |
| Gen 81 (6M) | 2026-12-16T18:05:57+09:00 | entity_2l_macrov2_6m (Hybrid-Env-PPO (entity_2l)) | 0.0% (0) / 2.472 | 0.0% (0) / 2.690 | 6.56 / 6.76 | 0 / 0 | NO | none |
| Gen 82 (8M) | 2026-12-16T18:13:50+09:00 | entity_2l_macrov2_8m (Hybrid-Env-PPO (entity_2l)) | 0.0% (0) / 2.582 | 0.0% (0) / 2.678 | 8.63 / 10.26 | 0 / 0 | NO | none |
| Gen 75 (35M) | 2026-12-16T18:16:50+09:00 | mlp_v2_macrov2_35m (Hybrid-Env-PPO (mlp_v2)) | 5.6% (28) / 4.566 | 3.4% (17) / 4.488 | 0.84 / 1.48 | 0 / 0 | YES | none |
| Gen 76 (40M) | 2026-12-16T18:25:33+09:00 | mlp_v2_macrov2_40m (Hybrid-Env-PPO (mlp_v2)) | 5.2% (26) / 4.502 | 5.0% (25) / 4.610 | 0.73 / 0.80 | 0 / 0 | NO | none |
| Gen 77 (45M) | 2026-12-16T18:34:12+09:00 | mlp_v2_macrov2_45m (Hybrid-Env-PPO (mlp_v2)) | 5.0% (25) / 4.642 | 5.0% (25) / 4.508 | 0.73 / 0.79 | 0 / 0 | NO | none |
| Gen 78 (50M) | 2026-12-16T18:43:06+09:00 | mlp_v2_macrov2_50m (Hybrid-Env-PPO (mlp_v2)) | 6.2% (31) / 4.632 | 5.0% (25) / 4.560 | 0.74 / 0.83 | 0 / 0 | NO | none |
| Gen 83 (2M) | 2026-12-16T18:58:02+09:00 | entity_2l_mlp_critic_macrov2_2m (Hybrid-Env-PPO (entity_2l_mlp_critic)) | 11.8% (59) / 5.202 | 11.8% (59) / 5.424 | 8.28 / 9.85 | 0 / 0 | YES | none |
| Gen 79 (55M) | 2026-12-16T19:01:34+09:00 | mlp_v2_macrov2_55m (Hybrid-Env-PPO (mlp_v2)) | 8.8% (44) / 5.004 | 10.6% (53) / 5.116 | 0.74 / 0.80 | 0 / 0 | YES | none |
| Gen 80 (60M) | 2026-12-16T19:14:34+09:00 | mlp_v2_macrov2_60m (Hybrid-Env-PPO (mlp_v2)) | 11.0% (55) / 5.088 | 8.0% (40) / 5.082 | 1.04 / 1.11 | 0 / 0 | YES | none |
| Gen 81 (65M) | 2026-12-16T19:20:30+09:00 | mlp_v2_macrov2_65m (Hybrid-Env-PPO (mlp_v2)) | 17.2% (86) / 5.574 | 15.4% (77) / 5.356 | 1.04 / 1.11 | 0 / 0 | YES | none |
| Gen 82 (70M) | 2026-12-16T19:26:24+09:00 | mlp_v2_macrov2_70m (Hybrid-Env-PPO (mlp_v2)) | 20.0% (100) / 5.722 | 20.0% (100) / 5.818 | 1.05 / 1.14 | 0 / 0 | YES | none |
| Gen 83 (75M) | 2026-12-16T19:32:23+09:00 | mlp_v2_macrov2_75m (Hybrid-Env-PPO (mlp_v2)) | 22.4% (112) / 5.816 | 21.8% (109) / 5.898 | 1.04 / 1.11 | 0 / 0 | YES | none |
| Gen 84 (80M) | 2026-12-16T19:38:43+09:00 | mlp_v2_macrov2_80m (Hybrid-Env-PPO (mlp_v2)) | 27.4% (137) / 6.060 | 25.2% (126) / 5.912 | 1.06 / 1.21 | 0 / 0 | YES | none |
| Gen 85 (85M) | 2026-12-16T19:45:03+09:00 | mlp_v2_macrov2_85m (Hybrid-Env-PPO (mlp_v2)) | 28.6% (143) / 6.218 | 28.6% (143) / 6.102 | 1.11 / 1.24 | 0 / 0 | YES | none |

## 3. 세대별 실패 분석 (자동 누적)
<!-- HANDOFF_ANALYSIS_START -->

### Gen 85 (85M) — mlp_v2_macrov2_85m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `28.6%` (평균 Ante `6.218`, vs champion `+1.20%p`) | Blind `28.6%` (평균 Ante `6.102` (p50/p90/p99=6/9/10), vs champion `+3.40%p`)
- **실패 분포**: 최다 탈락 `ante_7` (93회), 주요 패인 보스 `The Wall(31), The Mouth(30), The Water(22)`, 상점 퇴장 평균 `$16.5` ($25 캡 `22.5%`, Crafter `75.5%`)
- **전술 요약**: 1방 클리어 미스 `0.39%`, 0점 디스카드 낭비 `34.00%`, 사망 시 미사용 소모품 `0.02` | Dual-Gate Fixed=28.6% (Ante 6.218), Blind=28.6% (Ante 6.102) | Ante p50/p90/p99=6/9/10; promoted=True.


### Gen 84 (80M) — mlp_v2_macrov2_80m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `27.4%` (평균 Ante `6.060`, vs champion `+5.00%p`) | Blind `25.2%` (평균 Ante `5.912` (p50/p90/p99=6/9/10), vs champion `+3.40%p`)
- **실패 분포**: 최다 탈락 `ante_6` (88회), 주요 패인 보스 `The Wall(32), The Mouth(30), The Needle(24)`, 상점 퇴장 평균 `$17.8` ($25 캡 `28.0%`, Crafter `77.0%`)
- **전술 요약**: 1방 클리어 미스 `0.02%`, 0점 디스카드 낭비 `34.39%`, 사망 시 미사용 소모품 `0.01` | Dual-Gate Fixed=27.4% (Ante 6.06), Blind=25.2% (Ante 5.912) | Ante p50/p90/p99=6/9/10; promoted=True.


### Gen 83 (75M) — mlp_v2_macrov2_75m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `22.4%` (평균 Ante `5.816`, vs champion `+2.40%p`) | Blind `21.8%` (평균 Ante `5.898` (p50/p90/p99=6/9/10), vs champion `+1.80%p`)
- **실패 분포**: 최다 탈락 `ante_5` (101회), 주요 패인 보스 `The Wall(46), The Needle(29), The Water(23)`, 상점 퇴장 평균 `$18.5` ($25 캡 `29.5%`, Crafter `76.8%`)
- **전술 요약**: 1방 클리어 미스 `0.40%`, 0점 디스카드 낭비 `33.70%`, 사망 시 미사용 소모품 `0.02` | Dual-Gate Fixed=22.4% (Ante 5.816), Blind=21.8% (Ante 5.898) | Ante p50/p90/p99=6/9/10; promoted=True.


### Gen 82 (70M) — mlp_v2_macrov2_70m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `20.0%` (평균 Ante `5.722`, vs champion `+2.80%p`) | Blind `20.0%` (평균 Ante `5.818` (p50/p90/p99=6/9/10), vs champion `+4.60%p`)
- **실패 분포**: 최다 탈락 `ante_6` (105회), 주요 패인 보스 `The Wall(41), The Needle(28), The Mouth(25)`, 상점 퇴장 평균 `$15.5` ($25 캡 `22.7%`, Crafter `75.9%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `30.77%`, 사망 시 미사용 소모품 `0.02` | Dual-Gate Fixed=20.0% (Ante 5.722), Blind=20.0% (Ante 5.818) | Ante p50/p90/p99=6/9/10; promoted=True.


### Gen 81 (65M) — mlp_v2_macrov2_65m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `17.2%` (평균 Ante `5.574`, vs champion `+6.20%p`) | Blind `15.4%` (평균 Ante `5.356` (p50/p90/p99=5/8/10), vs champion `+7.40%p`)
- **실패 분포**: 최다 탈락 `ante_5` (126회), 주요 패인 보스 `The Mouth(26), The Needle(26), The Wall(23)`, 상점 퇴장 평균 `$17.3` ($25 캡 `29.0%`, Crafter `70.6%`)
- **전술 요약**: 1방 클리어 미스 `0.05%`, 0점 디스카드 낭비 `30.04%`, 사망 시 미사용 소모품 `0.02` | Dual-Gate Fixed=17.2% (Ante 5.574), Blind=15.4% (Ante 5.356) | Ante p50/p90/p99=5/8/10; promoted=True.


### Gen 80 (60M) — mlp_v2_macrov2_60m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `11.0%` (평균 Ante `5.088`, vs champion `+8.20%p`) | Blind `8.0%` (평균 Ante `5.082` (p50/p90/p99=5/7/10), vs champion `+6.60%p`)
- **실패 분포**: 최다 탈락 `ante_5` (132회), 주요 패인 보스 `The Wall(41), The Mouth(33), The Water(22)`, 상점 퇴장 평균 `$15.9` ($25 캡 `24.6%`, Crafter `64.1%`)
- **전술 요약**: 1방 클리어 미스 `0.01%`, 0점 디스카드 낭비 `29.23%`, 사망 시 미사용 소모품 `0.03` | Dual-Gate Fixed=11.0% (Ante 5.088), Blind=8.0% (Ante 5.082) | Ante p50/p90/p99=5/7/10; promoted=True.


### Gen 79 (55M) — mlp_v2_macrov2_55m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `8.8%` (평균 Ante `5.004`, vs champion `+6.00%p`) | Blind `10.6%` (평균 Ante `5.116` (p50/p90/p99=5/8/10), vs champion `+9.20%p`)
- **실패 분포**: 최다 탈락 `ante_5` (119회), 주요 패인 보스 `The Wall(36), The Mouth(30), The Needle(21)`, 상점 퇴장 평균 `$15.0` ($25 캡 `21.1%`, Crafter `63.7%`)
- **전술 요약**: 1방 클리어 미스 `0.03%`, 0점 디스카드 낭비 `28.43%`, 사망 시 미사용 소모품 `0.05` | Dual-Gate Fixed=8.8% (Ante 5.004), Blind=10.6% (Ante 5.116) | Ante p50/p90/p99=5/8/10; promoted=True.


### Gen 83 (2M) — entity_2l_mlp_critic_macrov2_2m (Hybrid-Env-PPO (entity_2l_mlp_critic))
- **Dual-Gate**: Fixed `11.8%` (평균 Ante `5.202`, vs champion `+9.00%p`) | Blind `11.8%` (평균 Ante `5.424` (p50/p90/p99=5/8/9), vs champion `+10.00%p`)
- **실패 분포**: 최다 탈락 `ante_5` (137회), 주요 패인 보스 `The Wall(35), The Water(30), The Mouth(29)`, 상점 퇴장 평균 `$20.8` ($25 캡 `31.5%`, Crafter `73.5%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `30.84%`, 사망 시 미사용 소모품 `0.09` | Dual-Gate Fixed=11.8% (Ante 5.202), Blind=11.8% (Ante 5.424) | Ante p50/p90/p99=5/8/9; promoted=True.


### Gen 78 (50M) — mlp_v2_macrov2_50m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `6.2%` (평균 Ante `4.632`, vs champion `+1.00%p`) | Blind `5.0%` (평균 Ante `4.560` (p50/p90/p99=5/7/10), vs champion `+0.00%p`)
- **실패 분포**: 최다 탈락 `ante_5` (123회), 주요 패인 보스 `The Wall(33), The Needle(29), The Water(23)`, 상점 퇴장 평균 `$16.4` ($25 캡 `22.4%`, Crafter `58.7%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `30.17%`, 사망 시 미사용 소모품 `0.05` | Dual-Gate Fixed=6.2% (Ante 4.632), Blind=5.0% (Ante 4.56) | Ante p50/p90/p99=5/7/10; promoted=False.


### Gen 77 (45M) — mlp_v2_macrov2_45m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `5.0%` (평균 Ante `4.642`, vs champion `-0.20%p`) | Blind `5.0%` (평균 Ante `4.508` (p50/p90/p99=5/7/10), vs champion `+0.00%p`)
- **실패 분포**: 최다 탈락 `ante_5` (128회), 주요 패인 보스 `The Wall(33), The Mouth(24), The Water(21)`, 상점 퇴장 평균 `$16.6` ($25 캡 `21.7%`, Crafter `56.7%`)
- **전술 요약**: 1방 클리어 미스 `0.02%`, 0점 디스카드 낭비 `28.65%`, 사망 시 미사용 소모품 `0.11` | Dual-Gate Fixed=5.0% (Ante 4.642), Blind=5.0% (Ante 4.508) | Ante p50/p90/p99=5/7/10; promoted=False.


### Gen 76 (40M) — mlp_v2_macrov2_40m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `5.2%` (평균 Ante `4.502`, vs champion `-0.40%p`) | Blind `5.0%` (평균 Ante `4.610` (p50/p90/p99=5/7/9), vs champion `+1.60%p`)
- **실패 분포**: 최다 탈락 `ante_5` (148회), 주요 패인 보스 `The Mouth(34), The Needle(27), The Wall(23)`, 상점 퇴장 평균 `$19.4` ($25 캡 `28.5%`, Crafter `59.4%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `29.97%`, 사망 시 미사용 소모품 `0.23` | Dual-Gate Fixed=5.2% (Ante 4.502), Blind=5.0% (Ante 4.61) | Ante p50/p90/p99=5/7/9; promoted=False.


### Gen 75 (35M) — mlp_v2_macrov2_35m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `5.6%` (평균 Ante `4.566`, vs champion `+2.80%p`) | Blind `3.4%` (평균 Ante `4.488` (p50/p90/p99=5/6/9), vs champion `+1.80%p`)
- **실패 분포**: 최다 탈락 `ante_5` (148회), 주요 패인 보스 `The Wall(29), The Water(24), The Flint(23)`, 상점 퇴장 평균 `$15.9` ($25 캡 `19.9%`, Crafter `55.5%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `30.14%`, 사망 시 미사용 소모품 `0.22` | Dual-Gate Fixed=5.6% (Ante 4.566), Blind=3.4% (Ante 4.488) | Ante p50/p90/p99=5/6/9; promoted=True.


### Gen 82 (8M) — entity_2l_macrov2_8m (Hybrid-Env-PPO (entity_2l))
- **Dual-Gate**: Fixed `0.0%` (평균 Ante `2.582`, vs champion `+0.00%p`) | Blind `0.0%` (평균 Ante `2.678` (p50/p90/p99=2/4/5), vs champion `-0.20%p`)
- **실패 분포**: 최다 탈락 `ante_2` (205회), 주요 패인 보스 `The Mouth(12), The Manacle(11), The Wall(11)`, 상점 퇴장 평균 `$7.6` ($25 캡 `3.0%`, Crafter `10.3%`)
- **전술 요약**: 1방 클리어 미스 `10.40%`, 0점 디스카드 낭비 `40.63%`, 사망 시 미사용 소모품 `0.46` | Dual-Gate Fixed=0.0% (Ante 2.582), Blind=0.0% (Ante 2.678) | Ante p50/p90/p99=2/4/5; promoted=False.


### Gen 81 (6M) — entity_2l_macrov2_6m (Hybrid-Env-PPO (entity_2l))
- **Dual-Gate**: Fixed `0.0%` (평균 Ante `2.472`, vs champion `+0.00%p`) | Blind `0.0%` (평균 Ante `2.690` (p50/p90/p99=3/4/5), vs champion `-0.20%p`)
- **실패 분포**: 최다 탈락 `ante_2` (189회), 주요 패인 보스 `The Mouth(13), The Head(12), The Wall(11)`, 상점 퇴장 평균 `$7.2` ($25 캡 `2.4%`, Crafter `10.3%`)
- **전술 요약**: 1방 클리어 미스 `9.63%`, 0점 디스카드 낭비 `42.64%`, 사망 시 미사용 소모품 `0.42` | Dual-Gate Fixed=0.0% (Ante 2.472), Blind=0.0% (Ante 2.69) | Ante p50/p90/p99=3/4/5; promoted=False.


### Gen 80 (4M) — entity_2l_macrov2_4m (Hybrid-Env-PPO (entity_2l))
- **Dual-Gate**: Fixed `0.0%` (평균 Ante `2.518`, vs champion `+0.00%p`) | Blind `0.0%` (평균 Ante `2.662` (p50/p90/p99=2/4/5), vs champion `-0.20%p`)
- **실패 분포**: 최다 탈락 `ante_2` (189회), 주요 패인 보스 `The Manacle(22), The Window(15), The Wall(14)`, 상점 퇴장 평균 `$7.0` ($25 캡 `2.2%`, Crafter `10.2%`)
- **전술 요약**: 1방 클리어 미스 `9.61%`, 0점 디스카드 낭비 `43.07%`, 사망 시 미사용 소모품 `0.46` | Dual-Gate Fixed=0.0% (Ante 2.518), Blind=0.0% (Ante 2.662) | Ante p50/p90/p99=2/4/5; promoted=False.


### Gen 79 (2M) — entity_2l_macrov2_2m (Hybrid-Env-PPO (entity_2l))
- **Dual-Gate**: Fixed `0.0%` (평균 Ante `3.518`, vs champion `-2.80%p`) | Blind `0.2%` (평균 Ante `3.644` (p50/p90/p99=4/5/6), vs champion `-1.20%p`)
- **실패 분포**: 최다 탈락 `ante_4` (175회), 주요 패인 보스 `The Mouth(27), The Wall(20), The Manacle(16)`, 상점 퇴장 평균 `$12.3` ($25 캡 `12.7%`, Crafter `36.0%`)
- **전술 요약**: 1방 클리어 미스 `0.02%`, 0점 디스카드 낭비 `33.48%`, 사망 시 미사용 소모품 `0.49` | Dual-Gate Fixed=0.0% (Ante 3.518), Blind=0.2% (Ante 3.644) | Ante p50/p90/p99=4/5/6; promoted=False.


### Gen 74 (25M) — mlp_v2_macrov2_25m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `4.2%` (평균 Ante `4.472`, vs champion `+1.20%p`) | Blind `3.2%` (평균 Ante `4.316`, vs champion `+0.60%p`)
- **실패 분포**: 최다 탈락 `ante_5` (136회), 주요 패인 보스 `The Water(28), The Wall(26), The Mouth(21)`, 상점 퇴장 평균 `$18.4` ($25 캡 `26.3%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `28.76%`, 사망 시 미사용 소모품 `0.44` | Dual-Gate Fixed=4.2% (Ante 4.472), Blind=3.2% (Ante 4.316); promoted=True.


### Gen 77 (6M) — entity_2l_macrov2_6m (Hybrid-Env-PPO (entity_2l))
- **Dual-Gate**: Fixed `0.0%` (평균 Ante `2.882`, vs champion `+0.00%p`) | Blind `0.0%` (평균 Ante `2.978`, vs champion `-0.20%p`)
- **실패 분포**: 최다 탈락 `ante_2` (158회), 주요 패인 보스 `The Mouth(20), The Manacle(18), The Needle(13)`, 상점 퇴장 평균 `$8.8` ($25 캡 `10.1%`)
- **전술 요약**: 1방 클리어 미스 `3.38%`, 0점 디스카드 낭비 `41.76%`, 사망 시 미사용 소모품 `0.70` | Dual-Gate Fixed=0.0% (Ante 2.882), Blind=0.0% (Ante 2.978); promoted=False.


### Gen 73 (20M) — mlp_v2_macrov2_20m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `3.0%` (평균 Ante `4.332`, vs champion `-0.20%p`) | Blind `2.6%` (평균 Ante `4.274`, vs champion `+0.40%p`)
- **실패 분포**: 최다 탈락 `ante_4` (131회), 주요 패인 보스 `The Mouth(23), The Wall(22), The Arm(18)`, 상점 퇴장 평균 `$18.1` ($25 캡 `24.8%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `28.62%`, 사망 시 미사용 소모품 `0.54` | Dual-Gate Fixed=3.0% (Ante 4.332), Blind=2.6% (Ante 4.274); promoted=False.


### Gen 76 (4M) — entity_2l_macrov2_4m (Hybrid-Env-PPO (entity_2l))
- **Dual-Gate**: Fixed `0.0%` (평균 Ante `2.806`, vs champion `+0.00%p`) | Blind `0.0%` (평균 Ante `2.938`, vs champion `-0.20%p`)
- **실패 분포**: 최다 탈락 `ante_2` (147회), 주요 패인 보스 `The Mouth(15), The Pillar(15), The Needle(14)`, 상점 퇴장 평균 `$9.8` ($25 캡 `12.9%`)
- **전술 요약**: 1방 클리어 미스 `4.62%`, 0점 디스카드 낭비 `42.60%`, 사망 시 미사용 소모품 `0.75` | Dual-Gate Fixed=0.0% (Ante 2.806), Blind=0.0% (Ante 2.938); promoted=False.


### Gen 72 (15M) — mlp_v2_macrov2_15m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `2.0%` (평균 Ante `4.300`, vs champion `-1.20%p`) | Blind `2.8%` (평균 Ante `4.198`, vs champion `+0.60%p`)
- **실패 분포**: 최다 탈락 `ante_5` (135회), 주요 패인 보스 `The Wall(30), The Mouth(23), The Water(22)`, 상점 퇴장 평균 `$16.2` ($25 캡 `21.0%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `30.13%`, 사망 시 미사용 소모품 `0.48` | Dual-Gate Fixed=2.0% (Ante 4.3), Blind=2.8% (Ante 4.198); promoted=False.


### Gen 75 (2M) — entity_2l_macrov2_2m (Hybrid-Env-PPO (entity_2l))
- **Dual-Gate**: Fixed `0.0%` (평균 Ante `3.474`, vs champion `-2.80%p`) | Blind `0.2%` (평균 Ante `3.450`, vs champion `-1.40%p`)
- **실패 분포**: 최다 탈락 `ante_4` (176회), 주요 패인 보스 `The Mouth(22), The Pillar(22), The Manacle(18)`, 상점 퇴장 평균 `$14.7` ($25 캡 `20.2%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `33.20%`, 사망 시 미사용 소모품 `0.71` | Dual-Gate Fixed=0.0% (Ante 3.474), Blind=0.2% (Ante 3.45); promoted=False.


### Gen 71 (10M) — mlp_v2_macrov2_10m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `3.2%` (평균 Ante `4.262`, vs champion `+0.40%p`) | Blind `2.2%` (평균 Ante `4.140`, vs champion `-0.20%p`)
- **실패 분포**: 최다 탈락 `ante_4` (136회), 주요 패인 보스 `The Mouth(30), The Wall(26), The Flint(18)`, 상점 퇴장 평균 `$16.4` ($25 캡 `21.7%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `30.76%`, 사망 시 미사용 소모품 `0.52` | Dual-Gate Fixed=3.2% (Ante 4.262), Blind=2.2% (Ante 4.14); promoted=False.


### Gen 65 (4M) — entity_2l_macrov2_4m (Hybrid-Env-PPO (entity_2l))
- **Dual-Gate**: Fixed `0.0%` (평균 Ante `2.238`, vs champion `+0.00%p`) | Blind `0.0%` (평균 Ante `2.314`, vs champion `+0.00%p`)
- **실패 분포**: 최다 탈락 `ante_2` (162회), 주요 패인 보스 `The Club(16), The Head(14), The Water(14)`, 상점 퇴장 평균 `$10.6` ($25 캡 `8.7%`)
- **전술 요약**: 1방 클리어 미스 `25.85%`, 0점 디스카드 낭비 `44.88%`, 사망 시 미사용 소모품 `0.27` | Dual-Gate Fixed=0.0% (Ante 2.238), Blind=0.0% (Ante 2.314); promoted=False.


### Gen 70 (5M) — mlp_v2_macrov2_5m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `2.8%` (평균 Ante `4.086`, vs champion `+0.00%p`) | Blind `2.4%` (평균 Ante `4.112`, vs champion `+0.80%p`)
- **실패 분포**: 최다 탈락 `ante_4` (122회), 주요 패인 보스 `The Mouth(27), The Wall(27), The Water(22)`, 상점 퇴장 평균 `$16.7` ($25 캡 `24.3%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `28.96%`, 사망 시 미사용 소모품 `0.43` | Dual-Gate Fixed=2.8% (Ante 4.086), Blind=2.4% (Ante 4.112); promoted=True.


### Gen 64 (2M) — entity_2l_macrov2_2m (Hybrid-Env-PPO (entity_2l))
- **Dual-Gate**: Fixed `0.0%` (평균 Ante `2.528`, vs champion `-2.80%p`) | Blind `0.0%` (평균 Ante `2.500`, vs champion `-0.20%p`)
- **실패 분포**: 최다 탈락 `ante_3` (275회), 주요 패인 보스 `The Mouth(14), The Club(12), The Manacle(10)`, 상점 퇴장 평균 `$9.0` ($25 캡 `4.3%`)
- **전술 요약**: 1방 클리어 미스 `3.68%`, 0점 디스카드 낭비 `35.18%`, 사망 시 미사용 소모품 `0.24` | Dual-Gate Fixed=0.0% (Ante 2.528), Blind=0.0% (Ante 2.5); promoted=False.


### Gen 63 (12M) — mini_entity_macrov2_12m (Hybrid-Env-PPO (mini_entity))
- **Dual-Gate**: Fixed `0.6%` (평균 Ante `3.464`, vs champion `+0.20%p`) | Blind `0.0%` (평균 Ante `3.598`, vs champion `-0.40%p`)
- **실패 분포**: 최다 탈락 `ante_4` (139회), 주요 패인 보스 `The Mouth(31), The Wall(31), The Eye(20)`, 상점 퇴장 평균 `$9.6` ($25 캡 `11.8%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `31.97%`, 사망 시 미사용 소모품 `0.10` | Dual-Gate Fixed=0.6% (Ante 3.464), Blind=0.0% (Ante 3.598); promoted=False.


### Gen 57 (25M) — mlp_v2_macrov2_25m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `0.8%` (평균 Ante `3.688`, vs champion `+0.80%p`) | Blind `0.6%` (평균 Ante `3.718`, vs champion `-0.80%p`)
- **실패 분포**: 최다 탈락 `ante_4` (165회), 주요 패인 보스 `The Wall(24), The Mouth(21), The Water(20)`, 상점 퇴장 평균 `$10.3` ($25 캡 `13.8%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `30.66%`, 사망 시 미사용 소모품 `0.18` | Dual-Gate Fixed=0.8% (Ante 3.688), Blind=0.6% (Ante 3.718); promoted=False.


### Gen 62 (10M) — mini_entity_macrov2_10m (Hybrid-Env-PPO (mini_entity))
- **Dual-Gate**: Fixed `0.0%` (평균 Ante `3.490`, vs champion `-0.40%p`) | Blind `0.4%` (평균 Ante `3.676`, vs champion `+0.00%p`)
- **실패 분포**: 최다 탈락 `ante_4` (152회), 주요 패인 보스 `The Wall(31), The Needle(25), The Mouth(23)`, 상점 퇴장 평균 `$9.3` ($25 캡 `12.1%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `31.06%`, 사망 시 미사용 소모품 `0.18` | Dual-Gate Fixed=0.0% (Ante 3.49), Blind=0.4% (Ante 3.676); promoted=False.


### Gen 56 (20M) — mlp_v2_macrov2_20m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `0.4%` (평균 Ante `3.634`, vs champion `+0.40%p`) | Blind `0.2%` (평균 Ante `3.684`, vs champion `-1.20%p`)
- **실패 분포**: 최다 탈락 `ante_4` (153회), 주요 패인 보스 `The Wall(25), The Mouth(21), The Flint(18)`, 상점 퇴장 평균 `$10.9` ($25 캡 `14.5%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `30.25%`, 사망 시 미사용 소모품 `0.12` | Dual-Gate Fixed=0.4% (Ante 3.634), Blind=0.2% (Ante 3.684); promoted=False.


### Gen 61 (8M) — mini_entity_macrov2_8m (Hybrid-Env-PPO (mini_entity))
- **Dual-Gate**: Fixed `0.4%` (평균 Ante `3.502`, vs champion `+0.00%p`) | Blind `0.4%` (평균 Ante `3.612`, vs champion `+0.20%p`)
- **실패 분포**: 최다 탈락 `ante_4` (174회), 주요 패인 보스 `The Wall(27), The Mouth(24), The Club(22)`, 상점 퇴장 평균 `$9.4` ($25 캡 `11.7%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `31.11%`, 사망 시 미사용 소모품 `0.27` | Dual-Gate Fixed=0.4% (Ante 3.502), Blind=0.4% (Ante 3.612); promoted=False.


### Gen 55 (15M) — mlp_v2_macrov2_15m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `0.0%` (평균 Ante `3.616`, vs champion `+0.00%p`) | Blind `1.4%` (평균 Ante `3.692`, vs champion `+0.40%p`)
- **실패 분포**: 최다 탈락 `ante_4` (170회), 주요 패인 보스 `The Mouth(31), The Water(27), The Wall(20)`, 상점 퇴장 평균 `$12.9` ($25 캡 `16.5%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `31.27%`, 사망 시 미사용 소모품 `0.13` | Dual-Gate Fixed=0.0% (Ante 3.616), Blind=1.4% (Ante 3.692); promoted=True.


### Gen 60 (6M) — mini_entity_macrov2_6m (Hybrid-Env-PPO (mini_entity))
- **Dual-Gate**: Fixed `0.4%` (평균 Ante `3.550`, vs champion `+0.00%p`) | Blind `0.0%` (평균 Ante `3.572`, vs champion `-0.20%p`)
- **실패 분포**: 최다 탈락 `ante_4` (153회), 주요 패인 보스 `The Wall(25), The Flint(22), The Mouth(21)`, 상점 퇴장 평균 `$9.7` ($25 캡 `11.2%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `31.25%`, 사망 시 미사용 소모품 `0.15` | Dual-Gate Fixed=0.4% (Ante 3.55), Blind=0.0% (Ante 3.572); promoted=False.


### Gen 54 (10M) — mlp_v2_macrov2_10m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `0.6%` (평균 Ante `3.742`, vs champion `+0.60%p`) | Blind `0.2%` (평균 Ante `3.750`, vs champion `-0.80%p`)
- **실패 분포**: 최다 탈락 `ante_4` (160회), 주요 패인 보스 `The Wall(27), The Water(26), The Manacle(20)`, 상점 퇴장 평균 `$10.2` ($25 캡 `13.8%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `28.87%`, 사망 시 미사용 소모품 `0.14` | Dual-Gate Fixed=0.6% (Ante 3.742), Blind=0.2% (Ante 3.75); promoted=False.


### Gen 59 (4M) — mini_entity_macrov2_4m (Hybrid-Env-PPO (mini_entity))
- **Dual-Gate**: Fixed `0.2%` (평균 Ante `3.544`, vs champion `-0.20%p`) | Blind `0.2%` (평균 Ante `3.604`, vs champion `+0.00%p`)
- **실패 분포**: 최다 탈락 `ante_4` (149회), 주요 패인 보스 `The Mouth(28), The Wall(22), The Water(19)`, 상점 퇴장 평균 `$8.9` ($25 캡 `11.6%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `31.17%`, 사망 시 미사용 소모품 `0.25` | Dual-Gate Fixed=0.2% (Ante 3.544), Blind=0.2% (Ante 3.604); promoted=False.


### Gen 53 (5M) — mlp_v2_macrov2_5m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `0.0%` (평균 Ante `3.602`, vs champion `-2.80%p`) | Blind `1.0%` (평균 Ante `3.658`, vs champion `-2.60%p`)
- **실패 분포**: 최다 탈락 `ante_4` (159회), 주요 패인 보스 `The Mouth(25), The Club(22), The Water(22)`, 상점 퇴장 평균 `$12.1` ($25 캡 `16.7%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `32.25%`, 사망 시 미사용 소모품 `0.23` | Dual-Gate Fixed=0.0% (Ante 3.602), Blind=1.0% (Ante 3.658); promoted=False.


### Gen 58 (2M) — mini_entity_macrov2_2m (Hybrid-Env-PPO (mini_entity))
- **Dual-Gate**: Fixed `0.4%` (평균 Ante `3.514`, vs champion `-2.40%p`) | Blind `0.2%` (평균 Ante `3.600`, vs champion `-1.20%p`)
- **실패 분포**: 최다 탈락 `ante_4` (161회), 주요 패인 보스 `The Wall(25), The Water(22), The Mouth(21)`, 상점 퇴장 평균 `$11.1` ($25 캡 `13.7%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `33.58%`, 사망 시 미사용 소모품 `0.42` | Dual-Gate Fixed=0.4% (Ante 3.514), Blind=0.2% (Ante 3.6); promoted=False.


### Gen 42 (5M) — mlp_v2_macrov2_5m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `0.6%` (평균 Ante `3.704`, vs champion `-2.20%p`) | Blind `0.4%` (평균 Ante `3.722`, vs champion `-1.00%p`)
- **실패 분포**: 최다 탈락 `ante_4` (152회), 주요 패인 보스 `The Wall(28), The Flint(26), The Water(22)`, 상점 퇴장 평균 `$8.4` ($25 캡 `10.2%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `30.53%`, 사망 시 미사용 소모품 `0.19` | Dual-Gate Fixed=0.6% (Ante 3.704), Blind=0.4% (Ante 3.722); promoted=False.


### Gen 47 (2M) — mini_entity_macrov2_2m (Hybrid-Env-PPO (mini_entity))
- **Dual-Gate**: Fixed `0.4%` (평균 Ante `3.408`, vs champion `-2.40%p`) | Blind `0.4%` (평균 Ante `3.398`, vs champion `-1.00%p`)
- **실패 분포**: 최다 탈락 `ante_4` (151회), 주요 패인 보스 `The Wall(26), The Mouth(21), The Pillar(18)`, 상점 퇴장 평균 `$5.4` ($25 캡 `7.1%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `34.81%`, 사망 시 미사용 소모품 `0.13` | Dual-Gate Fixed=0.4% (Ante 3.408), Blind=0.4% (Ante 3.398); promoted=False.


### Gen 36 (12M) — mini_entity_macrov2_12m (Hybrid-Env-PPO (mini_entity))
- **Dual-Gate**: Fixed `0.2%` (평균 Ante `3.406`, vs champion `-0.20%p`) | Blind `0.6%` (평균 Ante `3.484`, vs champion `+0.40%p`)
- **실패 분포**: 최다 탈락 `ante_4` (132회), 주요 패인 보스 `The Flint(23), The Manacle(17), The Wall(16)`, 상점 퇴장 평균 `$4.9` ($25 캡 `5.3%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `33.37%`, 사망 시 미사용 소모품 `0.06` | Dual-Gate Fixed=0.2% (Ante 3.406), Blind=0.6% (Ante 3.484); promoted=False.


### Gen 41 (40M) — mlp_v2_macrov2_40m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `0.6%` (평균 Ante `3.720`, vs champion `+0.00%p`) | Blind `0.8%` (평균 Ante `3.852`, vs champion `+0.00%p`)
- **실패 분포**: 최다 탈락 `ante_4` (162회), 주요 패인 보스 `The Wall(26), The Mouth(23), The Club(16)`, 상점 퇴장 평균 `$9.0` ($25 캡 `11.3%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `35.79%`, 사망 시 미사용 소모품 `0.12` | Dual-Gate Fixed=0.6% (Ante 3.72), Blind=0.8% (Ante 3.852); promoted=True.


### Gen 35 (10M) — mini_entity_macrov2_10m (Hybrid-Env-PPO (mini_entity))
- **Dual-Gate**: Fixed `0.2%` (평균 Ante `3.446`, vs champion `-0.20%p`) | Blind `0.2%` (평균 Ante `3.484`, vs champion `+0.00%p`)
- **실패 분포**: 최다 탈락 `ante_4` (140회), 주요 패인 보스 `The Wall(27), The Mouth(22), The Head(15)`, 상점 퇴장 평균 `$2.7` ($25 캡 `3.0%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `34.81%`, 사망 시 미사용 소모품 `0.08` | Dual-Gate Fixed=0.2% (Ante 3.446), Blind=0.2% (Ante 3.484); promoted=False.


### Gen 40 (35M) — mlp_v2_macrov2_35m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `0.8%` (평균 Ante `3.742`, vs champion `+0.20%p`) | Blind `0.6%` (평균 Ante `3.830`, vs champion `-0.20%p`)
- **실패 분포**: 최다 탈락 `ante_4` (170회), 주요 패인 보스 `The Wall(29), The Mouth(17), The Window(17)`, 상점 퇴장 평균 `$10.3` ($25 캡 `13.2%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `35.25%`, 사망 시 미사용 소모품 `0.09` | Dual-Gate Fixed=0.8% (Ante 3.742), Blind=0.6% (Ante 3.83); promoted=False.


### Gen 34 (8M) — mini_entity_macrov2_8m (Hybrid-Env-PPO (mini_entity))
- **Dual-Gate**: Fixed `0.4%` (평균 Ante `3.442`, vs champion `+0.00%p`) | Blind `0.2%` (평균 Ante `3.446`, vs champion `+0.00%p`)
- **실패 분포**: 최다 탈락 `ante_4` (123회), 주요 패인 보스 `The Manacle(19), The Flint(14), The Water(14)`, 상점 퇴장 평균 `$3.2` ($25 캡 `4.3%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `35.15%`, 사망 시 미사용 소모품 `0.07` | Dual-Gate Fixed=0.4% (Ante 3.442), Blind=0.2% (Ante 3.446); promoted=False.


### Gen 39 (30M) — mlp_v2_macrov2_30m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `0.4%` (평균 Ante `3.740`, vs champion `-0.20%p`) | Blind `0.4%` (평균 Ante `3.712`, vs champion `-0.40%p`)
- **실패 분포**: 최다 탈락 `ante_4` (158회), 주요 패인 보스 `The Mouth(21), The Wall(17), The Eye(12)`, 상점 퇴장 평균 `$10.6` ($25 캡 `14.7%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `36.26%`, 사망 시 미사용 소모품 `0.10` | Dual-Gate Fixed=0.4% (Ante 3.74), Blind=0.4% (Ante 3.712); promoted=False.


### Gen 38 (25M) — mlp_v2_macrov2_25m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `0.6%` (평균 Ante `3.684`, vs champion `-0.20%p`) | Blind `0.8%` (평균 Ante `3.778`, vs champion `+0.60%p`)
- **실패 분포**: 최다 탈락 `ante_4` (171회), 주요 패인 보스 `The Wall(25), The Mouth(20), The House(10)`, 상점 퇴장 평균 `$10.8` ($25 캡 `16.1%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `35.46%`, 사망 시 미사용 소모품 `0.10` | Dual-Gate Fixed=0.6% (Ante 3.684), Blind=0.8% (Ante 3.778); promoted=False.


### Gen 33 (6M) — mini_entity_macrov2_6m (Hybrid-Env-PPO (mini_entity))
- **Dual-Gate**: Fixed `0.4%` (평균 Ante `3.398`, vs champion `+0.40%p`) | Blind `0.2%` (평균 Ante `3.504`, vs champion `+0.20%p`)
- **실패 분포**: 최다 탈락 `ante_4` (136회), 주요 패인 보스 `The Wall(21), The Mouth(19), The Pillar(14)`, 상점 퇴장 평균 `$2.3` ($25 캡 `3.2%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `35.02%`, 사망 시 미사용 소모품 `0.07` | Dual-Gate Fixed=0.4% (Ante 3.398), Blind=0.2% (Ante 3.504); promoted=True.


### Gen 37 (20M) — mlp_v2_macrov2_20m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `0.8%` (평균 Ante `3.646`, vs champion `-2.00%p`) | Blind `0.2%` (평균 Ante `3.670`, vs champion `-1.80%p`)
- **실패 분포**: 최다 탈락 `ante_4` (143회), 주요 패인 보스 `The Wall(25), The Pillar(19), The Club(13)`, 상점 퇴장 평균 `$9.7` ($25 캡 `13.2%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `34.02%`, 사망 시 미사용 소모품 `0.09` | Dual-Gate Fixed=0.8% (Ante 3.646), Blind=0.2% (Ante 3.67); promoted=False.


### Gen 32 (4M) — mini_entity_macrov2_4m (Hybrid-Env-PPO (mini_entity))
- **Dual-Gate**: Fixed `0.0%` (평균 Ante `3.292`, vs champion `-2.80%p`) | Blind `0.0%` (평균 Ante `3.434`, vs champion `-2.80%p`)
- **실패 분포**: 최다 탈락 `ante_4` (143회), 주요 패인 보스 `The Pillar(16), The Goad(13), The Flint(12)`, 상점 퇴장 평균 `$4.4` ($25 캡 `4.9%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `37.09%`, 사망 시 미사용 소모품 `0.07` | Dual-Gate Fixed=0.0% (Ante 3.292), Blind=0.0% (Ante 3.434); promoted=False.


### Gen 30 (15M) — mlp_v2_macrov2_15m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `0.4%` (평균 Ante `3.508`, vs champion `-0.20%p`) | Blind `1.0%` (평균 Ante `3.656`, vs champion `+0.80%p`)
- **실패 분포**: 최다 탈락 `ante_4` (161회), 주요 패인 보스 `The Wall(37), The Water(26), The Mouth(17)`, 상점 퇴장 평균 `$9.8` ($25 캡 `13.7%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `35.27%`, 사망 시 미사용 소모품 `0.10` | Dual-Gate Fixed=0.4% (Ante 3.508), Blind=1.0% (Ante 3.656); promoted=False.


### Gen 31 (2M) — mini_entity_macrov2_2m (Hybrid-Env-PPO (mini_entity))
- **Dual-Gate**: Fixed `0.6%` (평균 Ante `3.194`, vs champion `-2.20%p`) | Blind `0.0%` (평균 Ante `3.176`, vs champion `-0.80%p`)
- **실패 분포**: 최다 탈락 `ante_4` (118회), 주요 패인 보스 `The Flint(17), The Mouth(16), The Pillar(16)`, 상점 퇴장 평균 `$3.9` ($25 캡 `5.3%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `36.88%`, 사망 시 미사용 소모품 `0.06` | Dual-Gate Fixed=0.6% (Ante 3.194), Blind=0.0% (Ante 3.176); promoted=False.


### Gen 29 (10M) — mlp_v2_macrov2_10m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `0.6%` (평균 Ante `3.530`, vs champion `+0.20%p`) | Blind `0.2%` (평균 Ante `3.390`, vs champion `+0.20%p`)
- **실패 분포**: 최다 탈락 `ante_4` (153회), 주요 패인 보스 `The Wall(22), The Mouth(19), The Flint(18)`, 상점 퇴장 평균 `$11.3` ($25 캡 `16.3%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `36.61%`, 사망 시 미사용 소모품 `0.06` | Dual-Gate Fixed=0.6% (Ante 3.53), Blind=0.2% (Ante 3.39); promoted=True.


### Gen 28 (5M) — mlp_v2_macrov2_5m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `0.4%` (평균 Ante `3.304`, vs champion `-2.40%p`) | Blind `0.0%` (평균 Ante `3.322`, vs champion `-1.00%p`)
- **실패 분포**: 최다 탈락 `ante_4` (150회), 주요 패인 보스 `The Head(20), The Mouth(16), The Wall(16)`, 상점 퇴장 평균 `$3.3` ($25 캡 `3.4%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `37.35%`, 사망 시 미사용 소모품 `0.08` | Dual-Gate Fixed=0.4% (Ante 3.304), Blind=0.0% (Ante 3.322); promoted=False.


### Gen 26 (30M) — mlp_v2_macrov2_30m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `6.0%` (평균 Ante `4.740`, vs champion `+3.20%p`) | Blind `5.4%` (평균 Ante `4.782`, vs champion `+4.40%p`)
- **실패 분포**: 최다 탈락 `ante_5` (124회), 주요 패인 보스 `The Wall(29), The Mouth(27), The Manacle(18)`, 상점 퇴장 평균 `$20.5` ($25 캡 `36.2%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `30.18%`, 사망 시 미사용 소모품 `0.10` | Dual-Gate Fixed=6.0% (Ante 4.74), Blind=5.4% (Ante 4.782); promoted=True.


### Gen 25 — hybrid_ppo_gen25 (Hybrid-Env-PPO)
- **Dual-Gate**: Fixed `5.0%` (평균 Ante `4.418`, vs champion `+2.20%p`) | Blind `3.8%` (평균 Ante `4.504`, vs champion `+1.80%p`)
- **실패 분포**: 최다 탈락 `ante_5` (151회), 주요 패인 보스 `The Wall(28), The Mouth(27), The Head(17)`, 상점 퇴장 평균 `$19.0` ($25 캡 `32.4%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `33.50%`, 사망 시 미사용 소모품 `0.04` | Dual-Gate Fixed=5.0% (Ante 4.418), Blind=3.8% (Ante 4.504); promoted=True.


### Gen 23 (35M) — mlp_v2_macrov2_35m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `4.0%` (평균 Ante `4.414`, vs champion `-0.80%p`) | Blind `3.6%` (평균 Ante `4.466`, vs champion `+0.60%p`)
- **실패 분포**: 최다 탈락 `ante_5` (142회), 주요 패인 보스 `The Needle(27), The Wall(25), The Mouth(21)`, 상점 퇴장 평균 `$17.1` ($25 캡 `27.2%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `33.72%`, 사망 시 미사용 소모품 `0.06` | Dual-Gate Fixed=4.0% (Ante 4.414), Blind=3.6% (Ante 4.466); promoted=False.


### Gen 22 (30M) — mlp_v2_macrov2_30m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `4.4%` (평균 Ante `4.434`, vs champion `-0.40%p`) | Blind `2.4%` (평균 Ante `4.416`, vs champion `-0.60%p`)
- **실패 분포**: 최다 탈락 `ante_5` (149회), 주요 패인 보스 `The Needle(28), The Mouth(26), The Wall(26)`, 상점 퇴장 평균 `$15.2` ($25 캡 `23.2%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `33.06%`, 사망 시 미사용 소모품 `0.10` | Dual-Gate Fixed=4.4% (Ante 4.434), Blind=2.4% (Ante 4.416); promoted=False.


### Gen 21 (25M) — mlp_v2_macrov2_25m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `4.8%` (평균 Ante `4.308`, vs champion `+1.00%p`) | Blind `3.0%` (평균 Ante `4.340`, vs champion `-0.60%p`)
- **실패 분포**: 최다 탈락 `ante_5` (134회), 주요 패인 보스 `The Mouth(28), The Wall(19), The Manacle(18)`, 상점 퇴장 평균 `$18.7` ($25 캡 `32.1%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `34.51%`, 사망 시 미사용 소모품 `0.06` | Dual-Gate Fixed=4.8% (Ante 4.308), Blind=3.0% (Ante 4.34); promoted=False.


### Gen 20 (20M) — mlp_v2_macrov2_20m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `3.8%` (평균 Ante `4.304`, vs champion `+1.00%p`) | Blind `3.6%` (평균 Ante `4.334`, vs champion `+2.00%p`)
- **실패 분포**: 최다 탈락 `ante_5` (121회), 주요 패인 보스 `The Mouth(22), The Wall(16), The Needle(15)`, 상점 퇴장 평균 `$16.3` ($25 캡 `24.3%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `34.64%`, 사망 시 미사용 소모품 `0.07` | Dual-Gate Fixed=3.8% (Ante 4.304), Blind=3.6% (Ante 4.334); promoted=True.


### Gen 19 (15M) — mlp_v2_macrov2_15m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `4.0%` (평균 Ante `4.186`, vs champion `+2.00%p`) | Blind `1.0%` (평균 Ante `3.934`, vs champion `-1.40%p`)
- **실패 분포**: 최다 탈락 `ante_5` (119회), 주요 패인 보스 `The Wall(32), The Needle(28), The Manacle(21)`, 상점 퇴장 평균 `$13.7` ($25 캡 `19.8%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `34.11%`, 사망 시 미사용 소모품 `0.11` | Dual-Gate Fixed=4.0% (Ante 4.186), Blind=1.0% (Ante 3.934); promoted=False.


### Gen 18 (10M) — mlp_v2_macrov2_10m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `2.0%` (평균 Ante `3.948`, vs champion `-0.20%p`) | Blind `2.4%` (평균 Ante `3.924`, vs champion `+1.40%p`)
- **실패 분포**: 최다 탈락 `ante_5` (118회), 주요 패인 보스 `The Mouth(23), The Wall(17), The Needle(12)`, 상점 퇴장 평균 `$13.8` ($25 캡 `18.2%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `35.10%`, 사망 시 미사용 소모품 `0.12` | Dual-Gate Fixed=2.0% (Ante 3.948), Blind=2.4% (Ante 3.924); promoted=False.


### Gen 17 (5M) — mlp_v2_macrov2_5m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `2.2%` (평균 Ante `3.742`, vs champion `-0.60%p`) | Blind `1.0%` (평균 Ante `3.664`, vs champion `-0.80%p`)
- **실패 분포**: 최다 탈락 `ante_4` (123회), 주요 패인 보스 `The Wall(18), The Pillar(13), The Flint(12)`, 상점 퇴장 평균 `$13.5` ($25 캡 `18.5%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `33.97%`, 사망 시 미사용 소모품 `0.10` | Dual-Gate Fixed=2.2% (Ante 3.742), Blind=1.0% (Ante 3.664); promoted=False.


### Gen 16 — hybrid_ppo_gen16 (Hybrid-Env-PPO)
- **Dual-Gate**: Fixed `0.8%` (평균 Ante `3.336`, vs champion `-2.00%p`) | Blind `0.2%` (평균 Ante `3.250`, vs champion `-1.00%p`)
- **실패 분포**: 최다 탈락 `ante_2` (139회), 주요 패인 보스 `The Needle(44), The Wall(13), The Manacle(12)`, 상점 퇴장 평균 `$20.7` ($25 캡 `37.1%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `29.31%`, 사망 시 미사용 소모품 `0.29` | Dual-Gate Fixed=0.8% (Ante 3.336), Blind=0.2% (Ante 3.25); promoted=False.


### Gen 15 (5M) — mlp_v2_macrov2_5m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `1.0%` (평균 Ante `3.766`, vs champion `-1.80%p`) | Blind `0.8%` (평균 Ante `3.706`, vs champion `-0.60%p`)
- **실패 분포**: 최다 탈락 `ante_4` (150회), 주요 패인 보스 `The Wall(32), The Club(15), The Needle(15)`, 상점 퇴장 평균 `$10.0` ($25 캡 `10.0%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `35.37%`, 사망 시 미사용 소모품 `0.08` | Dual-Gate Fixed=1.0% (Ante 3.766), Blind=0.8% (Ante 3.706); promoted=False.


### Gen 14 — hybrid_ppo_gen14 (Hybrid-Env-PPO)
- **Dual-Gate**: Fixed `0.6%` (평균 Ante `3.456`, vs champion `-2.20%p`) | Blind `1.0%` (평균 Ante `3.512`, vs champion `-1.00%p`)
- **실패 분포**: 최다 탈락 `ante_2` (122회), 주요 패인 보스 `The Needle(32), The Flint(27), The Mouth(27)`, 상점 퇴장 평균 `$19.9` ($25 캡 `43.0%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `30.72%`, 사망 시 미사용 소모품 `0.33` | Dual-Gate Fixed=0.6% (Ante 3.456), Blind=1.0% (Ante 3.512); promoted=False.


### Gen 13 (15M) — mlp_v2_macrov2_15m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `0.2%` (평균 Ante `3.418`, vs champion `-0.20%p`) | Blind `0.8%` (평균 Ante `3.538`, vs champion `+0.60%p`)
- **실패 분포**: 최다 탈락 `ante_4` (177회), 주요 패인 보스 `The Wall(17), The Needle(15), The Mouth(11)`, 상점 퇴장 평균 `$10.9` ($25 캡 `16.5%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `39.81%`, 사망 시 미사용 소모품 `0.07` | Dual-Gate Fixed=0.2% (Ante 3.418), Blind=0.8% (Ante 3.538); promoted=False.


### Gen 12 (10M) — mlp_v2_macrov2_10m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `0.4%` (평균 Ante `3.188`, vs champion `+0.20%p`) | Blind `0.2%` (평균 Ante `3.310`, vs champion `+0.00%p`)
- **실패 분포**: 최다 탈락 `ante_4` (167회), 주요 패인 보스 `The Flint(18), The Wall(14), The Window(13)`, 상점 퇴장 평균 `$5.5` ($25 캡 `7.1%`)
- **전술 요약**: 1방 클리어 미스 `0.02%`, 0점 디스카드 낭비 `40.40%`, 사망 시 미사용 소모품 `0.05` | Dual-Gate Fixed=0.4% (Ante 3.188), Blind=0.2% (Ante 3.31); promoted=True.


### Gen 11 (5M) — mlp_v2_macrov2_5m (Hybrid-Env-PPO (mlp_v2))
- **Dual-Gate**: Fixed `0.2%` (평균 Ante `3.058`, vs champion `-2.60%p`) | Blind `0.2%` (평균 Ante `3.136`, vs champion `-1.80%p`)
- **실패 분포**: 최다 탈락 `ante_4` (159회), 주요 패인 보스 `The Manacle(20), The Goad(19), The Wall(15)`, 상점 퇴장 평균 `$3.7` ($25 캡 `4.1%`)
- **전술 요약**: 1방 클리어 미스 `0.43%`, 0점 디스카드 낭비 `40.19%`, 사망 시 미사용 소모품 `0.08` | Dual-Gate Fixed=0.2% (Ante 3.058), Blind=0.2% (Ante 3.136); promoted=False.


### Gen 10 — hybrid_ppo_gen10 (Hybrid-Env-PPO)
- **Dual-Gate**: Fixed `0.4%` (평균 Ante `3.776`, vs champion `-2.40%p`) | Blind `0.6%` (평균 Ante `3.910`, vs champion `-0.80%p`)
- **실패 분포**: 최다 탈락 `ante_4` (167회), 주요 패인 보스 `The Wall(27), The Mouth(26), The Needle(19)`, 상점 퇴장 평균 `$8.2` ($25 캡 `5.9%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `27.84%`, 사망 시 미사용 소모품 `1.18` | Dual-Gate Fixed=0.4% (Ante 3.776), Blind=0.6% (Ante 3.91); promoted=False.


### Gen 6 (15M) — hybrid_ppo_15m (Hybrid-Env-PPO)
- **Dual-Gate**: Fixed `0.6%` (평균 Ante `3.700`, vs champion `-2.20%p`) | Blind `0.6%` (평균 Ante `3.652`, vs champion `-1.60%p`)
- **실패 분포**: 최다 탈락 `ante_4` (191회), 주요 패인 보스 `The Needle(41), The Wall(23), The Mouth(21)`, 상점 퇴장 평균 `$11.9` ($25 캡 `12.7%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `28.04%`, 사망 시 미사용 소모품 `0.86` | Dual-Gate Fixed=0.6% (Ante 3.7), Blind=0.6% (Ante 3.652); promoted=False.


### Gen 9 — hybrid_ppo_gen9 (Hybrid-Env-PPO)
- **Dual-Gate**: Fixed `0.0%` (평균 Ante `2.732`, vs champion `-2.80%p`) | Blind `0.2%` (평균 Ante `2.724`, vs champion `-1.80%p`)
- **실패 분포**: 최다 탈락 `ante_1` (162회), 주요 패인 보스 `The Wall(27), The Manacle(26), The Head(24)`, 상점 퇴장 평균 `$1.6` ($25 캡 `1.3%`)
- **전술 요약**: 1방 클리어 미스 `22.03%`, 0점 디스카드 낭비 `42.24%`, 사망 시 미사용 소모품 `1.30` | Dual-Gate Fixed=0.0% (Ante 2.732), Blind=0.2% (Ante 2.724); promoted=False.


### Gen 5 (10M) — hybrid_ppo_10m (Hybrid-Env-PPO)
- **Dual-Gate**: Fixed `0.6%` (평균 Ante `3.672`, vs champion `-2.20%p`) | Blind `0.4%` (평균 Ante `3.692`, vs champion `-0.60%p`)
- **실패 분포**: 최다 탈락 `ante_4` (178회), 주요 패인 보스 `The Needle(22), The Wall(16), The Eye(14)`, 상점 퇴장 평균 `$15.7` ($25 캡 `22.6%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `26.29%`, 사망 시 미사용 소모품 `0.95` | Dual-Gate Fixed=0.6% (Ante 3.672), Blind=0.4% (Ante 3.692); promoted=False.


### Gen 8 — hybrid_ppo_gen8 (Hybrid-Env-PPO)
- **Dual-Gate**: Fixed `0.0%` (평균 Ante `3.644`, vs champion `-2.80%p`) | Blind `1.6%` (평균 Ante `3.638`, vs champion `-0.60%p`)
- **실패 분포**: 최다 탈락 `ante_4` (171회), 주요 패인 보스 `The Wall(32), The Needle(17), The Flint(16)`, 상점 퇴장 평균 `$10.4` ($25 캡 `12.8%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `27.88%`, 사망 시 미사용 소모품 `1.60` | Dual-Gate Fixed=0.0% (Ante 3.644), Blind=1.6% (Ante 3.638); promoted=False.


### Gen 4 (5M) — hybrid_ppo_5m (Hybrid-Env-PPO)
- **Dual-Gate**: Fixed `0.4%` (평균 Ante `3.612`, vs champion `-2.40%p`) | Blind `0.4%` (평균 Ante `3.510`, vs champion `-1.20%p`)
- **실패 분포**: 최다 탈락 `ante_4` (191회), 주요 패인 보스 `The Needle(46), The Wall(25), The Mouth(21)`, 상점 퇴장 평균 `$11.4` ($25 캡 `12.2%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `27.24%`, 사망 시 미사용 소모품 `1.26` | Dual-Gate Fixed=0.4% (Ante 3.612), Blind=0.4% (Ante 3.51); promoted=False.


### Gen 3 — hybrid_ppo_gen3 (Hybrid-Env-PPO)
- **Dual-Gate**: Fixed `0.0%` (평균 Ante `3.552`, vs champion `-2.80%p`) | Blind `1.0%` (평균 Ante `3.548`, vs champion `-1.80%p`)
- **실패 분포**: 최다 탈락 `ante_4` (172회), 주요 패인 보스 `The Needle(39), The Wall(29), The Water(17)`, 상점 퇴장 평균 `$15.7` ($25 캡 `21.3%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `26.73%`, 사망 시 미사용 소모품 `1.13` | Dual-Gate Fixed=0.0% (Ante 3.552), Blind=1.0% (Ante 3.548); promoted=False.


### Gen 2 — bc_19m_gen2 (19M-ET-BC)
- **Dual-Gate**: Fixed `0.2%` (평균 Ante `1.708`, vs champion `-2.60%p`) | Blind `0.0%` (평균 Ante `1.898`, vs champion `-1.60%p`)
- **실패 분포**: 최다 탈락 `ante_1` (278회), 주요 패인 보스 `The Goad(14), The Club(13), The Needle(11)`, 상점 퇴장 평균 `$16.5` ($25 캡 `27.4%`)
- **전술 요약**: 1방 클리어 미스 `0.94%`, 0점 디스카드 낭비 `41.35%`, 사망 시 미사용 소모품 `0.20` | Dual-Gate Fixed=0.2% (Ante 1.708), Blind=0.0% (Ante 1.898); promoted=False.


### Gen 2 — laya_lora_gen2 (Laya+LoRA)
- **Dual-Gate**: Fixed `0.0%` (평균 Ante `2.104`, vs champion `-2.80%p`) | Blind `0.0%` (평균 Ante `2.144`, vs champion `-1.60%p`)
- **실패 분포**: 최다 탈락 `ante_1` (194회), 주요 패인 보스 `The Manacle(27), The Goad(21), The Pillar(11)`, 상점 퇴장 평균 `$21.8` ($25 캡 `29.2%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `33.82%`, 사망 시 미사용 소모품 `0.21` | Dual-Gate Fixed=0.0% (Ante 2.104), Blind=0.0% (Ante 2.144); promoted=False.


### Gen 1 — bc_19m_gen1 (19M-ET-BC)
- **Dual-Gate**: Fixed `0.2%` (평균 Ante `1.888`, vs champion `-2.60%p`) | Blind `0.0%` (평균 Ante `1.876`, vs champion `-1.00%p`)
- **실패 분포**: 최다 탈락 `ante_1` (286회), 주요 패인 보스 `The Manacle(25), The Pillar(16), The Goad(14)`, 상점 퇴장 평균 `$13.9` ($25 캡 `24.6%`)
- **전술 요약**: 1방 클리어 미스 `3.24%`, 0점 디스카드 낭비 `40.30%`, 사망 시 미사용 소모품 `0.26` | Dual-Gate Fixed=0.2% (Ante 1.888), Blind=0.0% (Ante 1.876); promoted=False.


### Gen 1 — laya_lora_gen1 (Laya+LoRA)
- **Dual-Gate**: Fixed `0.4%` (평균 Ante `2.806`, vs champion `-2.40%p`) | Blind `0.6%` (평균 Ante `2.950`, vs champion `-0.40%p`)
- **실패 분포**: 최다 탈락 `ante_1` (118회), 주요 패인 보스 `The Wall(27), The Manacle(26), The Needle(19)`, 상점 퇴장 평균 `$12.0` ($25 캡 `12.3%`)
- **전술 요약**: 1방 클리어 미스 `0.00%`, 0점 디스카드 낭비 `31.95%`, 사망 시 미사용 소모품 `0.61` | Dual-Gate Fixed=0.4% (Ante 2.806), Blind=0.6% (Ante 2.95); promoted=False.

## 3.5 Entity-Token 2L Transformer 트랙 (Phase 3D, `feat/entity-token-transformer`)

- **기준선**: BC `entity_token_2l_native_det_phase_multi.pt` — 1000+1000 **1042/2000 (52.1%)**; Fixed 513/1000 (평균 Ante 7.179), Blind 529/1000 (7.278). SLA: refused 0, truncated 0, `max_logit_diff 0.0`, p95 ~2.1ms.
- **P0 paired 진단**: 기존 pilot2 c3 개선은 통계적으로 유의하지 않음.
- **P1 critic detach**: 단독/6cycle 모두 기준선 미달(112/200, 111/200)로 기각, 옵션은 기본 off 유지.
- **P2 phase-macro teacher KL**: 500+500 screening 542/1000으로 유망했지만 1000+1000 paired는 1049/2000 (+0.35pp, `p=0.752`)로 유의차 없음 → 승격 보류(옵션은 커밋 유지).
- **P3 on-policy DAgger**: val KL 0.1222→0.1083 개선에도 500+500 530/1000으로 하락 → 기각, 추가 DAgger 반복 중단.
- **P4 value clipping / LR decay**: 단독·묶음 모두 기준선 미달로 기각(기본 off/1.0 유지).
- **병목 진단**: 최대 98k transitions, 단일 순차 env ~380 steps/s, `approx_kl 0.0008–0.002`, `clip_fraction 0.007–0.021` → 온라인 학습량/처리량 확장이 최우선.
- **확정 로드맵 (`Step 0 → Step 4`)**:
  - **Step 0**: 44-token schema(`hand=16, jokers=10, consumables=4, shop=8, pack=5` + global), `ENTITY_SLOTS == MAX_ENTITIES` 제거, truncation counter/로깅, 패딩 그래디언트 희석 방지 테스트, cache 재빌드 + BC 1회 재학습. 통과: truncation 0 + 1042/2000 비하락.
  - **Step 1**: Rust `balatro-core` token encoder 포팅(bit-exact parity), `NativeHybridVecEnv`/`RustHybridVecEnv`/`NativeEvalArena` token + `obs_v4` 동시 zero-copy 버퍼/병렬 collector. 통과: parity/결정성 + `5k–15k steps/s`.
  - **Step 2**: `1M → 5M → 10M` transitions 장기 online PPO curve, `approx_kl 0.008–0.015`, teacher KL 감쇠 후 개선. 평가 3단 게이트(500+500 추세 → 1000+1000 paired McNemar p<0.05 양쪽 비하락 → 별도 sealed holdout).
  - **Step 3**: main `entity_2l_mlp_critic_pbt_champion.zip`(Fixed 65.0% / Blind 63.0%) teacher, `vf_features_extractor` 명시 경로 + value `max_abs_diff < 1e-5` 패리티 테스트, 1회성 BC warmstart 후 즉시 online PPO.
  - **Step 4**: 65% 벽/EV 붕괴 시에만 조건부 아키텍처 변경 검토(2L/d_model=256/nhead=4 기준선 유지).
- **Step 0 완료 (44-token BC remap warmstart)**:
  - 기존 29-token BC 체크포인트를 slot 확장 schema로 이식(`pos_embeddings` 기존 slot 보존 + 신규 overflow slot `N(0, 0.02)` 초기화, `_remap_init_state_dict`)한 뒤 8 epochs BC(`lr=1e-4, seed=44`) 수행.
  - val KL `0.1130` (기존 29-token `0.1149`, 44-token scratch `0.1233`, 1차 fine-tune `0.1163`).
  - native dual-gate 1000+1000: **`1061/2000` (53.05%)** — Fixed `534/1000` (평균 Ante `7.267`), Blind `527/1000` (`7.241`). paired McNemar vs 기존 BC: Fixed `52 vs 73` (`p=0.0732`), Blind `79 vs 77` (`p=0.9362`).
  - SLA/truncation: `truncation total 0`(전 그룹 0), `refused 0`, `softlocks 0`, `max_logit_diff 0.0`, `latency_p95 11.38ms` → **Step 0 게이트 통과**.
- **Step 1 완료 (Rust native token pipeline)**:
  - `crates/balatro-core/src/token_encoder.rs`: Python encoder 1:1 포팅. fixtures 전체 + teacher 150 rows f32 uint32 bitcast bit-exact, `cat_ids`/`pad_mask` exact, truncation overflow `[2,2,1,2,1]`.
  - `NativeHybridVecEnv`/`RustHybridVecEnv`/`NativeEvalArena`에 `obs_v4`와 token(`global`, `group`, `cat`, `pad`) 동시 zero-copy ping-pong 버퍼 추가(`reset_all_tokens_into`, `step_batch_zero_copy_tokens`, `write_token_batch_into`), `token_truncation_totals`/`dollars` 지원.
  - `train_token_ppo.py` critic/ppo collector를 병렬 `NativeHybridVecEnv` env-major GAE로 전환(`W{rank}` seed 라벨), `eval_token_transformer.py`를 `NativeEvalArena` batch token 평가로 재작성.
  - throughput: `n_envs=64, n_threads=24` `5.4–5.6k steps/s` (teacher 포함 `5.2k`), `n_envs=128, n_threads=30` `6.6k` (teacher 포함 `6.15k`) → **`5k–15k steps/s` 통과**.
  - tests: Rust `fmt/clippy -D warnings/test` 통과; token/online/rust parity 31 tests, PPO/loop/DB 24 tests, non-Torch suite 68 tests(36 skipped) 통과.
- **Step 2 진행 (장기 online PPO curve, `n_envs=64, n_threads=24, lr=1.5e-4, rollout=32768`, target_kl `0.03`)**:
  - `1M` (`entity_token_2l_step2_1m.pt`, 31 cycles): 500+500 **545/1000** (Fixed 286, Blind 259). remap44 동일 500 seed 대비 532→545 (`p=0.4434`). `approx_kl 0.007–0.011`, rollout `~7.0k steps/s`.
  - `5M` 기본 schedule (`entity_token_2l_step2_5m.pt`, 122 cycles 추가, `kl-beta0=0.05, decay=0.25, hard_cutoff=0.60`): **505/1000** (Fixed 268, Blind 237)로 붕괴. 원인은 cycle 77 부근 `beta=0` 도달 후 teacher KL `0.14→0.61`, student entropy `0.50→0.55`로 교사에서 이탈.
  - **KL anchor 교정** (`kl-beta0=0.08, decay_fraction=1.0, hard_cutoff=1.0`, 1M에서 재시작):
    - `2M` (`entity_token_2l_step2_2m_klanchor.pt`, cycle 62): 500+500 **587/1000** (Fixed 294, Blind 293). remap44 대비 Fixed `p=0.0505`, Blind `p=0.0067`.
    - `5M` (`entity_token_2l_step2_5m_klanchor.pt`, cycle 153): 500+500 **628/1000 (62.8%)** — Fixed **310/500 (62.0%)**, Blind **318/500 (63.6%)**, mean ante `7.73`. remap44 대비 Fixed `p=0.0008`, Blind `p<0.0001`; 2M 대비 Blind `p=0.0235`. `approx_kl 0.007–0.011`, teacher KL `~0.14–0.16` 안정, EV `~0.88`, truncation 0, SLA 통과.
    - `5M` 1000+1000 paired 확인: Fixed **619/1000 (61.9%)**, Blind **621/1000 (62.1%)**, pooled **1240/2000 (62.0%)**, mean ante `7.717 / 7.693`. remap44 1000+1000 대비 Fixed `534→619`, Blind `527→621` (양쪽 McNemar `p<0.0001`), `trunc 0`, `softlocks 0`, `refused 0`, `max_logit_diff 0.0`, `p95 14.1ms` → **1000+1000 paired 게이트 통과**.
    - **실패 텔레메트리(5M, Fixed/Blind 1000)**: 최다 패인 보스 `The Wall(45/36)`, `The Needle(38/24)`, `The Mouth(25/31)`, `The Water(20/24)`, `The Eye(19/21)` — main `entity_2l_mlp_critic` 챔피언과 동일 분포. `ante_7` 탈락이 최다(`130/127`), 0점 디스카드 낭비 `41.0%/40.4%` (main 챔피언 `37.6%`), 미사용 소모품 `0.02`.
    - `7.5M` (`entity_token_2l_step2_7_5m_klanchor.pt`, cycle 229): 500+500 **628/1000** — Fixed 309, Blind **319** (mean ante `7.912`). 5M 대비 plateau(Fixed `p=1.0`, Blind `p=1.0`), teacher KL `0.27`로 상승, `approx_kl 0.008–0.012`, truncation 0(rollout 합계 1).
    - `10M` (`entity_token_2l_step2_10m_klanchor.pt`, cycle 306): 500+500 **618/1000** — Fixed **313/500 (62.6%, ante 7.796)**, Blind **305/500 (61.0%, ante 7.830)**. 5M 대비 Fixed `p=0.8664`/Blind `p=0.3256`, 7.5M 대비 Fixed `p=0.7986`/Blind `p=0.3159`로 승률은 plateau(양쪽 비열위), mean ante는 5M/7.5M보다 소폭 상승. teacher KL `0.26→0.54`로 계속 벌어지고 `beta` decay로 cycle 305에 `0` 도달했으나 EV `~0.88`, `approx_kl 0.009–0.015`, truncation 0, SLA 통과.
  - **Step 2 결론**: 1000+1000 paired 게이트를 통과한 최적 승률 체크포인트는 **`5M` (`1240/2000`, Fixed 61.9% / Blind 62.1%)**. 5M→10M 정체는 약한 mlp_v2 teacher anchor 천장(teacher KL `0.15→0.54`)과 후반 Ante 7–8 보스(`The Wall/The Needle/The Mouth`) 패배 집중으로 설명되며, 다음 레버는 **champion teacher BC + Moving KL Anchor + Hard-Seed Replay**다.
- **Step 3 준비 (더 강한 teacher)**:
  - `teacher_logits_and_value`가 비대칭 교사(`entity_2l_mlp_critic`)에서 `vf_features_extractor → mlp_extractor.forward_critic → value_net` 경로를 명시하도록 수정(`9a62743`); `distill_token_transformer.py`의 `_teacher_logits_and_value`도 공유 함수로 위임.
  - 단위 테스트 추가: 비대칭 정책 원본 `evaluate_actions`/`get_distribution`과 value/log-softmax `max_abs_diff < 1e-5`. 실제 main `entity_2l_mlp_critic_pbt_champion.zip`에서 value `max_abs_diff 0.0`, log-softmax `9.5e-7` 확인.
  - champion teacher 44-token cache 재구축: `artifacts/token_native_det_2l_44tok_champion_cache.npz` (341,654 samples, truncation 0, teacher value mean/std `204.51/105.28`).
  - **1회성 BC warmstart 완료** (`artifacts/entity_token_2l_step3_bc_champion.pt`, remap44 init, 8 epochs, `lr=1e-4`, `seed=45`, `dropout=0.05`, `bf16`, elapsed 234.3s): 초기 cache val KL `1.148`/top1 `0.674` → 최종 val KL `0.153`, `top1_match_teacher 0.8733`, `target_acc 0.7018`.
    - 500+500 평가: **664/1000 (66.4%)** — Fixed **334/500 (66.8%, ante 7.968)**, Blind **330/500 (66.0%, ante 8.056)**; `trunc 0`, `softlocks 0`, `refused 0`, `max_logit_diff 0.0`, `p95 ~11.3ms`.
    - 1000+1000 paired 확인: Fixed **657/1000 (65.7%, ante 7.984)**, Blind **672/1000 (67.2%, ante 8.122)**, pooled **1329/2000 (66.45%)**; `trunc 0`, `softlocks 0`, `refused 0`, `max_logit_diff 0.0`, `p95 ~9.1ms`. remap44 대비 Fixed `534→657`/Blind `527→672` (양쪽 `p<0.0001`); Step 2 5M 대비 Fixed `619→657` (`p=0.0372`), Blind `621→672` (`p=0.0039`) → **Step 3 BC 단독으로 65/63 teacher 및 5M 챔피언 상회**.
    - **실패 텔레메트리(Step3 BC 1000)**: `The Needle/The Wall/The Mouth/The Water/The Eye` 순으로 여전히 후반 보스 집중( Fixed `The Needle 41, The Wall 40, The Mouth 32`; Blind `The Wall 38, The Needle 31, The Mouth 25`), `ante_7` 탈락 최다(83/100). 0점 디스카드 낭비 44.2%/42.7%.
    - Native hard-seed rank offset 수정을 `_native.abi3.so`에 재빌드 반영(Rust `fmt/clippy/test` + token/PPO 28 tests 통과); Step 3 online PPO는 Step 3 BC를 init+frozen Moving KL Anchor(`kl-beta0=0.03, decay_fraction=10.0, hard_cutoff=1.0` → 사실상 beta floor `~0.029`)로 두고 학습 시드 전용 hard-seed 25% replay(`artifacts/hard_seeds_entity_token_train.txt`)로 시작.
  - **Step 3 online PPO 1M** (`artifacts/entity_token_2l_step3_1m.pt`, cycles 1–31, Step3 BC frozen self-KL anchor + hard-seed replay): 500+500 **661/1000 (66.1%)** — Fixed **336/500 (67.2%, ante 8.016)**, Blind **325/500 (65.0%, ante 8.056)**; `beta 0.0300→0.02999`, `approx_kl 0.006–0.010`, anchor KL `0→0.10`, teacher KL `0.11`, EV `0.89`, truncation 0, SLA 통과.
    - Step3 BC 500 subset 대비 Fixed `334→336` (`p=0.9296`), Blind `330→325` (`p=0.7289`)로 plateau(양쪽 비열위); mean ante는 상승. Step 2 5M 대비 Fixed `p=0.0450`.
    - **Step 3 online PPO 5M** (`artifacts/entity_token_2l_step3_5m.pt`, cycles 32–153, init=1M, anchor=Step3 BC, `kl-beta0=0.03` floor + old hard-seed pool):
      - 500+500: **721/1000 (72.1%)** — Fixed **358/500 (71.6%, ante 8.18)**, Blind **363/500 (72.6%, ante 8.354)**; Step3 BC 대비 Fixed `p=0.0416`, Blind `p=0.0053`; Step2 5M 대비 Fixed `p=0.0001`, Blind `p=0.0003`; SLA 통과.
      - **1000+1000 paired 승격 게이트 통과**: Fixed **720/1000 (72.0%, ante 8.306)**, Blind **713/1000 (71.3%, ante 8.294)**, pooled **1433/2000 (71.65%)** — Step3 BC 1000 대비 Fixed `657→720` (`p=0.000184`), Blind `672→713` (`p=0.01495`); Step2 5M 1000 대비 양쪽 `p<1e-6`. Fixed–Blind 갭 `0.7%p`로 과적합 신호 없음. `trunc 0`, `softlocks 0`, `refused 0`, `max_logit_diff 0.0`, `p95 ~11.3ms`.
      - 학습 지표: `beta 0.0300→0.0298`, `approx_kl 0.007–0.014`, anchor KL `0.10→0.16`, EV `0.90–0.92`, entropy `0.57→0.61`, shop KL `0.18→0.24`, throughput `7.9k steps/s`, truncation 0.
      - 실패 텔레메트리(5M 1000): `The Needle(31/30)`, `The Wall(29/24)`, `The Mouth(22/20)`, `The Eye(16/13)`; `ante_7` 탈락 최다(Fixed 81 / Blind 90), `ante_8` 패배는 2/1뿐. 0점 디스카드 낭비율은 `45.3%/44.6%`로 여전히 높음.
      - **Moving Anchor 2회차 승격**: `entity_token_2l_step3_5m.pt`를 새 init + frozen self-KL anchor로 교체하고, Step3 training rollout 누적 21,054 outcomes의 unique 패배 시드 8,100개 중 최심층 300개(`ante_8: 92, ante_7: 208`, `TOKEN_TRAIN_` 학습 시드 전용, 평가/홀드아웃 시드 배제)를 `artifacts/hard_seeds_entity_token_step3_round2.txt`로 구성.
      - **Hard-seed 커버리지 버그 수정**: vector env가 cycle마다 `episode_counter=0`에서 재시작해 `(episode_counter+rank)//4+rank` 인덱스가 매 cycle 0..63만 순환하던 문제를 `rotate_hard_seeds`(cycle offset `cycle_global*n_envs`)로 수정해 300개 풀 전체가 순환하도록 변경(단위 테스트 추가, token 테스트 28개 통과).
    - **Step 3 online PPO 10M** (`artifacts/entity_token_2l_step3_10m.pt`, cycles 154–306, init+anchor=Step3 5M, hard-seed round2 300개):
      - 500+500: **744/1000 (74.4%)** — Fixed **370/500 (74.0%, ante 8.428)**, Blind **374/500 (74.8%, ante 8.554)**; 5M 500 대비 Fixed `p=0.3029`, Blind `p=0.3553`; Step3 BC 대비 Fixed `p=0.0030`, Blind `p=0.0003`; SLA 통과.
      - **1000+1000 paired 승격 게이트 통과**: Fixed **765/1000 (76.5%, ante 8.578)**, Blind **751/1000 (75.1%, ante 8.525)**, pooled **1516/2000 (75.8%)** — Step3 5M 1000 대비 Fixed `720→765` (`p=0.00449`), Blind `713→751` (`p=0.01767`); Step3 BC 1000 대비 양쪽 `p<1e-5`. Fixed–Blind 갭 `1.4%p`, `trunc 0`, `softlocks 0`, `refused 0`, `max_logit_diff 0.0`, `p95 ~11.4ms`.
      - 학습 지표: hard-seed mix `25.1%`, **unique 300/300** 전체 순환 확인(rotation 수정 검증), `beta 0.0298→0.0293`, `approx_kl 0.007–0.014`, anchor KL `0→0.158`, EV `0.89–0.91`, entropy `0.60→0.63`, shop KL `0→0.25`, throughput `7.9k steps/s`, truncation 0.
      - 실패 텔레메트리(10M 1000): Fixed `The Needle 25, The Wall 22, The Water 17, The Flint 13, The Eye 11`; Blind `The Wall 29, The Needle 26, The Mouth 18, The Water 11, The Manacle 9`; `ante_8` 패배 0/0(모든 ante 8 도달 런 승리), `ante_7` 탈락 최다(62/64). 0점 디스카드 낭비율은 `46.3%/45.7%`로 오히려 소폭 상승.
      - **Moving Anchor 3회차 승격**: `entity_token_2l_step3_10m.pt`를 새 init + frozen self-KL anchor로 교체하고, 10M training rollout 21,900 outcomes의 unique 패배 시드에서 최심층 300개(`artifacts/hard_seeds_entity_token_step3_round3.txt`, `TOKEN_TRAIN_` 학습 시드 전용)를 구성해 15M continuation 시작.
    - **Step 3 online PPO 15M** (`artifacts/entity_token_2l_step3_15m.pt`, cycles 307–459, init+anchor=Step3 10M, hard-seed round3 300개):
      - 500+500: **778/1000 (77.8%)** — Fixed **390/500 (78.0%, ante 8.554)**, Blind **388/500 (77.6%, ante 8.628)**; 10M 500 대비 Fixed `p=0.0824`, Blind `p=0.2065`; 5M 대비 Fixed `p=0.0059`, Blind `p=0.0235`.
      - **1000+1000**: Fixed **780/1000 (78.0%, ante 8.639)**, Blind **775/1000 (77.5%, ante 8.661)**, pooled **1555/2000 (77.8%)** — 10M 1000 대비 Fixed `765→780` (`p=0.3549`), Blind `751→775` (`p=0.1191`)로 점추정은 상승했으나 paired 유의성은 미달(10M이 이미 75.8% 게이트 통과); 5M 대비 양쪽 `p<0.001`. `trunc 0`, `softlocks 0`, `refused 0`, `max_logit_diff 0.0`, `p95 ~11.3ms`.
      - **신규 sealed holdout 검증**: 처음 사용하는 `SEALED_HOLDOUT1_0..999` 1,000판 **760/1000 (76.0%, ante 8.629)** — FSD/BLIND pooled 77.8% 대비 `-1.8%p`로 정상 일반화; `trunc 0`, `softlocks 0`, `refused 0`, `max_logit_diff 0.0`, `p95 9.0ms`. 실패 보스 `The Wall 44, The Needle 25, The Mouth 17, The Eye 14`; `ante_7` 탈락 84, `ante_8` 패배 0.
      - 학습 지표: hard-seed mix `25.1%`, unique 300/300; `beta 0.0297→0.0293`, `approx_kl 0.008–0.013`, anchor KL `0→0.158`, EV `0.90–0.92`, entropy `0.62→0.66`, shop KL `0→0.243`, rollout token truncation 17건(hand 15/shop 2, 전체 대비 미미), throughput `7.9k steps/s`.
      - 지표 점검: `ante_8` 패배 0은 로깅 버그가 아니라 실제(패배 런 최대 ante=7); `zero_score_discard_waste_rate_pct`는 디스카드 전후 `combat.expected_score` 단순 비교 지표라 덱 순환/블루·퍼플실 탐색을 낭비로 오분류하므로 보상 페널티 미적용 결정.
      - **다음 단일 변수 테스트**: 15M은 10M 대비 유의 개선이 미달(p>0.05)했고 anchor KL이 `0.158`에서 plateau 신호이므로, 10M anchor는 유지하고 `kl-beta0`만 `0.03→0.015`로 낮춰(anchor KL을 `0.20–0.25`로 여는지 확인) 20M continuation 진행.
    - **Step 3 online PPO 20M (`beta=0.015` 단일 변수)** (`artifacts/entity_token_2l_step3_20m_beta015.pt`, cycles 460–612, init=15M / frozen anchor=10M, hard-seed round3 300개):
      - 500+500: **772/1000 (77.2%)** — Fixed 391/500 (78.2%, ante 8.498), Blind 381/500 (76.2%, ante 8.648). 15M 500 대비 정체·소폭 하락.
      - **1000+1000**: Fixed **767/1000 (76.7%, ante 8.530)**, Blind **766/1000 (76.6%, ante 8.640)**, pooled **1533/2000 (76.7%)** — 15M(77.8%) 대비 Fixed `p=0.4196`, Blind `p=0.6019`로 유의 개선 없음; 10M 대비도 Fixed `p=0.9474`, Blind `p=0.3611`. SLA `trunc 0`, `softlocks 0`, `refused 0`, `max_logit_diff 0.0`, `p95 ~11.3ms`.
      - 학습 지표: `EV mean 0.9064`(min `0.8797`, last `0.9084`)로 Critic 안정 유지; anchor KL mean `0.2171`/last `0.2472`, shop KL mean `0.327`/last `0.3822`; `beta 0.015` 체제에서도 2L은 **77–78% 구간에서 정체**하고 `The Wall`(Fixed 25, Blind 19)·`The Needle`(22/20)이 최다 패배 보스로 유지됨(holdout 미재실행).
      - **판정**: `beta` 하향은 2L의 탐색을 열지 못했고 15M(77.8%)이 여전히 최고 후보. 사용자 분기 기준(78–79% 정체 + The Wall 1위 지속, EV 0.90 유지)에 따라 **4L 확장 트랙을 병행 시작**하되, 2L Moving Anchor round4(anchor=15M, hard-seed round4)도 병렬로 검증.
      - **최적화 microbenchmark**: rollout forward(32768 steps) MPS `bs64 0.92s / bs128 0.52s / bs256 0.35s`, CPU `4.58 / 3.85 / 3.29s`; 4 epoch fwd+bwd minibatch 4096=`3.39s`, 8192=`3.39s`(이득 없음); full-buffer forward `0.232s` → cycle당 pre/post `~0.46s`. CPU rollout 총시간(`~3.3s fwd + ~3.25s Rust step = ~6.5s`) > MPS PPO update(`~4.1s`)이므로 `T_cpu_rollout <= T_mps_update` 조건 불충족 → async double-buffer 포팅은 보류하고 `n_envs=256`(rollout MPS 왕복 512→128회) + `--post-eval-interval 5` + 2프로세스 병렬 트랙을 채택. `fill_anchor_logits`는 cycle당 1회만 실행됨을 확인.
    - **4L 확장 워밍스타트 실험 (2026-12-18)**:
      - `scripts/collect_token_champion_rollouts.py`로 **15M 챔피언 self-distill rollout** 수집: 2,000판 `1566승 (78.3%, ante 8.723)`, 1,869 episodes / 450,465 rows, `TOKEN_CHAMP15M_`, 저장 logits/value/argmax (`value_mean=189.20, value_std=95.19` raw-scale 복원).
      - 15M self-distill cache로 4L BC 1회 warmstart(`entity_token_4l_step3_bc_champ15m.pt`, 8 epochs, 527s): val KL `0.1337`, top1 `0.8343`(train `0.8493`)까지 도달했지만 dual-gate 500+500 **357/1000 (35.7%)** (Fixed 164/500 32.8% / Blind 193/500 38.6%). old-teacher cache 4L BC(`entity_token_4l_step3_bc_champion.pt`, val KL `0.2406`, top1 `0.8384`)도 Fixed 250 **84/250 (33.6%)**로 동일 → **from-scratch 4L BC는 0.83~0.84 top1로도 15M의 77.8%를 보존하지 못함**(행동 복제 compounding error).
      - **대안: function-preserving depth expansion** (`scripts/expand_token_2l_to_4l.py`): 15M 2L의 shared weights/layers 0–1을 그대로 복사하고 layers 2–3을 identity residual(attention `out_proj`, FFN `linear2` zero-init)로 append하여 forward max abs diff **0.0**인 4L 체크포인트(`entity_token_4l_step3_15m_expanded.pt`, 3.37M params) 생성. BC를 거치지 않고 15M의 77.8% 동작을 보존한 채 4L online PPO 시작.
    - **2L Moving Anchor round4 대조군** (`entity_token_2l_step3_20m_anchor15m.pt`, init+anchor=15M, hard-seed round4, `beta0=0.03`, `n_envs=256`, `--post-eval-interval 5`):
      - 500+500: **752/1000 (75.2%)** — Fixed 378/500 (75.6%, ante 8.502), Blind 374/500 (74.8%, ante 8.396); 15M 500 대비 Fixed `p=0.2898`, Blind `p=0.1888`로 개선 없음. SLA `trunc 0`, `softlocks 0`, `refused 0`, `max_logit_diff 0.0`, `p95 ~17.3ms`(병렬 부하 중 측정).
      - 최적화 실측: `n_envs=256`로 rollout collect **4.17s→2.24s**, throughput **7.88k→14.78k steps/s**; `--post-eval-interval 5`로 post eval 122/153 cycles 생략; 전체 cycle 평균 8.73s(2L round4와 4L 작업 병렬 부하 포함). EV mean `0.8405`(min 0.7739, max 0.8856), anchor KL last `0.1544`, shop KL mean `0.2025`/last `0.2402`(20M beta=0.015의 shop KL 0.382 대비 하락). 2L은 15M(77.8%)이 여전히 최고.
      - **Track B(shop KL 분리) 시작**: `--kl-beta0 0.015 --shop-kl-mult 2.0` (shop 실효 0.03 / 나머지 0.015), init+anchor=15M, hard-seed round4, `n_envs=256`; 동시에 **Track A 4L expanded online PPO**(`entity_token_4l_step3_5m.pt`, init+anchor=expanded 4L, `beta=0.03`) 실행 중.
    - **Track B — 2L shop KL 분리 완료** (`entity_token_2l_step3_20m_shopkl2.pt`, `--kl-beta0 0.015 --shop-kl-mult 2.0`, init+anchor=15M, hard-seed round4):
      - 500+500: **754/1000 (75.4%)** — Fixed 384/500 (76.8%, ante 8.622), Blind 370/500 (74.0%, ante 8.558); 15M 대비 Fixed `p=0.6208`, Blind `p=0.1109`로 개선 없음.
      - 지표: EV mean `0.8262`/last `0.8580`, anchor KL last `0.1784`, shop KL mean `0.2122`/last `0.2496`(round4 `0.2025`/`0.2402`와 유사) — 상점만 0.03으로 유지해도 2L은 75% 수준에서 정체, 15M(77.8%)이 최고. SLA `trunc 0`, `softlocks 0`, `refused 0`, `max_logit_diff 0.0`, `p95 ~17.4ms`(4L 병렬 부하 중).
    - **Track A — 4L expanded online PPO 5M** (`entity_token_4l_step3_5m.pt`, init=anchor=expanded 15M, `beta0=0.03`, hard-seed round4, `n_envs=256`, 153 cycles):
      - 500+500: **778/1000 (77.8%)** — Fixed 395/500 (79.0%, ante 8.658) / Blind 383/500 (76.6%, ante 8.656); 15M 대비 Fixed `p=0.6992`, Blind `p=0.7093`.
      - **1000+1000**: **1549/2000 (77.5%)** — Fixed **789/1000 (78.9%, ante 8.703)**, Blind **760/1000 (76.0%, ante 8.627)**, pooled 1549/2000. 15M 대비 Fixed `p=0.5854`, Blind `p=0.3485`(cand_only/base_only Fixed 103/112, Blind 119/104), 2L 10M 대비 Fixed `p=0.1375`, Blind `p=0.5906` → **유의 개선 없음, 15M과 동급**.
      - SLA: `trunc 0`, `softlocks 0`, `refused 0`, `max_logit_diff 0.0`, `p95 ~24.3ms`(2L `~11.3ms`의 2배 수준이나 100ms 게이트 대비 충분). 사망 분포: Fixed ante_7 64 / ante_8 6, Blind ante_7 72 / ante_8 7 — ante_7 사망은 15M(84) 대비 감소했지만 ante_8 결승 손실이 새로 발생. 보스 사망 상위 Fixed The Wall 31 / The Needle 20, Blind The Needle 30 / The Wall 25. tactical `missed_oneshot_clear_rate_pct` 8.58/8.65, `unused_consumables_at_death_avg` 0.024/0.025, `zero_score_discard_waste_rate_pct` 49.7/50.2(지표 아티팩트 성격 유지).
      - 학습 지표: rollout collect mean `2.65s`/throughput `12.4k steps/s`, mean cycle `13.73s`(2L 병렬 부하 중), EV mean `0.8281`/last `0.8522`, anchor KL mean `0.1322`/last `0.1646`, shop KL mean `0.2051`/last `0.2472`, approx_kl mean `0.0108`, trunc 0.
      - **다음**: 4L 10M continuation(init=4L 5M, anchor=expanded 15M, hard-seed `hard_seeds_entity_token_4l_round2.txt` 300개) 실행 중. 동시에 `scripts/analyze_failed_replays.py`로 ante_7 패배 12판의 상점 스케일링(exit dollars/joker power/consumables) 추적.
    - **4L 10M / shop-KL split (구 collector 기준) 및 치명적 collector 버그 발견**:
      - 4L 10M (`entity_token_4l_step3_10m.pt`): 500+500 **775/1000 (77.5%)** — Fixed 387 (77.4%) / Blind 388 (77.6%), 4L 5M 대비 `p=0.5008/0.7207`, 15M 대비 `p=0.8392/1.0000`. EV mean `0.8385`/last `0.8071`, anchor KL last `0.1994`, shop KL last `0.3137`, p95 ~31.5ms, SLA 0. 2L·4L 모두 77.5%로 평탄.
      - 4L shop-KL split (`entity_token_4l_step3_5m_shopkl2.pt`, `beta0=0.015`, `shop-kl-mult=2.0`): 500+500 **746/1000 (74.6%)** — Fixed 380 (76.0%) / Blind 366 (73.2%), 개선 없음.
      - **버그**: `reports` JSON 검증 중 training rollout `outcomes`가 153 cycles 동안 **wins 0건, max steps=128**임을 발견. `collect_rollout_native`가 **매 cycle `NativeHybridVecEnv`를 새로 만들고 `reset_all_tokens_into`로 256 env를 전부 리셋**해, 128 step 안에 끝나지 않은 에피소드(~99%, `unfinished_envs_at_cycle_end` 약 253/256)를 모두 버리고 있었음. 즉 이전 online PPO(2L Moving Anchor 포함)는 **128-step 조각 rollout만으로 학습**했고, terminal win/loss와 ante 5+ 후반 상태를 거의 보지 못했음. 이는 2L/4L 공통 77–78% 정체의 유력한 원인.
      - **수정**: `NativeTokenRolloutState`를 추가해 `run_ppo`가 env zero-copy 버퍼를 **전체 학습 루프 동안 1회 생성/1회 reset 후 재사용**하도록 변경. Rust `env.step(..., auto_reset=true)`가 종료된 env만 다음 시드로 auto-reset하며, episode counter/outcome seed는 고정 `env_prefix` 기준으로 연속 기록됨. 회귀 테스트 `test_native_collector_persistent_state_continues_episodes_across_cycles` 추가(16-step buffer에서 16 step 초과 episode 완료 확인, 5 tests 통과).
    - **Full-rollout collector 검증 (2026-12-18)**:
      - **2L corrected 5M** (`entity_token_2l_step4_fullrollout_5m.pt`, init+anchor=15M, hard-seed round4, `beta0=0.03`): rollout 153 cycles **24,685 episodes 완료 / 14,531 wins (학습 stochastic 58.9%)**, max steps 452, EV mean `0.9173`/last `0.9249`, anchor KL last `0.1434`, shop KL last `0.2158`, trunc 0. 500+500 **774/1000 (77.4%)** — Fixed 396 (79.2%, ante 8.61) / Blind 378 (75.6%, ante 8.68); 15M 대비 `p=0.6063/0.3776`로 개선 없음.
      - **4L expanded corrected 5M** (`entity_token_4l_step4_fullrollout_5m.pt`, init+anchor=expanded 15M, hard-seed round4, `beta0=0.03`): rollout 25,136 episodes / 14,281 wins (56.8%), max steps 451, EV mean `0.9172`/last `0.9043`, anchor KL last `0.1630`, shop KL last `0.2424`, p95 ~24.2ms. 500+500 **779/1000 (77.9%)** — Fixed **402/500 (80.4%, ante 8.694)** / Blind **377/500 (75.4%, ante 8.626)**; 15M 대비 Fixed `p=0.2713`(+1.4%p) / Blind `p=0.3511`(-1.8%p), 2L corrected 대비 `p=0.6173/1.0000`. Fixed 500에서 처음 80%를 넘었으나 Blind 하락으로 전체 유의 개선 아님. SLA trunc/softlocks/refused/maxdiff 0, p95 24.2ms.
      - **교정 hard-seed 생성**: corrected 4L rollout의 unique 패배 8,107개에서 최심층 300개(`artifacts/hard_seeds_entity_token_4l_round2_corrected.txt`, ante 7:230 / 8:70, `TOKEN_TRAIN_` 전용), 2L은 7,589개에서 300개(`hard_seeds_entity_token_2l_round5_corrected.txt`, 7:223 / 8:77).
      - **다음 병렬 실험**: 4L corrected 5M에서 10M continuation 2종 — ① `beta0=0.03` uniform(`entity_token_4l_step4_fullrollout_10m.pt`, prefix `TOKEN_TRAIN_4LG_`) ② `beta0=0.015 + shop-kl-mult=2.0`(`entity_token_4l_step4_fullrollout_10m_shopkl2.pt`, prefix `TOKEN_TRAIN_4LH_`), 둘 다 anchor=expanded 15M, corrected hard-seeds 300개, `n_envs=256`.
    - **4L corrected 10M 2종 결과 (2026-12-18)**:
      - **uniform (`beta0=0.03`)** `entity_token_4l_step4_fullrollout_10m.pt`: rollout 24,980 eps / 57.7% train win, max steps 437, EV mean `0.9149`/last `0.9128`, anchor KL last `0.1840`, shop KL last `0.2794`, trunc 77, ~16.6s/cycle(2프로세스 병렬). 500+500 **781/1000 (78.1%)** — Fixed 388/500 (77.6%, ante 8.71), Blind 393/500 (78.6%, ante 8.706); 4L 5M 대비 Fixed `p=0.2232`/Blind `p=0.1671`, 15M 대비 Fixed `p=0.9212`/Blind `p=0.6752`, SLA 0. 두 layer 2–3의 out_proj/linear2 norm이 0→(3.9,8.4)/(3.6,8.9)로 학습은 되었으나 성능 상승은 미미.
      - **shop-KL split (`beta0=0.015`, shop×2.0)** `entity_token_4l_step4_fullrollout_10m_shopkl2.pt`: rollout 25,118 eps / 57.5% train win, EV mean `0.9151`/last `0.9153`, anchor KL last `0.2014`, shop KL last `0.2777`. 500+500 **761/1000 (76.1%)** — Fixed 382 (76.4%) / Blind 379 (75.8%), 4L 5M 및 15M 대비 유의 개선 없음(shop KL도 uniform `0.279`와 동일). **KL 분리·beta 하향은 2L/4L 모두 효과 없음**.
      - **판정**: full-rollout 교정 후에도 2L/4L 모두 77–78% 구간이며, 4L uniform 10M이 소폭 최고(78.1%)지만 15M 대비 유의차 없음. 4L은 ① 15M continuation(anchor=expanded 15M, corrected hard-seeds round3 300개; ante 7:226/8:74)으로 4L 깊은 층의 장기 학습 여부를 검증하고 ② `lr 3e-4` 단일 변수(4L 5M→10M, hard-seeds round2)로 PPO 스텝 크기 한계를 병렬 검증 중.
    - **4L 15M continuation / lr 3e-4 단일 변수 결과 (2026-12-18)**:
      - **15M continuation** `entity_token_4l_step4_fullrollout_15m.pt` (init=4L 10M uniform, anchor=expanded 15M, hard-seeds round3): rollout 24,774 eps / 58.4% stochastic win, EV mean `0.9163`/last `0.9223`, anchor KL last `0.2107`, shop KL last `0.3029`, approx_kl mean `0.0140`/max `0.0197`. 500+500 **781/1000 (78.1%)** — Fixed 393 (78.6%, ante 8.61) / Blind 388 (77.6%, ante 8.572); 10M uniform 대비 Fixed `p=0.7018`/Blind `p=0.7185`, 2L 15M 대비 Fixed `p=0.8454`/Blind `p=1.0000`, 4L 5M 대비 `p=0.4437/0.3750`. SLA trunc/softlocks/refused/maxdiff 0, p95 ~24.1ms. **10M→15M 추가 학습으로 개선 없음.**
      - **`lr 3e-4`** `entity_token_4l_step4_fullrollout_10m_lr3e4.pt` (init=4L 5M, hard-seeds round2): rollout 27,301 eps / 48.5% stochastic win(하락), EV mean `0.8985`, anchor KL last `0.2282`, shop KL last `0.3472`, approx_kl mean `0.0249`/max `0.0455`, epochs mean 3.99. 500+500 **716/1000 (71.6%)** — Fixed **343/500 (68.6%, ante 8.006)** / Blind 373/500 (74.6%, ante 8.508); 10M uniform 대비 Fixed `p=0.0001`/Blind `p=0.0978`, 2L 15M 대비 Fixed `p=0.0000`/Blind `p=0.2103`. **lr 3e-4는 명확히 과대(특히 Fixed 붕괴).**
      - **리플레이 상점 스케일링 분석** (`replay_4l10m_lost_ante7_12.json` vs `replay_4l10m_won_12.json`, 4L 10M Fixed): ante 7에서 패배군 joker power 119.3 / exit$ 18.6 / consumables 0.46 vs 승리군 142.2 / 37.1 / 0.77. ante 4부터 이미 power 80.9 vs 90.4, ante 5 89.6 vs 107.7, ante 6 102.5 vs 124.7로 격차 지속. 패배 보스 The Wall 3 / The Needle 2 / The Arm 2 / The Flint 2 + 일반 블라인드 2. **후반 상점 빌드업(고배수 joker·소모품·현금 유지)이 78% 벽의 핵심.**
      - **다음 단일 변수 병렬 스크리닝** (모두 init=4L 10M uniform, anchor=expanded 15M, hard-seeds round3, 153 cycles, `n_envs=256`): ① `shop-ent-mult 1.0`(상점 탐색 엔트로피 절반; baseline student_entropy shop 1.10 nats/top1 0.657) ② `interest_cap_bonus 0.35→1.0`(후반 현금 유지 보상 강화, `configs/v15_transformer_interest1.json`) ③ `lr 1e-4`(국소 정련).
    - **스크리닝 ① `shop-ent-mult 1.0` 결과**: `entity_token_4l_step4_fullrollout_15m_shopent1.pt` — rollout stochastic win **61.5%** (baseline 58.4%), EV mean `0.9221`, shop entropy last `1.050`(baseline `1.099`), shop KL last `0.2929`, trunc 794. 500+500 **776/1000 (77.6%)** — Fixed 384 (76.8%, ante 8.606) / Blind 392 (78.4%, ante 8.76); 4L 15M baseline 대비 `p=0.4437/0.7750`, 2L 15M 대비 `p=0.6241/0.7644`, SLA 0. **stochastic rollout 승률은 올랐으나 deterministic eval 개선 없음 → 기각.**
    - **스크리닝 ③ `lr 1e-4` — 돌파**: `entity_token_4l_step4_fullrollout_15m_lr1e4.pt` (init=4L 10M uniform, anchor=expanded 15M, hard-seeds round3, 그 외 baseline과 동일).
      - Rollout 23,843 eps, stochastic win **64.3%** (baseline 58.4%), EV mean **0.9263** / last **0.9432**, anchor KL mean `0.1807`/last `0.1741`(baseline 0.2107), shop KL last `0.2572`, approx_kl mean `0.0092`/max `0.0125`, trunc 600.
      - 500+500 **831/1000 (83.1%)** — Fixed **420/500 (84.0%, ante 8.936)** / Blind **411/500 (82.2%, ante 8.906)**.
      - Paired: 4L 15M baseline 대비 Fixed `p=0.0101` / Blind `p=0.0297`, 2L 15M 대비 Fixed `p=0.0039` / Blind `p=0.0220`. **양쪽 모두 유의 개선, 첫 80% 돌파.** SLA trunc/softlocks/refused/maxdiff 0, p95 ~31.6ms.
      - 다음: `FSD_BENCH_0..999` + `BLIND_GEN333_0..999` **1000+1000 paired gate** vs 2L 15M 챔피언(1555/2000) 검증 중. 통과 시 Moving Anchor 승격 후보. `lr` 더 낮춤(8e-5/5e-5) 및 lr1e-4에서 continuation도 후속 검증 예정. `interest_cap_bonus 1.0`은 학습 진행 중(cycle 446/460).
    - **스크리닝 ② `interest_cap_bonus 1.0` 결과**: `entity_token_4l_step4_fullrollout_15m_interest1.pt` — rollout stochastic win 60.5%, EV mean `0.9195`, anchor KL last `0.2018`, shop KL last `0.3042`, trunc 0. 500+500 **778/1000 (77.8%)** — Fixed 397 (79.4%, ante 8.652) / Blind 381 (76.2%, ante 8.564); 4L 15M baseline 대비 `p=0.7750/0.5793`, lr1e-4 대비 Fixed `p=0.0250`/Blind `p=0.0064`(유의하게 열등). **보상 변형은 효과 없음 → 기각.**
    - **`lr 1e-4` 1000+1000 paired gate 통과 및 신규 챔피언 승격 (2026-12-18)**:
      - Fixed **834/1000 (83.4%, ante 8.945)**, Blind **820/1000 (82.0%, ante 8.911)**, pooled **1654/2000 (82.70%)**.
      - 2L 15M 챔피언(1555/2000) 대비 paired: Fixed `cand_only 77 / base_only 131, p=0.0002`, Blind `cand_only 77 / base_only 122, p=0.0017`. SLA `trunc 0`, `softlocks 0`, `refused 0`, `max_logit_diff 0.0`, `p95 ~31.8ms`.
      - **승격**: `artifacts/entity_token_4l_step4_fullrollout_15m_lr1e4.pt`를 새 챔피언(82.7%) 및 **Moving KL Anchor**로 승격. 후속 corrected hard-seeds round4 생성: `artifacts/hard_seeds_entity_token_4l_round4_corrected.txt` (lr1e-4 rollout unique 패배 6,371개 중 최심층 300개, ante7:222/8:78, `TOKEN_TRAIN_` 전용).
      - **다음 병렬 단일 변수 ladder** (모두 init+anchor=신규 4L 챔피언, hard-seeds round4, 153 cycles, `n_envs=256`): ① lr `1e-4` continuation(20M) ② lr `7.5e-5` ③ lr `5e-5` — lr 최적점 주변 정밀 탐색 및 추가 학습 여력 검증.
    - **4L 챔피언 continuation lr ladder 3종 결과 (2026-12-18)**: 모두 init=anchor=4L lr1e-4 챔피언(82.7%), hard-seeds round4, 153 cycles.
      - **lr 1e-4** `entity_token_4l_step4_fullrollout_20m_lr1e4.pt`: rollout 23,135 eps / 67.4% stochastic win, EV mean `0.9327`/last `0.9199`, anchor KL last `0.1609`, shop KL last `0.2230`, approx_kl mean `0.0104`, trunc 174. 500+500 **798/1000 (79.8%)** — Fixed 393 (78.6%) / Blind 405 (81.0%); 챔피언 대비 Fixed **`p=0.0080` 유의 하락**, Blind `p=0.6274`.
      - **lr 7.5e-5** `entity_token_4l_step4_fullrollout_20m_lr7p5e5.pt`: rollout 22,840 eps / 68.8%, EV mean `0.9360`/last `0.9426`, anchor KL last `0.1385`, shop KL last `0.1868`, approx_kl mean `0.0085`, trunc 279. 500+500 **827/1000 (82.7%)** — Fixed 413 (82.6%, ante 8.912) / Blind 414 (82.8%, ante 9.092); 챔피언 대비 Fixed `p=0.5467` / Blind `p=0.8358` (통계적 동급). SLA 0, p95 ~24.1ms.
      - **lr 5e-5** `entity_token_4l_step4_fullrollout_20m_lr5e5.pt`: rollout 22,567 eps / **70.4%** stochastic win, EV mean `0.9389`/last `0.9439`, anchor KL last `0.1232`, shop KL last `0.1680`, approx_kl mean `0.0060`, trunc 408. 500+500 **816/1000 (81.6%)** — Fixed 407 (81.4%, ante 8.962) / Blind 409 (81.8%, ante 9.024); 챔피언 대비 Fixed `p=0.2132` / Blind `p=0.9152`.
      - **판정**: 추가 5M continuation은 stochastic rollout 승률을 64.3→70.4%로 올리지만 deterministic eval은 83.1%를 넘지 못함(최고 lr7.5e-5 82.7% 동급). **4L 챔피언(82.7% 1000+1000) 유지**, 4L 용량에서 2차 정체. 다음 레버: **function-preserving 4L→6L / 4L→8L depth expansion**(동일 `expand_token_2l_to_4l.py --target-layers`)으로 용량 스케일링을 병렬 검증 + 챔피언 Fixed 1000 패배 replay 상점 분석.
    - **6L depth expansion 결과 — 용량 확대 무효**: `entity_token_6l_step5_ppo5m_lr1e4.pt` (4L 챔피언에서 function-preserving 확장 max_abs_diff 0, self-anchor, lr 1e-4, hard-seeds round4): rollout 23,419 eps / 66.2% stochastic win, EV mean `0.9315`/last `0.9372`, anchor KL last `0.1637`, trunc 1,659. 500+500 **817/1000 (81.7%)** — Fixed 411 (82.2%, p95 **46.5ms**) / Blind 406 (81.2%, p95 **46.3ms**); 4L 챔피언 대비 Fixed `p=0.3800` / Blind `p=0.6609`. **성능 개선 없음 + p95 지연 +15ms → 6L/8L 확장 중단, 4L을 최종 백본 후보로 확정.**
    - **8L depth expansion 결과 — 역시 무효 (확정)**: `entity_token_8l_step5_ppo5m_lr1e4.pt` (4L 챔피언에서 function-preserving 확장 max_abs_diff 0, self-anchor, lr 1e-4, hard-seeds round4): rollout 23,481 eps / 64.4% stochastic win, EV mean `0.9280`/last `0.9232`, anchor KL last `0.1685`, shop KL last `0.2455`, trunc 862, 27.55s/cycle. 500+500 **796/1000 (79.6%)** — Fixed 395 (79.0%, p95 **62.8ms**) / Blind 401 (80.2%, p95 **62.7ms**); 4L 챔피언 대비 Fixed **`p=0.0187` 유의 하락**, Blind `p=0.3776`. **6L/8L 모두 4L 챔피언보다 열등 + p95 46–63ms → 깊이 확장 종료, `4L (d=256, nhead=4, ~3.37M params, p95 ~31.8ms)`을 최종 백본으로 확정.**
    - **Stratified Hard-Seed 구성 (4L 유지)**: 챔피언 Fixed 1000의 실제 패배 분포(ante1–4 68패 41.0%, ante5–6 51패 30.7%, ante7 46패 27.7%, ante8 1패 0.6%)를 반영해 training-only 챔피언 rollout(prefix `TOKEN_TRAIN_4LM_C306_`) unique 패배 6,371개를 층화 샘플링. `artifacts/hard_seeds_entity_token_4l_stratified_300.txt` = ante1:50, ante2:30, ante3:20, ante4:20 (초반 120개 40%) + ante5:44, ante6:36 (중반 80개 27%) + ante7:85, ante8:15 (후반 100개 33%). 각 안테 deepest-steps 우선, `TOKEN_TRAIN_` 전용(평가/홀드아웃 시드 0).
      - 참고: student_entropy 로그 평균은 continuation에서도 shop `1.04–1.08`로 급격한 entropy collapse는 관측되지 않았고 self-anchor `top1_match`가 0.655→0.72–0.76로 상승. 다만 hard-seed 풀의 ante1–8 분포 불일치(기존 round4는 ante7–8 100%)는 실재하는 편향이므로 단일 변수로 검증.
      - **다음 병렬 실행** (init=anchor=4L 챔피언, stratified hard-seeds 300개, 153 cycles): ① `lr 7.5e-5` (`TOKEN_TRAIN_ST75_`, `entity_token_4l_step5_stratified_lr7p5e5.pt`) ② `lr 5e-5` (`TOKEN_TRAIN_ST50_`, `entity_token_4l_step5_stratified_lr5e5.pt`).
    - **4L stratified hard-seed 2종 결과 — 초반 개선·후반 후퇴 상쇄 (2026-12-18)**: 둘 다 init=anchor=4L 챔피언, stratified hard-seeds 300개, 153 cycles.
      - **lr 7.5e-5** `entity_token_4l_step5_stratified_lr7p5e5.pt`: rollout 23,398 eps / 64.7% train win, EV mean `0.9265`/last `0.9214`, anchor KL last `0.1493`, shop KL last `0.2070`, approx_kl mean `0.0083`, trunc 1,245. 500+500 **803/1000 (80.3%)** — Fixed 405 (81.0%, ante 8.824) / Blind 398 (79.6%, ante 8.794); 챔피언 대비 Fixed `p=0.1591` / Blind `p=0.2181`. ante1–2 사망 Fixed 28 / Blind 39.
      - **lr 5e-5** `entity_token_4l_step5_stratified_lr5e5.pt`: rollout 22,701 eps / 66.7% train win, EV mean `0.9319`/last `0.9333`, anchor KL last `0.1306`, shop KL last `0.1693`, approx_kl mean `0.0061`, trunc 0. 500+500 **817/1000 (81.7%)** — Fixed 407 (81.4%, ante 9.01, p95 24.19ms) / Blind 410 (82.0%, ante 9.07, p95 24.19ms); 챔피언 대비 Fixed `p=0.2229` / Blind `p=1.0000`. SLA 0.
      - **분포 변화 (500+500 합산)**: ante1–2 사망 **54 → 36건** (Fixed 28→15, Blind 26→21; ante1 Fixed 18→6) — stratified hard-seed가 초반 생존에는 실제 효과. 그러나 **ante7 사망 42 → 73건** (Fixed 21→38, Blind 21→35) 급증해 총 승률은 동급(81.7% vs 챔피언 83.1% 500+500, 유의차 없음). 초반/후반 hard-seed 비중 트레이드오프가 상쇄된 결과 → **챔피언 유지, 4L 백본 확정 하에 다음 레버는 컨텍스트 토큰 분리(44→~48 tokens: BOSS / HAND_LEVELS / DECK_SUMMARY)**.
    - **Ante 1–2 패배 20판 리플레이 진단 (2026-12-18)**: `scripts/analyze_failed_replays.py --mode lost_early` 추가(ante1–2 `action_trace` 및 `events`: SkipBlind/Buy/Reroll/Booster/Pack 등 기록). 챔피언 Fixed 1000의 ante1–2 패배 20판(ante1 10 / ante2 10, `replay_lr1e4_lost_early20.json`)과 승리 비교군 20판(`replay_lr1e4_won20.json`) replay.
      - **스킵/리롤 파산/상점 회피 가설 모두 기각**: SkipBlind **0/20** (승리군도 ante1–2 스킵 0; 스킵은 ante3+에서만 16회). ante≤2 Reroll **16회/20판(0.20/상점; 승리군 19회 0.12/상점)** — 과다 리롤·파산 패턴 없음. 18/20이 상점 방문, 16/20 구매(총 47회: **Joker 36 / Tarot 6 / Planet 5**), 상점 exit$ mean `7.8`·median `6.0`(승리군 `9.5`/`7.0`), 상점 exit 시 joker_power mean `22.4`/보유 joker `1.64`(승리군 `34.0`/`2.37`). 이자 저축·상점 회피 아님.
      - **사망 구조**: 보스 사망 **13/20** (The Manacle 3, The Club 2, The Pillar 2, The Mouth 2, The Hook/The Flint/The Needle/The Window 1) vs 일반 블라인드 사망 7/20 (ante1 Small Blind 2, ante1 Big Blind 4, ante2 Small Blind 1). 사망 시 보드: 0–1 joker 7/20(2판은 상점 전 Small Blind 사망), 2–3 joker 7/20, 4–5 joker 6/20. 단순 개수보다 **econ/utility joker 편중**(Egg, Delayed Gratification, Mail-In Rebate, Golden Joker, Bootstraps, Riff-raff, Credit Card, Splash, Certificate 등)과 +mult/xmult 코어 부재가 두드러짐. `FSD_BENCH_109`/`253`는 ante1 Small Blind에서 solver가 제시한 투페어(기대점수 92/116)를 두고도 3~4회 연속 Discard → 총 211/300점 자멸(과다 디스카드, 상점 미도달).
      - **행동 비율**: ante1–2 Discard/PlayHand = 패배군 **220/184 (1.20; ante1 1.32, ante2 1.00)** vs 승리군 **154/197 (0.78; ante1 1.16, ante2 0.39)** — 패배군이 더 버리고 더 적게 플레이(생존 편향 주의).
      - **판정**: 초반 48패(4.8%p)는 모델 용량보다 ① 초기 상점에서 econ/utility joker 위주로 채우고 +mult 코어를 확보하지 못하는 joker 품질 평가, ② ante1 Small Blind 구간 과다 Discard 판단 오류, ③ 그 결과 ante1–2 보스(Manacle/Club/Pillar/Mouth) 보드 파워 부족. 진행 중인 4L stratified hard-seed(ante1–4 120개)가 이 구간을 직접 겨냥. 후속으로 초기 상점·디스카드 텔레메트리 및 44→48토큰 컨텍스트 분리(BOSS/HAND_LEVELS/DECK_SUMMARY) 검토.
    - **Case A 확정** (BC 500+500 `66.4% >= 61%`): Step 3 BC를 init 및 초기 Moving KL Anchor로 두고, Hard-Seed Replay(25%) + 고정/하한 beta로 Step 3 online PPO 진입.
    - Hard-seed 풀은 **학습 시드만** 사용하도록 `artifacts/hard_seeds_entity_token_train.txt` 재구성(Step 2 training rollout 누적 51,794 outcomes 중 unique lost seed 상위 150개, ante 8: 131 / ante 7: 19; `FSD_BENCH_`/`BLIND_GEN`/sealed 평가 시드 배제).

## 4. Phase 3B 전환 및 Hybrid-Env 1차 스모크 검증
- **자동 전환 사유**: Phase 3A Gen 1–2 연속 `exit_trigger = plateau` (`blind_win_rate_delta_pp < 1.0`, `blind_mean_ante_delta < 0.15` — Gen 1 최고 `0.6% / Ante 2.950`, Gen 2 `0.0% / Ante 2.144`).
- **Phase 3B 구현**:
  - `crates/balatro-infer/src/main.rs`: `--env-stdio` 매크로 스텝 워커 구현 (`step()` 내부 `balatro-solver` 족보·조커 최적화 + Cerulean Bell 보호 + `CashOut` 자동 진행).
  - `src/balatro_fsd/env/hybrid_env.py`: `BalatroHybridEnv` (`Discrete(26)` 매크로 액션, `HYBRID_OBS_DIM=500` Public-State-Only 관측 + `action_masks()`).
- **스모크 테스트 결과**:
  - `tests/unit/test_hybrid_env.py`: 5판 마스킹 랜덤 에피소드 통과 (`0.110s`, `refused=0`, `softlocks=0`, 경고 0건).
  - `sb3_contrib.MaskablePPO` 1,024스텝 스모크 학습: **통과 (`1.16s`, `883.0 SPS` 단일 env, `refused=0`)**.


    - **컨텍스트 토큰 분리 구현·검증 (44→47 tokens, 2026-12-18)**: 4L 최종 백본 유지 하에 정책이 직접 보지 못했던 `[BOSS]`(active/upcoming boss + flags) · `[HAND_LEVELS]`(12 poker hands level/chips×mult/played/round flag + most_played) · `[DECK_SUMMARY]`(full/remaining suit·rank counts + deck stats + hand_size)를 singleton context token 3개로 분리 append.
      - Python(`src/balatro_fsd/training/token_encoder.py`)·Rust(`crates/balatro-core/src/token_encoder.rs`) bit-exact 8-group layout(`ENTITY_SLOTS=46, TOKEN_SEQ_LEN=47, GROUP_FLAT_DIM=503, GROUP_FLAT_OFFSETS=[0,128,228,232,296,331,395,455,503]`), `token_truncation_totals -> [u64; 8]`, `NativeEvalArena`/train truncation JSON 8-group 키 출력. 기존 5-group append 순서/오프셋 보존으로 legacy 44-token 체크포인트 prefix 호환.
      - Function-preserving warmstart: context token key columns를 additive attention mask(`-1e4`)로 차단해 trunk를 44-token과 동일하게 유지하고, context token을 readout query로 사용해 `context_fuse: Linear(3*d, d)`(zero-init)로 CLS readout에 융합 → step 0부터 fusion gradient 존재. `scripts/expand_token_context_tokens.py`가 공유/legacy weight를 복사하고 synthetic+fixture snapshot에서 `max_abs_diff < 1e-4`를 검증.
      - 검증: `cargo fmt/clippy -D warnings/test` 통과; token/Rust parity/online/collector/phase_multihead **41 tests 통과**; PyO3 native extension은 `PYO3_BUILD_EXTENSION_MODULE=1 RUSTFLAGS="-C link-arg=-undefined -C link-arg=dynamic_lookup" cargo build --release -p balatro-infer -p balatro-py`로 재빌드(일반 빌드는 잘못된 Python 런타임 링크로 segfault).
      - 4L 챔피언 확장: `artifacts/entity_token_4l_ctx_step5_init.pt` (params 3,617,719, forward `max_abs_diff 2.38e-6`, fixture `9.54e-7`). 500+500 sanity eval **835/1000 (83.5%)** — Fixed 420/500 (84.0%, ante 8.936, p95 9.69ms) / Blind 415/500 (83.0%, ante 9.048, p95 9.68ms); 챔피언 500+500(Fixed 420 / Blind 411)과 동등 수준(차이는 2e-6 수치 오차로 인한 결정 경계 flip), truncation 0, softlocks 0, refused 0, max_logit_diff 0.0.
      - 다음: `entity_token_4l_ctx_step5_init.pt`를 init, 44-token 챔피언을 frozen Moving KL Anchor, stratified hard-seeds 300개로 online PPO `lr 7.5e-5`/`5e-5` 병렬 실행(153 cycles, `n_envs=256, n_threads=10, --post-eval-interval 5, ppo-total-cycles 2000`).
    - **47-token online PPO 2종 결과 (2026-12-18)**: 둘 다 init=`entity_token_4l_ctx_step5_init.pt`, frozen anchor=44-token 4L 챔피언, stratified hard-seeds 300개, 153 cycles.
      - **lr 7.5e-5** (`entity_token_4l_ctx_step6_lr7p5e5.pt`): rollout 22,576 eps / 68.3% stochastic win, EV mean `0.9341`/last `0.9465`, anchor KL last `0.1290`, approx_kl mean `0.00512`, `context_fuse` weight norm `1.197`, trunc 0, refused 0. 500+500 **818/1000 (81.8%)** — Fixed 409/500 (81.8%, ante 8.866, p95 31.92ms) / Blind `BLIND_GEN333_` 409/500 (81.8%, ante 9.116, p95 32.05ms); 챔피언 대비 Fixed `p=0.2997` (cand_only 41 / champ_only 52), Blind `p=0.9161` (44/46).
      - **lr 5e-5** (`entity_token_4l_ctx_step6_lr5e5.pt`): rollout 22,450 eps / 69.8%, EV mean `0.9362`/last `0.9242`, anchor KL last `0.1094`, approx_kl mean `0.00343`, fuse norm `0.906`, trunc 0, refused 0. 500+500 **822/1000 (82.2%)** — Fixed 414/500 (82.8%, ante 8.95, p95 31.63ms) / Blind 408/500 (81.6%, ante 9.036, p95 31.54ms); 챔피언 대비 Fixed `p=0.5856` (39/45) / Blind `p=0.8392` (47/50).
      - 챔피언 500+500 기준선: Fixed 420/500 (84.0%) / Blind 411/500 (82.2%), p95 ~31.5ms. 모든 후보 SLA `softlocks 0`, `refused 0`, `trunc 0`, p95 < 33ms. **추가 토큰만으로는 유의 개선 없음(동급/소폭 하락) → 챔피언 유지.** 사망 분포: 챔피언(500+500 합산) ante1–2 54 / ante7 42 / ante8 1; lr7.5e-5 52 / 53 / 0; lr5e-5 55 / 55 / 1로 ante7 사망이 증가하는 상쇄 패턴(상위 보스 The Needle/The Wall/The Eye).
    - **표현·그래디언트 진단 (`scripts/diagnose_token_representation.py`, 2026-12-18)**: disjoint-seed probe test arena(`TOKEN_DIAG_TEST_`, gradient `TOKEN_DIAG_GRAD_`)로 챔피언/47-token init/ctx lr5e-5 비교.
      - Readout SVD: 챔피언 erank `23.62/256` (9.2%), PR `8.37`, rank95 `53`, rank99 `113`, top-10 energy `0.6834`; ctx_init 동일, ctx_lr5e5 erank `25.86` (10.1%), PR `9.99`, rank95 `54`, top10E `0.6744`. Last-layer token erank `26.08`. → **표현이 256차원 중 ~10%의 저랭크 고밀도 부분공간에 집중.**
      - Attention last-layer head cosine: 챔피언 `[[1,.18,.13,.25],[.18,1,.20,.23],[.13,.20,1,.06],[.25,.23,.06,1]]`, entropy `0.050–0.068`; ctx_lr5e5 head cosine `0.12–0.38`. `context_fuse` query 질량은 old token groups에 분산(jokers 0.45–0.55, hand 0.16–0.23, shop 0.16–0.25) → context token은 실제로 사용됨.
      - Linear probe(test): 챔피언 upcoming_boss `0.6307` (maj `0.1016`), active_boss `0.9414` (maj `0.8988`), has_xmult `0.8869` (maj `0.6014`), dominant_suit `0.376` (maj `0.3861`, majority 미달), phase `0.9261`. `ctx_lr5e5`는 upcoming_boss `0.556`, has_xmult `0.8303`, active_boss `0.9286`로 **학습 후 context 정보 선형 디코딩이 오히려 저하**.
      - Gradient: 챔피언 `cos(g_pi,g_v)=0.0671`, `||g_v||/||g_pi||=0.3302`, `cos(g_pi,g_ent)=-0.1018`, shop/combat cos mean `-0.0102`, norm ratio `1.0755`; ctx_lr5e5 `cos(pi,v)=-0.0252`, ratio `0.2837`, shop/combat cos `0.0348`, shop/combat norm `0.826/1.441`. **Critic 간섭 조건(cos<-0.1 & norm ratio>3) 미충족 → vf_coef 축소/Critic 분리 불필요; 병목은 저랭크 표현과 context 활용 저하.**
    - **stop-on-win 옵션 구현·검증 (2026-12-18)**: Ante 8 보스 클리어(`won && !prev_won`) 시점에 episode를 종료해 Endless(Ante 9+)를 제거하는 옵션을 `--stop-on-win`(기본 off)으로 추가.
      - Rust: `HybridEnvCore`/`HybridVecEnvCore`에 `stop_on_win` 전달, 승리 전이에서 `advance_env_auto_steps` 생략 및 `done = GameOver || (stop_on_win && won_transition)`; `eval_arena.rs` `ArenaCfg`/`EvalSlot`/`NativeEvalArenaCore`에 `stop_on_win` 추가, `prepare_decision`이 `won` 시 break하고 `finish_current_game` softlock 판정에서 stop-on-win 종료를 제외. PyO3 `NativeHybridVecEnv`/`NativeEvalArena` 기본값 `stop_on_win=false`.
      - Python: `RustHybridVecEnv`, `NativeTokenRolloutState`/`collect_rollout_native`, `train_token_ppo.py`(`--stage critic/ppo`), `eval_token_transformer.py`, `diagnose_token_representation.py`, `native_ppo_arena.py`에 플래그 전달 및 결과 JSON 메타 기록. `diagnose_token_representation.py` 신규 진단 스크립트 포함.
      - **동일 챔피언 500+500 flag off/on 검증**: Fixed(FSD_BENCH_0..499) off **420/500 (84.0%, ante 8.936, mean_steps 273.4, elapsed 57.41s)** vs on **420/500 (84.0%, ante 8.136, mean_steps 215.8, elapsed 47.15s)** — seed별 win map 100% 동일, steps `-57.6 (-21.1%)`, elapsed `-17.9%`. Blind(BLIND_GEN333_0..499) off **411/500 (82.2%, ante 8.906, 271.9 steps, 57.25s)** vs on **411/500 (82.2%, ante 8.094, 215.4 steps, 46.89s)** — win map 100% 동일, steps `-56.5 (-20.8%)`, elapsed `-18.1%`. 양쪽 모두 `softlocks 0`, `refused 0`, `trunc 0`, p95 `29.0–29.5ms`. 승리 런 ante 분포 off `{8:54,9:...,10:...,11:...,12:2}` → on `{8:54,9:366}`(Fixed)/`{8:54,9:357}`(Blind)로 Endless 제거 확인. 재빌드 후 Fixed off/on 재검증도 win map 100% 동일(420/420, p95 21.5/22.1ms).
      - 검증: `cargo fmt --check`/`clippy -D warnings`/`cargo test --workspace` 통과(stop-on-win Rust unit tests 2종 포함), PyTorch/Rust 42 tests 통과(신규 Python constructor/collector tests 포함), 경량 가상환경 비-Torch 79 tests 통과(46 skipped).
    - **Critic warm-up 정리·검증 (2026-12-18)**: `--stage critic`에서 `make_teacher` MLP teacher 의존성을 제거하고 `--kl-anchor-checkpoint` 또는 frozen self-anchor만 사용하도록 변경. `value_head`만 학습하며 actor hash 불변, `stats` 스냅샷 및 `distill.value_mean/value_std` IEEE-754 bit-identical을 assertion으로 강제.
      - 47-token init 3-cycle warm-up(`--kl-anchor-checkpoint`=44-token 챔피언, stop-on-win): 38/237/117 eps, trunc 0, refused 0, actor hash unchanged, EV `0.7739→0.7839`, `0.8611→0.8672`, `0.8601→0.8634`, MSE `0.1236→0.1180`, `0.1087→0.1020`, `0.0996→0.0970`; `value_mean` bits `0x1.7a68540000000p+7`, `value_std` bits `0x1.7cc6840000000p+6` 전후 동일.
      - Self-anchor(무 anchor) smoke도 통과(1 cycle, actor unchanged, stats scale bit-identical, EV 0.7896→0.7973). `stats.value_mean=189.20376586914062`, `value_std=95.19386291503906` 보존.
      - 다음 단일 변수: stop-on-win + 후반 비중 조정 stratified hard-seeds(ante1–4 20–25% / 5–6 25% / 7–8 50–55%)로 47-token/4L online PPO 스크리닝.
    - **47-token 스케일·SNR·voucher/tag sparsity 오프라인 진단 (2026-12-18)**: `scripts/diagnose_token_representation.py`에 3개 측정 추가(`39937d4`), `ctx_step7_critic_stopwin.pt`를 `TOKEN_DIAG_SCALE_` 24판 완료(4,477 decisions, stop-on-win, 22/24승)에서 측정.
      - Pre-layer0 `proj(x)+type_emb` L2 norm(valid token): mean `18.31(global)~23.60(hand_levels)`로 최대/최소 **1.29×**; p95 `19.95~24.06`, max `21.00~24.27`. 그룹 간 평균 격차 2–3× 이내이며 global max 이상치 없음.
      - 실제 layer0 입력(type+pos+cat 포함) L2: mean `18.31(global)~34.05(hand)` **1.86×**; p95 최대 `36.66`, max 최대 `46.23`(상한/하한 비 ~2.9×)로 5× 이상 불균형 없음.
      - SNR `||std_dim(proj(x))||_2 / ||type_emb||_2`(type_emb norm `14.77~17.46`): global `0.768`, boss `0.649`, hand `0.662`, shop `0.494`, jokers `0.478`, hand_levels `0.466`; consumables `0.0056`, pack `0.0000`, deck_summary `0.0906`로 0.1 미만. (참고: elementwise scalar std/type norm은 LayerNorm 정규화 영향으로 전 그룹 `0.057~0.070`.) → **그룹 norm 자체는 균형(1.29–1.86×)이므로 3단계에서 조건부 LayerNorm은 당장 불필요**; consumables/pack은 원 피처가 거의 상수이고 deck_summary는 변화 폭이 작은 것이 원인.
      - Raw global(177) sparsity(4,477 steps): vouchers `[80:112]` all-zero **30.53%**, 평균 활성 `1.64` (p95 `4`, max `6`, 활성 시 평균 `2.36`); blind_tags slots `[112:114]` all-zero **0%**, 평균 활성 `2.0`(항상 채워짐); held_tags summary `[170:176]` all-zero **95.38%**, 활성 스텝 4.62%(활성 시 평균 `2.05`) → 3단계 all-zero pad mask는 vouchers에서 ~30.5% 작동하고, tags 토큰은 held_tags 단독이 아니라 blind_tags skip preview를 포함하므로 마스킹은 두 구성요소가 모두 비었을 때만 작동하도록 설계해야 함.
    - **47-token stop-on-win stratified hard-seed 2종 + latehs 챔피언 승격 (2026-12-18)**: 둘 다 init=`entity_token_4l_ctx_step7_critic_stopwin.pt`, frozen anchor=4L lr1e4 챔피언(82.7%), `--stop-on-win --lr 5e-5`, 153 cycles, `n_envs=256, n_threads=10, tok 10, minibatch 8192, epochs 4, beta0=0.03`.
      - **oldhs**(`stratified_300.txt`, ante1–4 40%): rollout 26,466 eps / 18,214승(68.8%), EV mean `0.8836`/last `0.9034`, approx_kl mean `0.00340`, anchor KL last `0.1076`, token trunc 420(hand). 500+500 **837/1000 (83.7%)** — Fixed 413/500 (82.6%) / Blind 424/500 (84.8%); 챔피언 500+500(831/1000: Fixed 420, Blind 411) 대비 Fixed `p=0.5250`, Blind `p=0.2031`, pooled `p=0.7079` → 유의 개선 없음.
      - **latehs**(`stratified_late_300.txt`, ante1–4 24% / 5–6 25% / 7–8 51%): rollout 26,258 eps / 18,345승(69.9%), max steps 340, EV mean `0.8930`/last `0.8977`, approx_kl mean `0.00343`, anchor KL last `0.1155`, shop KL last `0.1520`, token trunc **0**. 500+500 **846/1000 (84.6%)** — Fixed 428/500 (85.6%) / Blind 418/500 (83.6%); 챔피언 대비 Fixed `p=0.4505`, Blind `p=0.5341`.
      - **1000+1000 (seeds 0..999)**: Fixed **856/1000 (85.60%)** vs 챔피언 834/1000 (83.40%) `p=0.1070`; Blind **830/1000 (83.00%)** vs 820/1000 (82.00%) `p=0.5183`; pooled **1686/2000 (84.30%)** vs 1654/2000 (82.70%) `p=0.1041` (cand_only 198 / champ_only 166). SLA 전부 `softlocks 0`, `refused 0`, `trunc 0`, `max_logit_diff 0.0`, p95 `20.27–22.09ms`.
      - **확장 1000+1000 (fresh seeds 1000..1999)**: latehs Fixed 823/1000 (82.3%) vs champ 809 (80.9%) `p=0.3405`; Blind 842/1000 (84.2%) vs 820 (82.0%) `p=0.1152`; pooled 1665/2000 vs 1629/2000 `p=0.0664`. 누적 **2000+2000**: Fixed **1679/2000 (83.95%)** vs 1643 (82.15%) `p=0.06345`; Blind **1672/2000 (83.60%)** vs 1640 (82.00%) `p=0.10787`; pooled **3351/4000 (83.78%)** vs 3283/4000 (82.08%), `+398 / -330`, **McNemar p=0.01297**, paired diff **+1.70pp** (95% CI `[+0.38, +3.02]pp`). 두 독립 1000+1000 모두 양의 방향, Fixed/Blind 양쪽 비하락.
      - **분포/지표**: 누적 2000+2000 latehs 사망 ante1–2 **147건**(Fixed 74 / Blind 70) vs champ 186건(Fixed 95 / Blind 91) → 초반 생존 개선. ante7 225 vs 224, ante8 5 vs 5로 후반 퇴행 없음. top killer latehs The Wall 82 / The Needle 68 / The Mouth 48, champ The Needle 89 / The Wall 62 / The Mouth 49. `missed_oneshot_clear_rate_pct` 3.59/3.65 (champ 9.30/9.52), `unused_consumables_at_death_avg` 0.010/0.015 (champ 0.037/0.022), 상점 exit$ 28.66/28.27 vs 28.58/28.65, rerolls/run 16.14/16.16 vs 15.60/15.22.
      - **승격 판정**: 1차 1000+1000은 p=0.104로 단독 미달이었으나, fresh 1000+1000 확장에서도 동일 방향(+36승)이 재현되어 누적 2000+2000 paired **p=0.013 < 0.05**, Fixed/Blind 비하락, SLA 통과. **`artifacts/entity_token_4l_ctx_step8_stopwin_latehs_lr5e5.pt`를 새 47-token 챔피언(83.78%, 4000판) 및 Moving KL Anchor로 승격**한다. `oldhs`는 기각.
      - **다음 단계**: 47-token 후속 Moving Anchor 라운드보다, 초반 economy/voucher·tag 판단 개선을 목표로 **3단계 49-token(`entity_token_v3`) append 전용 확장**(slot 47 vouchers / slot 48 tags, all-zero pad_mask, truncation 10-group 동기화)으로 진입한다. latehs 챔피언에서 `context_fuse` 신규 2토큰 zero-init function-preserving expansion → 500+500 sanity → 5–10 cycle 2차 표현 진단 → frozen self-anchor(latehs) + stop-on-win + latehs stratified hard-seeds로 online PPO.
    - **3단계 49-token(`entity_token_v3`) 구현·expansion 검증 (2026-12-18)**:
      - Python `token_encoder.py` / Rust `token_encoder.rs`: append 전용 10-group layout(`TOKEN_SEQ_LEN=49, ENTITY_SLOTS=48, GROUP_FLAT_DIM=584, GROUP_FLAT_OFFSETS=[0,128,228,232,296,331,395,455,503,536,584]`). slot 47 `[VOUCHERS]`=`used_vouchers` 32 multi-hot + `min(2.0, count/8.0)` (`VOUCHER_FEAT_DIM=33`), slot 48 `[TAGS]`=`held_tags` 24 + `blind_tags` skip preview 24 multi-hot (`TAG_FEAT_DIM=48`). 각 토큰은 소스 필드가 모두 비었을 때(`has_any==0`)만 `pad_mask=True`(all-zero)로 마스킹하며, Rust/Python 모두 동일 규칙. `obs_version="entity_token_v3"`. truncation 카운터/JSON 10-group 동기화.
      - `token_model.py`: `context_fuse` 입력에서 `ctx_out * (~full_pad_mask)`로 masked context token 출력을 0-마스킹; legacy 44/47-token config(8 groups·3 context)는 그대로 로드 가능.
      - `scripts/expand_token_context_tokens.py`: append-only 일반화(기존 context 컬럼 위치 매핑 복사 + bias 복사 + 신규 vouchers/tags 컬럼 zero-init). `artifacts/entity_token_4l_ctx_step9_v3_latehs_init.pt`(params 3,772,087, copied 117 / initialized 13) 생성; synthetic `max_abs_diff 3.81e-6`, fixture `1.91e-6`.
      - 49-token init sanity(dual-gate, stop-on-win): Fixed(FSD_BENCH_0..499) **428/500 (85.6%, ante 8.264, p95 7.36ms)** / Blind(BLIND_GEN333_0..499) **418/500 (83.6%, ante 8.208, p95 7.37ms)** — latehs 47-token 챔피언 500+500과 동일, 10-group truncation 전부 0, softlocks 0, refused 0, `max_logit_diff 0.0`.
      - 검증: `cargo fmt --check` · `clippy -D warnings` · `cargo test --workspace` 통과; PyTorch/Rust token parity·collector·online **37 tests** 통과(신규 masked context zero-flow forward test, vouchers/tags populated·partial masking Rust parity test 포함).
    - **49-token 10-cycle 스크리닝 + 2차 표현·그래디언트 진단 (2026-12-18)**: `entity_token_4l_ctx_step9_v3_latehs_init.pt`에서 frozen 47-token latehs anchor(`kl_beta0=0.03, decay_fraction=10.0, hard_cutoff=1.0`), latehs hard-seeds 300, stop-on-win, `n_envs=256, n_threads=10, rollout=32768, minibatch=8192, epochs=4, ppo-total-cycles=2000`으로 `lr 5e-5`(TOKEN_TRAIN_V3A_) / `lr 7.5e-5`(TOKEN_TRAIN_V3B_) 두 팔을 10 cycles(각 187s, trunc 0, refused 0) 실행.
      - **lr 5e-5**: approx_kl mean `0.00433`/last `0.00428`, anchor kl_t1 last `0.0375`, EV mean `0.8807`/last `0.8818`, shop KL last `0.0473`, entropy mean `-1.118`. 500+500 **838/1000 (83.8%)** — Fixed **424/500 (84.8%, ante 8.178, p95 10.49ms)** / Blind **414/500 (82.8%, ante 8.144, p95 10.20ms)**; init 대비 pooled McNemar `p=0.5543`(66/74), Fixed/Blind 각 `p=0.7202`. SLA 0, trunc 0, `max_logit_diff 0.0`.
      - **lr 7.5e-5**: approx_kl mean `0.00616`/last `0.00548`, anchor kl_t1 last `0.0458`, EV mean `0.8880`/last `0.8963`, shop KL last `0.0579`, entropy mean `-1.117`. 500+500 **817/1000 (81.7%)** — Fixed **413/500 (82.6%)** / Blind **404/500 (80.8%)**; init 대비 pooled McNemar **`p=0.0270` 회귀**(66/95) → **기각**. lr 5e-5 팔 채택 후 153 cycles continuation.
      - **2차 진단(16 games, `TOKEN_DIAG_5E5_`/`TOKEN_DIAG_7P5_`, grad 8192 transitions)**:
        - Context 토큰 post-trunk norm(init→lr5e-5/lr7.5e-5): vouchers `110.1→66.2/55.7`, tags `53.6→49.1/46.2`(기존 boss/hand_levels/deck_summary `35.9–41.3`). masked fraction vouchers `0.435→0.222/0.317`, tags/기존 context 모두 `0.0`(blind_tags가 항상 채워져 tags는 all-zero가 되지 않음).
        - `context_fuse` 기여 norm: vouchers init `0.000→2.203/2.231`, tags `0.000→1.356/1.571`; 기존 boss `4.06/3.77`, hand_levels `4.08/3.74`, deck_summary `3.65/3.85`. `fuse_slice` policy-gradient norm(lr5e-5): boss `0.294`, hand_levels `0.302`, deck_summary `0.245`, vouchers **`0.417` (1.40×)**, tags **`0.433` (1.45×)**; group_proj grad는 vouchers `0.010` (0.23×), tags `0.021` (0.49×) → **10× 편중 기준 미충족(균형)**. init에서는 신규 `context_fuse` 컬럼 zero-init로 group_proj grad가 0이지만 fuse-slice grad는 vouchers `0.188` (0.69×) / tags `0.339` (1.25×)로 step 0부터 gradient 존재.
        - Attention(최종 레이어): context token query 질량은 jokers 중심(`~0.53–0.63`), global `0.04–0.18`, hand `0.15–0.21`; BlindSelect·tags-present 조건(403/395 rows)에서 tags query는 global `0.31`/jokers `0.69`, entropy `0.047–0.070`, vouchers query는 jokers `0.87–0.92`, entropy `0.027–0.035` → `[TAGS]`/`[VOUCHERS]`가 BlindSelect에서 실제 readout에 반영.
        - Linear probe(test, disjoint arena): lr5e-5 upcoming_boss `0.8409` (majority `0.072`), has_xmult_joker `0.9588` (`0.5617`), active_boss `0.9362` (`0.9005`), dominant suit `0.6289` (`0.6283`), phase `0.989`; lr7.5e-5 upcoming_boss `0.7425`, has_xmult `0.8440` — lr5e-5가 표현 품질 우위. Readout erank `30.22→36.60/35.08` (PR `15.11→17.13/15.29`, top10E `0.648→0.596/0.597`).
        - Gradient: lr5e-5 `cos(g_pi,g_v)=-0.0992`, `||g_v||/||g_pi||=0.2554`, `cos(g_pi,g_ent)=0.0434`, `norm_kl=0.0280`; Critic 간섭 조건(cos<-0.1 & ratio>3) 미충족. lr7.5e-5 `cos=0.0609`, ratio `0.2493`.
      - **진행**: lr5e-5 체크포인트를 153 cycles까지 continuation(`TOKEN_TRAIN_V3A_`, ppo_cycle 10부터 재개, `lr5e5_c153`), 완료 후 500+500 스크리닝 → 통과 시 1000+1000 paired gate(McNemar p<0.05, Fixed/Blind 비하락, SLA)로 49-token 챔피언 승격·Moving KL Anchor 교체 판정.
    - **49-token lr 5e-5 153-cycle continuation 결과 (2026-12-18)**: `entity_token_4l_ctx_step9_v3_latehs_init.pt`에서 이어서 `ppo_cycle=10`부터 143 cycles 추가(`TOKEN_TRAIN_V3A_`, 24,524 episodes, 1701s, trunc 0, refused 0).
      - 학습 다이내믹스: stochastic win **72.29%**(latehs 47-token 69.86% 대비 상승), approx_kl mean `0.0041`/last `0.0040`, clip mean `0.0350`, EV mean `0.9013`/last `0.8974`, MSE mean `0.0605`, anchor `kl_t1` mean `0.0851`/last `0.0960`/max `0.1089`(latehs last `0.1155`), `kl_t15` last `0.1245`, entropy mean `-1.1059`/last `-1.1570`.
      - 500+500 평가(`FSD_BENCH_0..499` / `BLIND_GEN333_0..499`, solo dual-gate, stop-on-win): **831/1000 (83.1%)** — Fixed **415/500 (83.0%, ante 8.186, p50 4.56ms, p95 7.35ms)** / Blind **416/500 (83.2%, ante 8.214, p50 4.42ms, p95 4.89ms)**; SLA `softlocks 0`, `refused 0`, trunc 0, `max_logit_diff 0.0`.
      - Paired McNemar(동일 시드): vs init(846/1000) pooled cand_only 79 / init_only 94, diff `-1.5pp`, **p=0.2871** (Fixed 40/53 `p=0.2132` / Blind 39/41 `p=0.9111`); vs 10-cycle lr5e-5(838/1000) 78/85 `p=0.6385`; vs lr7.5e-5 10-cycle(817/1000) 97/83 `p=0.3326`. → 통계적으로 무해·동등하나 **개선 신호 없음, 47-token latehs 챔피언(83.78%, 4000판) 및 49-token init을 넘지 못해 승격 보류**.
      - 사망 ante 분포(Fixed / Blind): c153 `a1 12/10, a2 11/11, a3 2/4, a4 8/3, a5 12/9, a6 12/17, a7 27/29, a8 1/1` — 초반(1–2) **23/21**(init 17/19 대비 +6/+2), ante7 **27/29**(init 24/29). 10-cycle latehs 팔에서 보였던 ante7 감소(21/22)는 153 cycles 후 사라지고 초반 퇴행만 남음. Top killers Fixed `The Wall 9 / The Needle 7 / The Eye 6 / The Water 6`, Blind `The Needle 14 / The Wall 9 / The Water 8`. 학습 시 hard-seed stochastic win은 올랐으나 arena 승률은 내려가 **latehs 고정 hard-seed 분포 과적합/드리프트** 정황.
      - **판정·다음 arm**: 47-token latehs 챔피언 유지(Moving KL Anchor 유지), 49-token 승격 보류. 다음 단일 변수는 **균형 stratified hard-seeds 95/75/130**(초반 31.7% / 중반 25% / 후반 43.3%; `artifacts/hard_seeds_entity_token_4l_stratified_balanced_300.txt` — old 120/80/100 + late 72/75/153의 stratum별 합집합 120/82/154에서 고정 RNG로 95/75/130 샘플, 전부 `TOKEN_TRAIN_` 학습 전용 300개 unique, old overlap 252 / late overlap 258). `entity_token_4l_ctx_step9_v3_latehs_init.pt`에서 lr `5e-5`, frozen 47-token latehs anchor, `TOKEN_TRAIN_V3BAL_`, 153 cycles로 실행(`artifacts/entity_token_4l_ctx_step9_v3_balanced_lr5e5_c153.pt`) → 완료 후 동일 500+500으로 ante1–2 및 ante7 변화 확인.
    - **49-token 균형 stratified hard-seed(95/75/130) 153-cycle 결과 (2026-12-18)**: init=`entity_token_4l_ctx_step9_v3_latehs_init.pt`, frozen anchor=47-token latehs 챔피언, `hard_seeds_entity_token_4l_stratified_balanced_300.txt`(old/late stratum 합집합 120/82/154 → 95/75/130, `TOKEN_TRAIN_` 전용 300 unique, old overlap 252 / late overlap 258, 이전 5개 run 누적 노출 평균 57.0회/시드·최대 98회), lr `5e-5`, `TOKEN_TRAIN_V3BAL_`, 153 cycles, 26,619 episodes, 1,818s, trunc 0, refused 0.
      - 학습: hard-seed win `61.54%` / fresh-seed win `74.65%` / overall `71.38%`(c153 72.29%, latehs_v2 69.86%), hard seed 300개 전부 노출(이번 run 평균 22.2회/최대 38회); approx_kl mean `0.0040`/last `0.0037`, EV mean `0.8915`/last `0.8820`, anchor `kl_t1` mean `0.0757`/last `0.0922`/max `0.0993`, entropy mean `-1.1165`.
      - 500+500: **846/1000 (84.6%)** — Fixed **418/500 (83.6%, ante 8.128, p50 4.50ms, p95 7.20ms)** / Blind **428/500 (85.6%, ante 8.242, p50 4.46ms, p95 5.27ms)**; SLA·trunc 0, `max_logit_diff 0.0`. **Blind500 85.6%는 49/47-token 계열 최고치**.
      - Paired McNemar: vs init(846) pooled cand_only 88 / init_only 88 **diff 0.0pp, p=1.000** (Fixed 38/48 -2.0pp `p=0.3318` / Blind 50/40 +2.0pp `p=0.3428`); vs c10(838) 76/68 `p=0.5598`; vs c153(831) 91/76 `p=0.2786`. → **총합은 init과 정확히 동일, Fixed↓/Blind↑ 상쇄로 유의 개선 없음 → 승격 보류**.
      - 사망 ante: Fixed `a1 17, a2 8, a3 3, a4 5, a5 15, a6 8, a7 25, a8 1`(early 25 vs init 17, a7 25 vs 24); Blind `a1 15, a2 7, a3 6, a4 2, a5 10, a6 11, a7 21, a8 0`(early 22 vs init 19, **a7 21 vs init 29, -8**). Top killers Fixed `The Needle 10 / The Mouth 8 / The Wall 8`, Blind `The Mouth 9 / The Needle 9 / The Manacle 7`. 균형 비율은 Blind 후반(ante7)을 다소 회복시켰으나 초반(ante1–2) 퇴행은 남고 Fixed에서 상쇄됨. hard-seed 승률이 가장 높았던 c153이 arena 최저(83.1%)였고 balanced가 총합 최고(84.6%)여서 **학습 rollout 승률과 arena 승률의 괴리(고정 시드 반복/드리프트)가 재확인**됨.
      - **다음 단일 변수**: hard-seed 0% 신규 시드 대조군(코드 수정 0). `--hard-seeds` 제거, 새로운 `TOKEN_TRAIN_V3FRESH_` prefix로 init=`step9_v3_latehs_init.pt`에서 lr `5e-5`, frozen 47-token latehs anchor, 153 cycles 실행(`artifacts/entity_token_4l_ctx_step9_v3_fresh0_lr5e5_c153.pt`) → 고정 300-시드 반복 암기 가설을 직접 검증. 완료 후 동일 500+500으로 init/balanced/c153과 비교.
    - **49-token hard-seed 0% 신규 시드 대조군(fresh0) 153-cycle 결과 (2026-12-18)**: init=`entity_token_4l_ctx_step9_v3_latehs_init.pt`, frozen anchor=47-token latehs 챔피언, `--hard-seeds` 생략(전 rollout 시드 신규 생성), `TOKEN_TRAIN_V3FRESH_`, lr `5e-5`, 153 cycles, 26,951 episodes(전부 fresh), 1,836s, trunc 0, refused 0.
      - 학습: fresh-seed stochastic win **74.84%**(balanced generated 74.65%, balanced hard 61.54%/overall 71.38% 대비 +0.19pp), hard 0%, approx_kl mean `0.0039`/last `0.0038`, EV mean `0.7201`/last `0.7339`, cell_weighted_ev pre/post `0.7339→0.7564`(balanced `0.7394→0.7581`), anchor `kl_t1` last `0.0947`.
      - 500+500 평가(`FSD_BENCH_0..499` / `BLIND_GEN333_0..499`, solo dual-gate, stop-on-win): **855/1000 (85.5%)** — Fixed **430/500 (86.0%, ante 8.294, steps 209.8, p50 4.47ms, p95 5.41ms)** / Blind **425/500 (85.0%, ante 8.266, steps 209.1, p50 4.45ms, p95 5.35ms)**; SLA `softlocks 0`, `refused 0`, trunc 0, `max_logit_diff 0.0`. *(초기 실행에서 `--stop-on-win` 누락으로 Endless ante 9–12까지 진행됐으나, `--stop-on-win` 재실행에서 승수 430/425 동일·지표만 정규화됨.)*
      - Paired McNemar(동일 시드): vs init(846) pooled cand_only `85` / init_only `76`, diff **+0.9pp**, `p=0.5285` (Fixed 37/35 `p=0.9063` / Blind 48/41 `p=0.5250`); vs balanced(846) 90/81, diff +0.9pp `p=0.5408` (Fixed 50/38 `p=0.2408` / Blind 40/43 `p=0.8264`); vs c153 continuation(831) 90/66, diff +2.4pp `p=0.0652`; vs c10(838) 84/67 `p=0.1927`. → **500+500 추세 최고치(85.5%, Fixed 86.0%)이나 paired 유의성(p<0.05) 미달 → 승격 보류, 47-token latehs 챔피언·Moving KL Anchor 유지**.
      - 사망 ante(Fixed / Blind): `a1 8/13, a2 10/8, a3 6/3, a4 4/4, a5 9/9, a6 11/15, a7 19/22, a8 3/1` — 초반(1–2) **18/21**(balanced 25/22, init 17/19), ante7 **19/22**(balanced 25/21, init 24/29). Top killers Fixed `The Wall 8 / The Needle 6 / The Mouth 5 / The Water 5`, Blind `The Needle 11 / The Water 9 / The Wall 6 / The Mouth 5`.
      - **판정**: hard-seed 반복을 제거해도 arena 승률은 balanced 대비 +0.9pp(유의차 없음)·학습 fresh 승률은 +0.2pp로 사실상 동일 → **고정 hard-seed 반복이 arena 병목이라는 가설은 기각(중립)**. 향후 arm은 hard-seed 없이 fresh-only rollout을 기본으로 유지. 다음은 합의된 순서대로 ① 솔버 3종 패치 무재학습 1000+1000 A/B(flush-draw `cnt==4` + flush 후보 점수 > expected_score, 사이드 페어 보호, Mouth/Eye `expected_score==0.0 && can_discard` 가드) → ② `deck_summary` 48→64 파생 피처 확장 + PPO → ③ 솔버 2차 A/B(클리어 후보 Gold/Blue/Steel 보존 tie-break + 비클리어 정크 끼워 내기).
      - **진단 메모(무재학습 솔버 3종 패치 근거)**: `choose_discard_indices` flush-draw 모드가 `cnt>=4`(이미 완성된 Flush 포함) + `expected_score < remaining/hands_left`만 확인해 `keep_play` 카드를 off-suit 필터에서 제외하지 않음 → The Needle 149(다이아 5~6장, Pair Lv.10 17,220 vs Flush 6,300)에서 Pair 카드를 버리는 버그 확인. `smart_discard_indices` on-pace fallback은 non-play 카드를 최대 5장 discard하며 사이드 페어/트립 보호 없음. `snapshot.round_played_hands`에서 The Mouth lock 족보를 읽을 수 있고, `combat.expected_score==0.0 && can_discard` 가드(Mouth/Eye 공통)는 Rust `crates/balatro-core/src/encoder.rs`와 Python `encoder.py` 양쪽에 동일 적용 필요. `SwapJokersRight` macro 5가 0회인 것은 `hybrid_env.rs:120-146`/`:423`/`:639` 및 `eval_arena.rs:286-296`에서 `sol.joker_swaps`를 자동 적용하기 때문(정상, 중복 액션 마스킹).

    - **솔버 3종 패치 무재학습 1000+1000 A/B 결과 (2026-12-18)**: 구현 = (a) `choose_discard_indices` flush-draw를 동률 최대 문양 count `==4` + flush/현재 족보 base ratio 보정 예상 점수가 `expected_score`보다 엄격히 클 때만 발동(또한 `find_straight_draw_mask`가 첫 4-rank 창 대신 최다 rank 창 선택), (b) `choose_discard_indices`/`smart_discard_indices` 후보 및 on-pace fallback에서 사이드 페어/트립(`rank_counts>=2`, Purple Seal 제외) 보호(비페어 정크가 있을 때만), (c) `round_played_hands`로 The Mouth lock 족보를 읽어 lock-aware discard(Flush/Straight/rank 계열), (d) Rust `encoder.rs` + Python `encoder.py` 동시 `expected_score <= 0.0` 시 `PlayHand` 마스킹(무효 discard 불가 시 `PlayHand` 유지), Rust unit test 3종 + Python parity test 추가. `_native.abi3.so`/`balatro-infer` release 재빌드, `cargo fmt/clippy/test --workspace`(14 infer/12 core + parity) 및 Python parity/token/smoke 29 tests 통과.
      - 동일 체크포인트·동일 시드(`FSD_BENCH_0..999` / `BLIND_GEN333_0..999`, stop-on-win) pre(패치 전) → post(패치 후):
        - **fresh0**: Fixed `861 → 868` (86.8%, ante 8.282→8.375), Blind `855 → 860` (86.0%, ante 8.244→8.292), pooled `1716 → 1728` (**+0.6pp**), paired `86/98`, `p=0.4175` (Fixed 48/55 p=0.5546 / Blind 38/43 p=0.6570).
        - **init(47-token latehs와 함수 동일)**: Fixed `856 → 867` (86.7%, ante 8.268→8.312), Blind `830 → 835` (83.5%, ante 8.194→8.206), pooled `1686 → 1702` (**+0.8pp**), paired `78/94`, `p=0.2527` (Fixed 37/48 p=0.2780 / Blind 41/46 p=0.6683).
        - **47-token latehs 챔피언 post-solver 직접 평가**: Fixed `867` / Blind `835` = `1702/2000` (init post와 완전 동일 outcome → 49→47 function-preserving parity 재확인).
      - SLA/안정성: 전 4개 post 평가 `softlocks 0`, `refused 0`, truncated 0, `max_logit_diff 0.0`, p95 4.8–7.0ms. The Mouth 사망이 fresh0 top-5에서 이탈(Fixed 12→≤6, Blind 8→≤6); The Needle은 fresh0 Fixed 14→17 / Blind 19→17, ante1–2 사망 fresh0 Fixed 41→26, Blind 43→39로 초반 개선. (telemetry `zero_score_discard_waste_rate_pct`는 41.6%→46.0%로 상승했으나 lock 상태에서 discard가 강제되는 정책을 반영하는 지표로 승률/SLA 영향 없음.)
      - **판정**: 세 패치 묶음은 두 체크포인트·두 gate 모두에서 방향 일관(+0.6~0.8pp, 유의성은 미달)이며 SLA 회귀 0 → **채택·유지(`b0a8a4e`)**. 후보 **fresh0 post-solver = 1728/2000 (86.4%)**: historical 47-token latehs baseline(1686/2000) 대비 pooled `135/177`, **+2.1pp, p=0.0201** (Fixed +1.2pp p=0.3875 / Blind +3.0pp p=0.0176)로 historical baseline 대비 p<0.05를 넘었으나, **동일 신 solver로 재평가한 챔피언(latehs post 1702/2000) 대비로는 +1.3pp, `138/164`, p=0.1501 (Fixed +0.1pp p=1.0000 / Blind +2.5pp p=0.0520)**로 유의성 미달 → **공정 비교 기준으로 챔피언 승격·Moving KL Anchor 교체는 보류**(47-token latehs 유지), fresh0는 최강 후보로 보존. 다음 합의 순서 ② **`deck_summary` 48→64 파생 피처 확장 + PPO** 진행.

    - **`deck_summary` 48→64 파생 피처 확장 (`entity_token_v4`) 구현·expansion 검증 (2026-12-18)**: 기존 48피처(0–47)는 그대로 유지하고 48–63에 16개 파생 피처를 추가했다. 48–51 완성 덱 지배 무늬 one-hot(동률 시 Hearts→Diamonds→Clubs→Spades 첫 인덱스), 52–55 각 무늬 비율의 균등 25% 대비 편차(`frac-0.25`), 56–58 완성 덱 무늬 비율 max/min/spread, 59 정규화 엔트로피(`-Σ p ln p / ln 4`, `[0,1]`), 60–62 잔여 드로우 더미 무늬 비율 max/min/spread, 63 잔여 드미 정규화 엔트로피. Rust `token_encoder.rs` + Python `token_encoder.py` 동시 구현, `GROUP_DIMS["deck_summary"]=64`, `GROUP_FLAT_OFFSETS=[0,128,228,232,296,331,395,455,519,552,600]`, `GROUP_FLAT_DIM=600`, `OBS_VERSION="entity_token_v4"`. Rust/Python bit-exact parity(fixtures·populated·skewed·teacher 150행) + 단위 테스트 통과, `_native.abi3.so`/`balatro-infer` 재빌드.
      - **하위호환**: `slice_token_inputs_for_model`(`token_online.py`)를 추가해 구 체크포인트 평가·anchor(`fill_anchor_logits`)·진단 스크립트가 현재 64차원 버퍼에서 legacy 그룹/슬롯/차원 prefix만 잘라 쓰도록 했다. 구 fresh0 49-token 체크포인트를 새 64차원 encoder로 500+500 재평가한 결과 1000+1000 post-solver의 seeds 0..499와 승패 불일치 **0** (Fixed 427, Blind 436).
      - **Function-preserving expansion**: `expand_token_context_tokens.py`에 그룹 입력 widening(구 컬럼 1:1 복사, 신규 16컬럼 zero-init)을 추가하고 fresh0 체크포인트에서 `entity_token_4l_ctx_step10_v4_deck64_fresh0_init.pt`를 생성. 검증 `forward max_abs_diff=0.0` / `fixture_max_abs_diff=0.0`, 파라미터 `3,776,183` (+4,096), expansion metadata `group_projs.7.0.weight[widened_in=48->64_zero_init_new_cols]`. 500+500 sanity 평가: Fixed **427/500 (85.4%, ante 8.332)** / Blind **436/500 (87.2%, ante 8.366)**, SLA `refused 0`, `softlocks 0`, trunc 0, `max_logit_diff 0.0`; 구 fresh0 legacy와 승패 불일치 0. 다음으로 frozen 47-token latehs anchor, fresh-seed rollout(`TOKEN_TRAIN_V4DECK64_`), lr `5e-5` 153 cycles PPO 진행.
    - **보류 카드 확정 — v5 `discard_value` combat 스칼라 2종 (2026-12-18)**: 차기 피처 확장 후보 설계를 `docs/HOLDCARD_V5_DISCARD_FEATURES.md`에 잠금. ① `best_discard_ev` = `smart_discard_indices` picks로 discard 후 hypergeometric closed-form 다음 턴 기대 점수 `min(2.0, ev/blind_chips)`, ② `discard_upgrade_prob` = 같은 조건에서 현재 `combat.expected_score` 초과 족보 달성 확률 `[0,1]`. 순수 추정 함수는 `balatro-solver`(목표 5–20µs, Game clone 반복 금지), `balatro-infer` 호출부에서 `CombatHint` 2필드로 전달, `deck_summary` **64→66**(dead 컬럼 64→80 금지) widening·zero-init expansion. Public-State-Only(snapshot 공개 필드만; RNG/드로우 순서 미참조), `discards_left==0`/빈 picks `(0,0)`, Banner/Green Joker 보수 보정, Mouth/Eye lock-aware 처리. **구현 보류 트리거**: 진행 중 v4(deck64) 153-cycle 평가 → 스테이징된 솔버 2차 패치 1000+1000 무재학습 A/B 완료 후, 합산 88–90% 근접 시 v5 없이 `SEALED_HOLDOUT2` → 상위 스테이크로 진행하고, 87–88%에서 Discard/PlayHand 오차가 남을 때만 v5 단일 변수로 투입한다.
      - **실행 순서·Gold Seal 메모 추가 (2026-12-18)**: 단일 변수 분리를 위해 deck64 c153 완료 직후 **재빌드 전에** 현재 binary로 deck64 500+500 → 1000+1000 평가를 먼저 끝내고(deck64 순수 효과), 그 후에만 2차 솔버 패치를 재빌드해 동일 체크포인트·시드로 1000+1000 무재학습 A/B(2차 솔버 순수 효과)를 수행한다. Gold Seal은 Discard 보호가 맞고(버리면 $3 상실), 추후 PlayHand 1-hand 클리어 tie-break에서는 Gold Enhancement/Blue Seal/Steel(held-in-hand 가치)과 달리 **플레이 hand에 포함(+$3 when scored)** 방향으로 구분한다. 미구현 설계 메모로 보류 카드에 기록.
    - **v4(deck64) c153 순수 평가 결과 (2026-12-18)**: 재빌드 전 binary(entity_token_v4 encoder + 솔버 1차 패치까지만)로 평가.
      - 500+500 추세: **861/1000 (86.1%)** — Fixed `FSD_BENCH_0..499` **428/500 (85.6%, ante 8.302, p95 7.54ms)** / Blind `BLIND_GEN333_0..499` **433/500 (86.6%, ante 8.364, p95 5.66ms)**.
      - 1000+1000 paired: **1707/2000 (85.35%)** — Fixed **860/1000 (86.0%, ante 8.333, p95 4.82ms)** / Blind **847/1000 (84.7%, ante 8.309, p95 6.45ms)**; SLA `softlocks 0`, `refused 0`, trunc 0, `max_logit_diff 0.0`.
      - Paired McNemar(동일 시드 0..999): vs fresh0 post-solver1 **1728/2000 (86.4%)** pooled `cand_only 132 / fresh0_only 153`, **-1.05pp, p=0.2361** (Fixed 68/76 `p=0.5598`, 860 vs 868 -0.8pp / Blind 64/77 `p=0.3122`, 847 vs 860 -1.3pp); vs 47-token latehs post-solver1 **1702/2000 (85.1%)** `160/155`, **+0.25pp, p=0.8217** (Fixed 67/74 `p=0.6135`, -0.7pp / Blind 93/81 `p=0.4044`, +1.2pp).
      - **판정**: deck64 c153은 fresh0 후보를 넘지 못하고(방향 -1.05pp, 유의차 없음) latehs 챔피언과도 통계적 동급 → **deck64 c153 승격 보류**. `deck_summary` 48→64 확장만으로는 arena 개선 신호 없음(fresh0 500+500 855/1000 및 post-solver 1000+1000 86.4% 유지). 최강 후보는 여전히 **fresh0 post-solver1 1728/2000 (86.4%)**, 챔피언은 47-token latehs(4000판 83.78%) 유지.
    - **읽기 전용 microbenchmark 3종 실측 (2026-12-18)**: 코드/체크포인트 수정 없이 4L v4 deck64 c153(MPS, bf16, `n_threads=10`, `torch_threads=10`)로 실측. 상세 표·판단은 [`docs/MICROBENCHMARK_V4_C153.md`](MICROBENCHMARK_V4_C153.md), 원본 JSON `artifacts/bench_cycle_v4_c153.json` / `bench_scaling_v4_c153.json` / `bench_compile_v4_c153.json`.
      - **1 cycle(32,768 steps, n_envs=256, steps/env=128) 분해 (post-eval every 5 가중)**: mb=4096 cycle **11.938s** = collect 2.787s(23.3%) + anchor fill 0.523s(4.4%) + metrics pre 0.609s(5.1%) + **PPO update 7.904s(66.2%)** + metrics post×1/5 0.116s(1.0%); mb=8192 cycle **11.626s** (PPO 7.592s, 65.3%). 실제 c153 로그 평균 ~11.89s/cycle과 일치.
        - Collect 내부: Rust env step **1.119s(38.2%)**, H2D 입력 0.629s(21.5%), MPS rollout forward synced 0.932s(31.8%; 내부 host dispatch 0.886s = **forward의 95.0%**, GPU wait ~0.012ms/batch → eager launch-bound), 기타 softmax/D2H/multinomial/buffer write ~0.25s(8.5%).
        - PPO update 내부(mb4096): backward **4.495s(56.0%)**, forward 2.580s(32.2%), minibatch H2D 0.246s(3.1%), clip+AdamW 0.542s(6.8%), loss/metrics ~0.16s. **eager/MPS fwd+bwd 절대 비중 = cycle의 59.3%(4096)/60.1%(8192)**.
      - **스케일링(GAE horizon, GPU/RAM/swap)**: 256×32,768 → collect 2.861s, cycle 11.925s, 2,748 steps/s, horizon 128; 512×32,768 → collect 1.910s, cycle **10.986s**, **2,983 steps/s(+8.5%)**, horizon 64; 1024×32,768 → collect 1.575s, cycle 10.618s, 3,086 steps/s(+12.3%) but **horizon 32로 권장 하한(>=64) 미달 부적격**; 512×65,536 → cycle 22.230s, 2,948 steps/s, horizon 128. 전 조합 MPS GPU util mean **87.8–89.5%**/max 100%, GPU power mean 57.6–63.6W(max 84.7–88.0W), chip power mean 129.7–142.5W(max 193.5–198.1W), process RSS peak 932–1,399MB, system RAM max 70.0–71.5GB, swap max **1.675GB(안전 예산 이내, +0.08GB)**, RAM pressure 16%. → 안전 가드레일 전부 통과.
      - **`torch.compile(MPS)`**: 동작 성공(오류 없음). Dynamo Graph Count 2 / **Graph Break 1** / Op Count 140; 유일 break는 `token_model.py:308` `with warnings.catch_warnings():`(`step_unsupported`) → 이를 제거하면 fullgraph 가능. Compiled vs eager: rollout forward bs256 6.145→5.020ms(**1.224×**, logits max diff 0.107, value 0.0045, argmax mismatch 0/256), bs512 9.185→7.811ms(**1.176×**, diff 0.163/0.0030, mismatch 0/512); PPO fwd+bwd bs4096 220.37→202.87ms(**1.086×**; fwd 1.15×, logits diff 0.127), bs8192 449.22→405.76ms(**1.107×**; fwd 1.131×, diff 0.351). 컴파일 비용 bs256 1.29s(warm)/3.81s(cold), bs512 2.57s, bs4096 first train step 5.34s, bs8192 0.53s(dynamic 재사용). 수치는 bit-exact 아님(bf16 lowering 차이) → SLA/승격 전 검증 필수.
      - **MLX 전환 판단**: fwd+bwd 59–60%·rollout forward 7.8%·anchor/pre/post ~10.4%·Rust env 9.4% 구조에서 compile 이론 이득은 cycle **~7–9%**에 그치고 GPU util 이미 88–90% 포화, compiled rollout도 dispatch 4.9–7.6ms로 host-bound 지속 → MLX 전면 전환은 **보류/비추천**; 단기 레버는 ① warnings context manager 제거 fullgraph + 수치검증된 compiled rollout/eval, ② 512×32,768(+8.5%, horizon 64 허용 시) 또는 PPO update/epochs 튜닝.
    - **2차 솔버 패치(무재학습 1000+1000 A/B) 결과 — 기각·롤백 (2026-12-18)**: 스테이징 패치(`is_discard_value_card`: m_steel/m_gold/Blue/Gold Seal 보호, clear-candidate tie-break, non-clear junk kick-out, value-only 최저 1장 희생)를 `cargo fmt --check` / `clippy -D warnings` / `cargo test --workspace`(13 core+17 infer+1 parity+5 solver+13 token parity 등 전부 통과) 후 release 재빌드해 동일 체크포인트·동일 시드 0..999로 pre(solver1) vs post(solver2) 재평가.
      - **deck64 c153**: Fixed 860→849 (86.0→84.9%; post-only/pre-only 7/18, **p=0.0433**), Blind 847→841 (84.7→84.1%; 9/15, p=0.3075), pooled 1707→1690 (85.35→84.50%; 16/33, **p=0.0213 유의 하락**).
      - **fresh0**: Fixed 868→863 (86.8→86.3%; 12/17, p=0.4583), Blind 860→860 (86.0→86.0%; 14/14, p=1.0000), pooled 1728→1723 (86.40→86.15%; 26/31, p=0.5966).
      - **47-token latehs(= 49-token v3 init와 function-preserving 동일)**: Fixed 867→865 (86.7→86.5%; 10/12, p=0.8318), Blind 835→832 (83.5→83.2%; 11/14, p=0.6900), pooled 1702→1697 (85.10→84.85%; 21/26, p=0.5601).
      - SLA: 전 8개 post 평가 `softlocks 0`, `refused 0`, trunc 0, `max_logit_diff 0.0`, p95 4.63–6.73ms. 방향은 4개 체크포인트 모두 비개선/악화(특히 deck64 Fixed 유의 하락).
      - **판정·조치**: 2차 솔버 패치는 **기각**. 패치 diff를 `artifacts/solver2_discard_value.patch`(286 lines)로 보존 후 `crates/balatro-infer/src/lib.rs`를 HEAD `55e94fa`(솔버 1차까지만)로 롤백·release 재빌드; 롤백 binary로 fresh0 Fixed1000 재검증 **868승(86.8%)·pre와 outcome 100% 동일**, worktree clean 확인. **현재 최강 후보 = fresh0 post-solver1 1728/2000 (86.4%)**, 챔피언 = 47-token latehs. 합산 86.15–86.4%로 **87–88%/88–90% 분기 미도달 → v5 구현 보류 유지, `SEALED_HOLDOUT2` 미개봉 유지**.
    - **v4 fresh0 self-anchor + solver1 + 512×32,768 153-cycle PPO 결과 — 신규 White Stake 챔피언 승격, `SEALED_HOLDOUT2` 보류 (2026-12-18)**:
      - **설정**: init=anchor=`artifacts/entity_token_4l_ctx_step10_v4_deck64_fresh0_init.pt`(v3 fresh0의 function-preserving v4 확장, `max_abs_diff=0.0`; v3 fresh0 직접 로드는 `deck_summary` 48 vs 64 shape mismatch로 실패), 현재 solver1 binary, fresh-only(`TOKEN_TRAIN_SELFANCHOR_S1_`, hard-seeds 없음), `n_envs=512`, `rollout=32,768`(steps/env=64), `lr=5e-5`, `minibatch=8192`, epochs 4, `beta0=0.03`(decay 10.0, hard cutoff 1.0), `--stop-on-win`, 153 cycles. 26,530 episodes, 1,722.7s(28.7min), refused 0, truncated 0, throughput avg 13,127 steps/s(11.6–15.5k), approx_kl mean 0.00439, teacher_kl_t1 0.00757→final 0.0928(peak 0.1019). 체크포인트 `artifacts/entity_token_4l_ctx_step10_v4_fresh0_selfanchor_solver1_512x32k_lr5e5_c153.pt`.
      - **post-eval(5 cycle 간격) 추이**: cycle 5 anchor self-copy 초기치(kl_t1 0.0250, top1 0.9201, student_entropy 0.6567, cell_ev 0.7982) 이후 KL은 완만히 상승해 cycle 120 0.0984 → final 0.0945, top1은 final 0.8430. **EV는 cycle 150에서 0.9357로 중간 피크**(final 0.9204), value_mse_norm도 cycle 150 0.0362 최저(final 0.0451). cell-weighted EV는 cycle 5 0.7982 → final 0.7459로 하락.
      - **500+500 추세**: **872/1000 (87.2%)** — Fixed `FSD_BENCH_0..499` **438/500 (87.6%, ante 8.376, p95 5.18ms)** / Blind `BLIND_GEN333_0..499` **434/500 (86.8%, ante 8.320, p95 5.83ms)**. vs fresh0 500+500(855/1000, 85.5%) pooled +1.7pp p=0.1927(Fixed +1.6pp p=0.3817 / Blind +1.8pp p=0.3912).
      - **1000+1000 paired**: **1740/2000 (87.0%)** — Fixed **868/1000 (86.8%, ante 8.358, p50 4.466ms, p95 4.840ms)** / Blind **872/1000 (87.2%, ante 8.339, p50 4.473ms, p95 4.884ms)**; SLA `softlocks 0`, `refused 0`, truncated 0, `max_logit_diff 0.0`, truncation total 0.
      - **Paired McNemar(동일 시드 0..999)**: vs 챔피언 baseline latehs post-solver1 **1702/2000 (85.1%)** pooled `cand_only 173 / latehs_only 135`, **+1.90pp, p=0.0348**(Fixed 868 vs 867 +0.1pp, 74/73 p=1.0000 / Blind 872 vs 835 **+3.70pp, 99/62 p=0.0044**) → **p<0.05 + Fixed/Blind 비하락 게이트 통과**. vs 최강 후보 fresh0 post-solver1 **1728/2000 (86.4%)** pooled `147/135`, **+0.60pp, p=0.5125**(Fixed 868 vs 868 동률 p=1.0000 / Blind 872 vs 860 +1.20pp p=0.3594)로 유의차는 아직 미달. vs 이전 deck64 c153(1707/2000) pooled +1.65pp p=0.0614(Blind +2.5pp p=0.0474).
      - **판정·다음 조치**: latehs 챔피언 대비 게이트를 통과해 해당 체크포인트를 **신규 White Stake 챔피언·차기 Moving KL Anchor 대상**으로 승격한다(단, 개선은 Blind 주도이며 fresh0 대비 유의차 미달). 합산 87.0%는 **87–88% 구간**이고, 잔존 오차 진단에서 후보의 `missed_oneshot_clear_rate_pct` Fixed 6.99% / Blind 6.55%(fresh0 4.59/4.50, latehs 3.78/3.94), `zero_score_discard_waste_rate_pct` 46.29%/45.36%(latehs 45.22/44.78), `selecting_hand_discard_pct` 20.64%/19.98%(latehs 17.92/18.24), `mean_dollars_at_shop_exit` 25.04/24.99(latehs 29.21/28.40), `mean_rerolls_per_run` 20.7/20.0(latehs 16.4/15.9)로 **Discard/PlayHand 판단 오차 및 상점 경제 악화가 잔존** → 잠금 규칙에 따라 **`SEALED_HOLDOUT2`는 미개봉 유지**, 다음 단일 변수로 **v5(`best_discard_ev` + `discard_upgrade_prob`, `deck_summary` 64→66) 구현 트리거 발동**(최강 체크포인트에서 function-preserving expansion → PPO → 500+500 → 1000+1000 paired).


    - **v5(`best_discard_ev` + `discard_upgrade_prob`, deck 64→66) 구현·학습·1000+1000 paired 결과 — 승격 보류, `SEALED_HOLDOUT2` 미개봉 유지 (2026-12-18)**:
      - **v5_init**: v4 self-anchor 챔피언에서 function-preserving widening(`max_abs_diff=0.0`)한 `entity_token_4l_ctx_step11_v5_deck66_fresh0_init.pt`. 재빌드 후 1000+1000 평가 **1740/2000 (87.0%)** — Fixed **868/1000 (86.8%, p95 4.88ms)** / Blind **872/1000 (87.2%, p95 4.86ms)**, `max_logit_diff 0.0`, SLA 0, trunc 0. v4 챔피언 1000+1000과 승패 outcome **2000/2000 완전 동일**(zero-init function preservation 재확인).
      - **v5 c153 학습**: init=anchor=`v5_init`, fresh-only(`TOKEN_TRAIN_V5SELFANCHOR_S1_`, hard seeds 없음), solver1, `n_envs=512, rollout=32,768, minibatch=8192, epochs=4, lr=5e-5, beta0=0.03, stop-on-win`, 153 cycles, **26,517 episodes / 1,731.5s**, refused 0, truncated 0. Stochastic win **78.38%**, approx_kl mean `0.00481`/last `0.00423`, clip mean `0.0360`, pre-EV mean `0.9077`/last `0.8910`, anchor `kl_t1` mean `0.0742`/last `0.0971`, beta last `0.029996`. 체크포인트 `artifacts/entity_token_4l_ctx_step11_v5_deck66_fresh0_selfanchor_solver1_512x32k_lr5e5_c153.pt`.
      - **500+500 추세**: v5_init **872/1000 (87.2%)** (Fixed 438 87.6% / Blind 434 86.8%) vs c153 **851/1000 (85.1%)** (Fixed 421 84.2% / Blind 430 86.0%).
      - **1000+1000 paired(동일 시드 0..999)**: v5_init **1740/2000 (87.00%)** vs c153 **1714/2000 (85.70%)**, delta **-26승 / -1.30pp**. Fixed 868→864 (-4, `init_only=79 / c153_only=75`, exact McNemar **p=0.80907**), Blind 872→850 (-22, `79/57`, **p=0.07135**), pooled `158/132`, **p=0.14196**. SLA 전 항목 `softlocks 0`, `refused 0`, truncated 0, `max_logit_diff 0.0`, p95 4.81–4.83ms.
      - **진단(1000+1000, Fixed / Blind)**: c153은 near-loss(`score_ratio>=0.8`) 46.21→49.26 / 41.41→48.00%로 악화, Ante 6–7 사망 69→78 / 61→86로 증가(특히 Ante 7), Ante 4–5 사망 30→18 / 25→20. Top killers는 init Fixed The Wall 16 / The Needle 12 → c153 The Needle 17 / The Eye 13 / The Wall 13, Blind The Needle 18 / The Wall 16 → The Needle 21 / The Wall 19 / The Water 13. 사망 시 `hands_left`는 종료 상태에서 전부 0(패배 전 마지막 결정은 항상 1손). `reroll_boss_used_when_available` 5.96→6.31% / 6.09→6.29%, 보스 사망 중 RerollBoss 가능·미사용 비율 Fixed 25.0→38.89% / Blind 46.67→41.18%.
      - **`missed_oneshot_clear` 변화(패배 판 / `hands_left==1`)**: 전체 6.99→6.85% / 6.55→6.33%; `hands_left==1` 9.36→8.18% (163/1742→147/1798) / 9.74→8.93% (181/1859→176/1970)로 개선; 패배 런 기준 21.52→21.89% (528/2453→568/2595) / 20.95→20.12% (459/2191→575/2858)로 혼재. 별도 페널티/하드 마스크 없음(관측 전용).
      - **economy_split won/lost**: won shop exit$ 25.53→27.75 / 25.34→27.66, interest cap 51.3→53.2 / 51.4→52.7%, rerolls/run 22.20→21.22 / 21.54→20.78, BuyAndUse/run 7.43→5.94 / 7.66→6.17 (상점 action 중 8.89→7.47 / 9.26→7.76%), jokers@ante4 4.71→4.77 / 4.76→4.75. lost: dollars 19.57→19.79 / 20.59→20.14, rerolls 11.02→11.42 / 9.84→11.76, BuyAndUse/run 3.33→2.85 / 2.90→3.11. c153은 상점 `BuyAndUse`가 유의하게 줄고 리롤/이월 달러가 늘었으나 승률은 하락.
      - **관측 전용 텔레메트리 구현·검증**: `eval_arena.rs`에 `outcomes[].death`(`boss_key/boss_name/final_score/blind_chips/score_ratio/hands_left/reroll_boss_available/reroll_boss_used`), `failure_telemetry.death_breakdown`(ratio bucket, ante bucket, near-loss, hands_left 분포, RerollBoss 가능/사용/보스 사망 미사용), `boss_deaths_by_name`, `economy_split.{won,lost}`(shop exit 달러, interest cap, rerolls/run, BuyAndUse run/share, jokers@ante4/end), `phase_action_distribution.shop_buy_and_use_pct`, `tactical_errors`의 `hands_left==1`/lost-run 분리 카운터를 추가. `hybrid_env.rs`에 러너별 순수 카운터 `SteeringEpisode` + `HybridVecEnvCore::SteeringMetrics`(관측·보상·정책 무변경), `balatro-py`에 `steering_metrics_json()`, `train_token_ppo.py`에 cycle별 `<out>.steering.jsonl`(옵션 `--steering-log`)·summary `steering_final` 추가. `cargo fmt/clippy -D warnings/test --workspace` + Python 81 tests 통과, release 재빌드 후 `_native.abi3.so`·`balatro-infer` 갱신. CPU 오버헤드 1회 실측: 동일 512×32,768 3-cycle collect_elapsed 중앙값 **2.465s** vs 무텔레메트리 v5 153-cycle 중앙값 **2.530s**(노이즈 범위, 추가 부하 <1%).
      - **판정**: v5 c153은 v5_init/v4 챔피언 대비 pooled -1.30pp(p=0.142, Blind p=0.071)로 개선 게이트 미충족·방향 퇴행 → **승격 보류**. White Stake 챔피언은 `entity_token_4l_ctx_step10_v4_fresh0_selfanchor_solver1_512x32k_lr5e5_c153.pt`(1740/2000 87.0%) 및 Moving KL Anchor 유지, 챔피언 승격/후보 게이트(88%+ pooled·p<0.05·Fixed/Blind 비하락·SLA) 미달로 **`SEALED_HOLDOUT2` 미개봉 유지**. 관측 결과 v5의 discard 가치 2피처는 정책에 해롭거나 중립적이었고, 잔존 병목은 Ante 6–7·보스 사망(Wall/Needle/Water), near-loss, 상점 경제(BuyAndUse 감소/리롤 증가)로 확인됨 → 다음 v6 후보는 텔레메트리 기반 ① `upcoming_boss_impact`(A, Wall/Needle/Water 대응)를 우선 검토하고 B `shop_item_delta_ev`/C `expected_hands_to_clear`는 보류.
    - **v6(`upcoming_boss_impact`, `deck_summary` 66→68) 학습·평가·White Stake 1차 마일스톤 마감 + `SEALED_HOLDOUT2` + Gold Stake 제로샷 출발선 (2026-12-18)**:
      - **학습**: v6_init(`entity_token_4l_ctx_step12_v6_deck68_fresh0_init.pt`, v5_init widening `max_abs_diff=0.0`, 3,777,207 params, sanity Fixed100 86·Blind100 90으로 v5_init과 승패 동일)에서 fresh-only self-anchor, solver1, `n_envs=512, rollout=32,768, minibatch=8192, epochs=4, lr=5e-5, beta0=0.03, stop-on-win`, 153 cycles 완료 — `5,013,504` steps / `1,630.0s`, episodes 26,398, losses 5,739, near-loss 48.0%, boss_share 75.2%, RerollBoss 가능 시 사용률 9.3%, refused/trunc 0. 체크포인트 `entity_token_4l_ctx_step12_v6_deck68_fresh0_selfanchor_solver1_512x32k_lr5e5_c153.pt`.
      - **500+500 추세**: **871/1000 (87.1%)** — Fixed `FSD_BENCH_0..499` **438/500 (87.6%, p95 9.80ms)** / Blind `BLIND_GEN333_0..499` **433/500 (86.6%, p95 9.91ms)**; SLA 0, trunc 0, `max_logit_diff 0.0`.
      - **1000+1000 paired**: **1732/2000 (86.6%)** — Fixed **871/1000 (87.1%, ante 8.430, p95 9.93ms)** / Blind **861/1000 (86.1%, ante 8.358, p95 9.91ms)**; SLA 0, trunc 0, `max_logit_diff 0.0`. vs v4 챔피언/v5_init **1740/2000 (87.0%)**: pooled `v6_only 132 / v4_only 140`, **-0.40pp p=0.6713** (Fixed +0.30pp, 71/68 p=0.8654 / Blind -1.10pp, 61/72 p=0.3860) → **승격 게이트 미달·승격 보류**.
      - **텔레메트리(v6 vs v4, Fixed/Blind)**: near-loss 48.06/45.32% (v4는 1000판 텔레메트리에 breakdown 없음), Ante 6–7 사망 79/81 (v4 death_by_ante ante6+7 69/61), Ante 1–3 21/30 (v4 33/42). RerollBoss 가능 시 사용률 8.29/7.66%, 가능·패배 런 미사용률 35.3/53.3%, 보스 사망 중 가능·미사용 41.7/50.0%. BuyAndUse/상점 액션 9.98/10.35% (v5 계열 대비 개선), 상점 exit 달러 28.26/28.23, 리롤/런 18.58/18.09, interest cap 52.97/52.88%. `missed_oneshot_clear` 5.76/5.46%; zero-score discard waste 45.01/43.98%. v6는 상점 경제·oneshot은 개선했으나 Blind·보스 미사용/근접 패배에서 v4에 밀려 총합 하락.
      - **White Stake 최종 챔피언 확정**: `entity_token_4l_ctx_step10_v4_fresh0_selfanchor_solver1_512x32k_lr5e5_c153.pt`(1740/2000 87.0%) 유지, Moving KL Anchor 유지. `SEALED_HOLDOUT2_0..999` 1회 평가 **870/1000 (87.0%)** (Fixed/Blind 합산, mean Ante 8.382, mean blinds 23.709, p95 7.19ms, refused 0, softlocks 0, trunc 0, `max_logit_diff 0.0`) — 개발 87.0% 대비 **일반화 갭 0.0pp**로 White Stake 1차 마일스톤 마감.
      - **Gold Stake 사전 점검(읽기 전용)**: stake `global[8]`, discards_left `global[11]`, blind_chips `global[12..13]`, 보유 조커 Eternal/Perishable/Rental `joker[7..9]`는 인코딩됨. 누락/한계: ① `ShopItemView`에 Eternal/Perishable/Rental 필드가 없어 상점 구매 결정 시 스티커 미노출, ② Small Blind 보상 없음·stake scaling modifier는 stake/blind_chips로 간접 반영만 되고 명시 플래그 없음. 코드는 미수정.
      - **Gold Stake 제로샷 기준선**: 최종 챔피언으로 `--stake 8`, `GOLD_BENCH_0..499`, `--max-steps 2000 --stop-on-win` 500판 **0/500 (0.0%)**, mean Ante **3.454**, mean blinds **8.778**, mean steps 77.2, p95 7.81ms, SLA 0, `max_logit_diff 0.0`. 사망 분포: Ante 1–3 **263** (1:28, 2:72, 3:163), Ante 4–5 **217** (4:144, 5:73), Ante 6–7 **19** (6:16, 7:3), Ante 8 **1**. 최다 킬러 The Wall 18 / The Needle 15 / The Water 13 / The Head 12 / The Pillar 12. economy: shop exit $6.89, rerolls/run 1.21, interest cap 5.3%, jokers@ante4 4.50, BuyAndUse/run 0.77; milestone reach_ante4 47.4%, reach_ante6 4.0%. `missed_oneshot_clear` 16.42%(lost-run 기준), near-loss 36.4%, RerollBoss 가능 시 사용률 3.85%(미사용 패배 87.5%).
      - **우선순위 확정**: ① 학습 전용 비대칭 Critic(Privileged Critic) → ② 오버나이트 스케일 확대 → ③ TTS 보류. Gold Multi-Stake Mixture·`GOLD_HOLDOUT1` 설계는 MASTER_PLAN 및 후속 설계 보고 참조.
