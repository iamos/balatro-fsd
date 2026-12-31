# RL Methodology Playbook — v43 기준선, 2축 기법 체계, 자율 적용 프로토콜

> **문서 목적**: Balatro FSD의 v43 이후 자율학습/재시도 에이전트가 (1) 현재 기준선과 스케일링 게이트를 확인하고, (2) 아키텍처/Readout(축 A)과 학습 전략/가소성/커리큘럼(축 B)을 분리해 단일 가설을 선택하며, (3) 증상→처방 매트릭스와 검증된 CLI 플래그로 즉시 실험을 등록·감사할 수 있도록 하는 실행형 레퍼런스.
> **기준 커밋**: `main @ affc762` (`feat(v43): isolate L3 from critic gradients, add phase-routed PMA & combat macro gate, and wire truncated_values end-to-end`).
> **관련 문서(교차 참조)**: [`AGENTS.md`](../AGENTS.md) · [`docs/BACKLOG.md`](BACKLOG.md) · [`docs/archive/plans/V42_READOUT_AB_PILOT_PLAN.md`](archive/plans/V42_READOUT_AB_PILOT_PLAN.md) · [`docs/archive/plans/V41_TRAINING_PLAN.md`](archive/plans/V41_TRAINING_PLAN.md) · [`docs/archive/plans/V42_MULTIDECK_AUDIT.md`](archive/plans/V42_MULTIDECK_AUDIT.md) · [`docs/architecture/MODEL_AND_TRAINING_DEEP_DIVE.md`](architecture/MODEL_AND_TRAINING_DEEP_DIVE.md) · [`artifacts/v43_fundamental/wave1_audit.md`](../artifacts/v43_fundamental/wave1_audit.md) (로컬 감사 산출물, untracked)
> **표기**: `[검증됨]` = 현재 코드/산출물에서 확인, `[검증됨-브랜치]` = main 미병합 브랜치 존재, `[미구현 / v44+ 후보]` = 코드/플래그 미존재.

**목차**

1. [기준선 및 스케일링 게이트 (Current Baseline & Gates)](#1-기준선-및-스케일링-게이트-current-baseline--gates)
2. [2축 기법 분류 체계 (Architecture/Readout vs. Training/Plasticity)](#2-2축-기법-분류-체계-architecturereadout-vs-trainingplasticity)
3. [축 A — 아키텍처·Readout 기법 및 학술 레퍼런스](#3-축-a--아키텍처readout-기법-및-학술-레퍼런스)
4. [축 B — 학습 전략·가소성·커리큘럼 및 학술 레퍼런스](#4-축-b--학습-전략가소성커리큘럼-및-학술-레퍼런스)
5. [자율학습 에이전트용 증상→처방 의사결정 매트릭스 (Metric Trigger → Action)](#5-자율학습-에이전트용-증상처방-의사결정-매트릭스-metric-trigger--action)
6. [기법 조합 규칙 및 자율 적용 프로토콜](#6-기법-조합-규칙-및-자율-적용-프로토콜)

---

## 1. 기준선 및 스케일링 게이트 (Current Baseline & Gates)

> **North Star (궁극 목표)**: **15-deck × 8-stake 단일 체크포인트 Gold Stake `50%+ → 70–80%+ → 90%+`** (`AGENTS.md §3`). 정책·아키텍처 스케일링, 가소성·커리큘럼, 보정된 `p_win` 탐색/ExIt 증류는 서로 대체가 아닌 **상호보완 레버**다.

### 1.1 시점 스냅샷 기준선 (Moving Baseline) — `main @ affc762`, Wave 1 `ARM-A1`

> **주의**: 아래 수치는 `main @ affc762` 시점의 스냅샷이다. 새 체크포인트가 승격되면 **항상 최신 승격 체크포인트의 eval JSON으로 기준선을 갱신**하며, `25.2%`를 고정 기준선으로 취급하지 않는다.
> 근거: `artifacts/v43_fundamental/wave1_audit.md` §1.1–1.2 (eval JSON Gold-500/White-100 1차 source of truth). `ARM-A1`은 `replace` readout + v43 3종 플래그(`--v43-val-l3-grad-scale 0.0`, `--use-v43-phase-routed-pma`, `--use-v43-combat-macro-gate`) + `base_lr=3e-6` 조건의 구조 건강성 스냅샷이다.

| 항목 | `ARM-A1` 실측값 | 비고 |
|---|---:|---|
| Gold-500 Win% | **25.2% (126/500)** | primary objective (pure Ante 8 win) |
| White-100 Win% | **83.0% (83/100)** | stake 1 guard/표현 건강성 |
| `clsE90` (`final_cls_e90`) | **20** | `CLS_COLLAPSE` 아님 (`> 16`, `clsR >= 0.60`) |
| `polE90` (`policy_head_in_e90`) | **20** | scaling gate `>= 30` 미충족 |
| `clsR` (`cls_to_pool_ratio`) | **0.6606** | red-flag 경계(0.60) 상회, scaling gate(0.70) 미달 |
| `bsCos` (`blind_shop_cos`) | **0.8568** | phase overlap 잔존 (`>= 0.85` caution) |
| `L0..L3 E90` (`layer_e90`) | **[23, 28, 24, 11]** | L3 readout 병목 잔존 (`L3_e90=11`) |
| `dorm%` (`dormant_pct_mean`) | **0.29%** | FFN 사멸 없음 (`< 5%`) |
| `missed` (`missed_oneshot_total`) | **2425** | Macro miss 주도 (Discard-only 1978/81.6%) |
| `hl1_fatal` (`missed_oneshot_hl1_fatal`) | **385** | `hands_left==1` 치명 miss |
| `cSell` (`csell_run_ratio`) | **0.288** | 진단 전용 참고 지표(보상·승격 차단기 아님; 정당한 전투 매각 허용) |
| `cfTV_nf` (counterfactual TV, new features) | **0.00750** | `NEW_FEATURE_BLOCKS_PARTIAL` (warm-start inertia) |
| `cfTV_h3` (counterfactual TV, H3 slots) | **0.00096** | h3 feature 활용 정체 |

- `ARM-A1` 진단 플래그: eval `MACRO_MISS, HL1_FATAL`; steering `MACRO_MISS, HL1_FATAL, NEW_FEATURE_BLOCKS_PARTIAL` (출처: `wave1_audit.md`).
- 참고로 Wave 1 `ARM-A3`(`R1-3E6`, `balance_gate`)는 Gold-500 27.0%로 가장 높았으나 `CLS_COLLAPSE`(`clsE90=10`, `clsR=0.4936`)·`FAKE_CONVERGENCE`·`hl1_fatal=395`·`cSell=0.434`를 동반한다. 승률 단일 지표로는 우위이나 **스케일링/구조 게이트 관점에서는 부적격**이다.

### 1.2 6L × d=256 Scaling Gate (차기 확장 단계)

`6L × d=256` depth scaling A/B 해금 조건 (`AGENTS.md` §8.3, §8.5 정합):

| 게이트 | 조건 (`AGENTS.md §8.3/§8.5`) | `ARM-A1` 스냅샷 | 판정 |
|---|---|---:|---|
| Policy head effective rank | `polE90 >= 30` | 20 | FAIL |
| CLS/pool 비율 | `clsR >= 0.70` | 0.6606 | FAIL |
| FFN dormancy | `dorm% < 5%` | 0.29% | PASS |
| Parameter update health | `update_ratio >= 1e-5` | `mod_upd` 확인 필요 | 필수 게이트 |
| 보정 승률 예측 ECE | `val_ece_pwin_g < 0.08` (`valECE`는 discounted floor 감안, §8.5) | `0.0259` (`valECE=0.1599`) | PASS |
| 붕괴 방지 | `CLS_COLLAPSE` / `FAKE_CONVERGENCE` 없음 | 없음 | PASS |
| (진단 참고, 차단 게이트 아님) Blind/Shop 분리 | `bsCos < 0.85` 권장 | 0.8568 | 참고 |
| (진단 참고, 차단 게이트 아님) 행동 병목 | `MACRO_MISS` / `cSell` 추세 모니터링 | `missed=2425`, `hl1_fatal=385`, `cSell=0.288` | 참고 |

> **`6L × d=256`은 차기 확장 단계이지 최종 상한이 아니다.** 표현·보정 건강성이 유지되면 추가 depth/width 확장(예: 더 깊은 backbone·더 넓은 head)을 별도 A/B로 검토할 수 있다.
> `bsCos`와 `MACRO_MISS`/`cSell`은 `AGENTS.md §8.3`의 스케일링 차단 게이트가 아니라 **진단 참고 지표**다. 이를 이유로 용량 확장을 영구 봉쇄하지 않는다.
> `val_ece`는 discounted critic(`gamma=0.996`)과 undiscounted win의 구조적 floor(~0.12–0.16)를 고려해 해석하며, 보정된 승률 예측은 `val_ece_pwin_g` 우선 사용(`AGENTS.md §8.5`).
> **구현 선행 조건(`NEEDS_CODE_FIX`)**: 현재 `6L × d=256` student 생성용 `--num-layers` CLI 플래그가 없고 `src/balatro_fsd/training/ppo_trainer.py:6403`에 `num_layers=4`가 하드코딩되어 있다. 게이트 통과 후에도 6L+ 실행 전 `--num-layers` 배선이 선행되어야 한다.

### 1.3 명시적 폐기·오해 종결 항목 (재조사 금지)

| 항목 | 상태 | 근거 |
|---|---|---|
| **Spectral 0% 사용** | **종결(과거 텔레메트리 회계 아티팩트)** — 재조사 금지 | `docs/BACKLOG.md` — "Spectral `0%` 사용 원인 감사 완료: 과거 텔레메트리 회계 아티팩트이며 `main`(`78a6b3b`→`0966ff4`)에 이미 수정(V42 eval 18종 Spectral 전부 `used == picks`)". 새 학습 실패 원인으로 귀속하지 말 것. |
| **`balance_gate` (`gate_init=-2.0`, `ARM-A3` 계보)** | **스케일링 부적격 — 폐기된 false lead** | `ARM-A3`는 `CLS_COLLAPSE`(`clsE90=10`, `clsR=0.4936`)와 `FAKE_CONVERGENCE`(neural gate fail)가 지속된다(`wave1_audit.md` §1.1, §4.1). 해당 설정은 `sigmoid(-2.0)≈0.12`로 게이트가 사실상 닫혀 `polE90=13`/`clsE90=9`가 고착된다(`docs/BACKLOG.md` #3). **폐기 대상은 이 특정 `balance_gate` 계보이며, 향후 다른 설계의 learnable gating 전반을 금지하는 것은 아니다.** |

---

## 2. 2축 기법 분류 체계 (Architecture/Readout vs. Training/Plasticity)

### 2.1 직교 원칙

- **축 A — Architecture / Readout**: encoder→readout→head 경로의 표현 용량·분리·정보 흐름 설계 (예: replace readout, PMA, decoupled readout, PPG/DAAC 아키텍처).
- **축 B — Initialization / Plasticity / Curriculum**: 같은 아키텍처 위에서 초기화·가중치 이동·플라스틱성·데이터 분포·커리큘럼을 제어 (예: Shrink & Perturb, Kickstarting, Filtered BC, S&P, ReDo, PLR).
- 두 축은 **직교(orthogonal)** 한다. 단, **미검증 축 2개 이상을 동시에 투입하면 원인 귀속이 불가능**하므로 실험 등록 시 반드시 단일 변수 원칙(§6.1)을 지킨다.

### 2.2 요약 분류표 (구현/검증 상태별)

| ID | 기법 | 축 | 현재 상태 | 관련 플래그 / 근거 |
|---|---|---|---|---|
| **A1** | Independent Transformer Blocks (non-weight-tied) + Per-Layer Independent LN/Proj Readout | A | 표준 encoder block은 weight-tied가 아닌 독립 레이어 가중치 사용 / **readout per-layer 독립 LN/Proj는 v44+ 후보** `[미구현 / v44+ 후보]` | 축 A.1 §3 |
| **A2** | Direct Head-Input Replacement (L3[0] 제거, Mean+Max 직접 집계) | A | **v42/v43 구현·전 트랙 활성** `[검증됨]` | `--v42-readout-mode replace` (`scripts/train_token_ppo.py:335`, `scripts/run_v32a_converge.py:2921`) |
| **A3** | Multi-Query Attention Pooling (PMA) / Layer-Fused PMA / Phase-Routed PMA | A | **v42/v43 구현·활성** `[검증됨]` | `--use-v42-layer-fused-pma` (`:375`), `--v42-pma-pol-queries 4` (`:384`), `--v42-pma-val-queries 4` (`:390`), `--use-v43-phase-routed-pma` (`:405`; `--use-v42-layer-fused-pma` 필수, `token_model.py:1364-1366`) |
| **A4** | Policy-Value Readout Separation (Decoupled Readout) + `val_l3_grad_scale` | A | **v42/v43 구현·활성** `[검증됨]` | query 분리 + `--v43-val-l3-grad-scale 0.0` (`scripts/train_token_ppo.py:396`); `--v42-decoupled-readout` (`:365`) |
| **A5** | Phasic Policy Gradient (PPG) | A | **미구현, v44 최상위 아키텍처 후보** `[미구현 / v44+ 후보]` | 플래그 없음 (`--use-ppg` 등 미존재) |
| **A6** | Decoupled Advantage Actor-Critic (DAAC/IDAAC) | A | **미구현, v44~v45 후보** `[미구현 / v44+ 후보]` | 플래그 없음. advantage auxiliary loss 필요 |
| **B1** | Shrink & Perturb (S&P) | B | **2종 구현됨**: (1) global uniform `--warmstart-shrink-alpha/perturb-std/perturb-seed` (`train_token_ppo.py:843-855`, `trainer-only`), (2) V42-R2 3-tier selective asymmetric S&P (`train_token_ppo.py:453-481` / `run_v32a_converge.py:2938-2943`, `BACKLOG.md:135`) | `[검증됨]` (flag, 강도 `lambda/sigma`는 스케일별 튜닝) |
| **B2** | Kickstarting Deep RL | B | anchor 로드는 자체 `_anchor_cfg` 기준 architecture-agnostic(`ppo_trainer.py:6888`), 단 6L+ student 생성은 `--num-layers` `NEEDS_CODE_FIX`(`ppo_trainer.py:6403`) | `--kl-anchor-checkpoint`, `--kl-beta0`, `--kl-kickstart-steps` 존재 `[검증됨]` (`train_token_ppo.py:163,1289,1413`) |
| **B3** | Filtered BC (clean win trajectories) → autonomous PPO | B | helper commit `5447098` 검증됨(브랜치 `feat/v43-wave-b-queue`, main 미병합) | `[검증됨-브랜치]` `scripts/collect_filtered_winner_bc.py`, `scripts/train_filtered_winner_bc.py` (`--max-csell`, `--max-hl1-fatal`, `--out-filtered`, `--dataset`) |
| **B4** | Jump-Start RL (JSRL) | B | **v44~v45 후보** `[미구현 / v44+ 후보]` | 플래그 없음 |
| **B5** | Plasticity Injection | B | **미구현**, S&P가 초기 승률 악화 또는 특징 활용 정체를 보일 시 최우선 대안 `[미구현 / v44+ 후보]` | 플래그 없음 |
| **B6** | ReDo (Dormant Neuron Recycling) | B | **미구현**, `dorm%` 급증 시 발동(현 4L 기준 `0.29%`) `[미구현 / v44+ 후보]` | 플래그 없음 |
| **B7** | SIL & PAIR | B | **미구현**, 오프라인 Filtered BC의 온라인 확장(고보상/승리 궤적 재활용) `[미구현 / v44+ 후보]` | 플래그 없음 |
| **B8** | Prioritized Level Replay (PLR) | B | **미구현**, Roadmap #7 15-Deck × 8-Stake 확장용 `[미구현 / v44+ 후보]` (FDR 내부 additive PLR은 별개 메커니즘) | 플래그 없음 |
| **B9** | Stop Regressing (HL-Gauss value classification) **[현재 표준 기본값]** | B | **이미 적용** `[검증됨]` | `--critic-mode hl_gauss --critic-num-bins 51` (`train_token_ppo.py:1251,1277`) |

---

## 3. 축 A — 아키텍처·Readout 기법 및 학술 레퍼런스

### A1. Independent Transformer Blocks + Per-Layer Independent Readout LN/Proj (v44+ 후보)

- **원리**: 레이어별 독립 파라미터와 LayerNorm을 유지해 표현 붕괴(`CLS_COLLAPSE`)와 레이어 간 rank 압축 전이를 완화한다. Readout에서 각 레이어 tap을 공유 projection 하나로 섞지 않고, 레이어별 독립 LayerNorm/Linear projection으로 집계한다.
- **이론적 배경(가소성·LayerNorm)**: *Understanding Plasticity in Neural Networks* — Clare Lyle, Zeyu Zheng, Evgenii Nikishin et al. (ICML 2023, PMLR 202, https://proceedings.mlr.press/v202/lyle23b/lyle23b.pdf). 주의: 본 논문은 신경망 가소성 손실과 LayerNorm의 학습 가능성 유지 효과를 다루는 이론적 배경이며, Balatro FSD의 per-layer 독립 readout LN/Proj 설계 자체를 제안한 논문은 아니다.
- **Balatro FSD 적용 상태**: 표준 Transformer encoder block은 이미 weight-tied가 아닌 독립 레이어 가중치를 사용한다. 반면 **Readout per-layer independent LN/Proj는 Balatro FSD v44+ 커스텀 readout 후보** `[미구현 / v44+ 후보]` (현재 v42/v43는 `v41_cls_readout_ln/proj` 공유 + layer-mix/PMA 구조).
- **조합/충돌 규칙**: A2(직접 Mean+Max 대체)·A3(Layer-Fused PMA)와 **경쟁 관계**가 아니라 **보강 관계**로 검토 가능하나, 한 번에 하나만 도입해 A/B한다. `bsCos >= 0.85` 지속 시 Phase-routed PMA 활성 확인 후 readout LN/Proj 보강 후보(T2-2)로 올린다.

### A2. Direct Head-Input Replacement (`--v42-readout-mode replace`)

- **원리**: 기존 readout의 `L3[0]` CLS 토큰 직접 의존을 제거하고, `L0..L3` masked Mean+Max 풀링 projection을 head 입력으로 직접 사용한다. `L3[0]` 병목(rank collapse)을 구조적으로 차단한다.
- **원논문**: 고유 논문 없음(프로젝트 아키텍처 실험). 관련 이론적 배경은 A1/A3 참조.
- **Balatro FSD 적용 상태**: **v42/v43 구현·활성** `[검증됨]`. 플래그 `--v42-readout-mode replace`(alias `direct_pool_replace`, `token_model.py:140-150`), `scripts/train_token_ppo.py:335`, `scripts/run_v32a_converge.py:2921`. Wave 1 A1/A2 및 Option B가 `replace` 사용. warm-start 안전 가드(`--v42-backbone-lr-mult`, `--v42-head-lr-mult`, `--v41-adapter-lr-mult`, non-zero init)는 `docs/archive/plans/V42_READOUT_AB_PILOT_PLAN.md` §2.4 참조.
- **조합/충돌 규칙**: **A3(Multi-Query PMA)와 경쟁/확장 관계** — `replace`는 단순 Mean+Max 집계, PMA는 learnable query 기반 집계다. Layer-Fused PMA(`--use-v42-layer-fused-pma`)와 함께 쓰면 PMA 경로가 readout을 대체/확장한다(`token_model.py:1404-1405` 결합 제약 확인). `balance_gate`는 폐기(§1.3).

### A3. Multi-Query Attention Pooling (PMA) — Layer-Fused / Phase-Routed

- **원리**: `k`개(4~8)의 learnable query가 토큰 시퀀스에 cross-attention하여 고정 길이 요약을 만든다. Policy/Value에 별도 query를 두어 head별 필요 정보를 분리한다. v43의 phase-routed PMA는 Combat vs Shop phase에 별도 query 파라미터를 사용한다.
- **원논문**: *Set Transformer* — Juho Lee, Yoonho Lee, Jungtaek Kim, Adam R. Kosiorek, Seungjin Choi, Yee Whye Teh (ICML 2019, https://proceedings.mlr.press/v97/lee19d/lee19d.pdf, https://arxiv.org/abs/1810.00825).
- **Balatro FSD 적용 상태**: **v42/v43 구현·활성** `[검증됨]`. 플래그: `--use-v42-layer-fused-pma` (`train_token_ppo.py:375`), `--v42-pma-pol-queries 4` (`:384`), `--v42-pma-val-queries 4` (`:390`), v43 `--use-v43-phase-routed-pma` (`:405`; `use_v42_layer_fused_pma=True` 필수, `token_model.py:1364-1366`). Wave 1 A1/A2/A3 및 Option B 모두 ON. Combat macro gate(`--use-v43-combat-macro-gate`, `:414`)는 PMA와 별개로 combat pointer action-type logit residual gate를 추가한다(pointer_v1 + split phase heads + physics skip 필수, `token_model.py:1368-1381`).
- **조합/충돌 규칙**: A4(query separation)와 **직교 결합 가능**. `bsCos >= 0.85` 지속 시 phase-routed PMA check가 1차 처방. A1 per-layer readout LN/Proj와는 보강 조합 가능하나 단일변수 원칙 준수.

### A4. Policy-Value Readout Separation (Decoupled Readout) + `val_l3_grad_scale`

- **원리**: Policy와 Value의 readout query/projection을 분리하고, critic/p_win gradient가 encoder L3로 흐르는 세기를 제한해 `L3_e90` 붕괴를 방지한다. `--v43-val-l3-grad-scale 0.0`은 L3를 critic gradient로부터 완전 격리한다.
- **원논문**: 고유 논문 없음(DAAC/IDAAC의 실무적 부분 적용; A6 참조).
- **Balatro FSD 적용 상태**: **v42/v43 구현·활성** `[검증됨]`. query separation: `use_v42_layer_fused_pma`의 decoupled Policy/Value PMA + `--v42-decoupled-readout` (`train_token_ppo.py:365`). L3 격리: `--v43-val-l3-grad-scale 0.0` (`train_token_ppo.py:396`, `run_v32a_converge.py:2931`; 유효범위 `[0.0, 1.0]`, `token_model.py:1350-1361`). `ARM-A1`에서 L3 E90이 `9 → 11`로 반등(`wave1_audit.md`).
- **조합/충돌 규칙**: `val_l3_grad_scale=0.0`은 **임시적 차단(temporary block)**이다. A5(PPG) 또는 A6(DAAC)의 정식 policy-value 분리로 대체되는 것이 목표이며, 두 기법과 병존 시에는 제거/재조정 여부를 단일 변수로 검증한다.

### A5. Phasic Policy Gradient (PPG)

- **원리**: Policy와 Value 학습을 phase로 분리하고, auxiliary phase에서 value feature를 policy에 distill하여 표현 공유와 credit assignment를 개선한다. `val_l3_grad_scale=0.0` 같은 임시 격리의 **정식 후속 아키텍처**에 해당한다.
- **원논문**: *Phasic Policy Gradient* — Karl Cobbe, Jacob Hilton, Oleg Klimov, John Schulman (OpenAI, ICML 2021 Oral, PMLR 139, https://proceedings.mlr.press/v139/cobbe21a/cobbe21a.pdf).
- **Balatro FSD 적용 상태**: **미구현, v44 최상위 아키텍처 후보** `[미구현 / v44+ 후보]`. 대응 CLI 플래그 없음.
- **조합/충돌 규칙**: 착수 시 별도 auxiliary phase distillation loop/flag 신설 필요(`NEEDS_CODE_FIX`). A4의 `val_l3_grad_scale=0.0`과는 **대체 관계**로 비교한다. `L3_e90 <= 11` 또는 `polE90 < 25` 지속 시 1순위.

### A6. Decoupled Advantage Actor-Critic (DAAC / IDAAC)

- **원리**: Policy와 Value가 backbone을 공유하지 않도록(또는 auxiliary advantage loss를 통해) 분리해 일반화를 개선한다. IDAAC는 advantage를 auxiliary prediction target으로 추가한다.
- **원논문**: *Decoupling Value and Policy for Generalization in Reinforcement Learning* — Roberta Raileanu, Rob Fergus (ICML 2021 Oral, https://proceedings.mlr.press/v139/raileanu21a/raileanu21a.pdf).
- **Balatro FSD 적용 상태**: **미구현, v44~v45 후보** `[미구현 / v44+ 후보]`. full backbone separation + advantage auxiliary loss 구현 필요.
- **조합/충돌 규칙**: A5(PPG)와는 **경쟁/대안 관계**(둘 중 하나를 먼저 단일변수로 검증). A4와는 확장 관계(부분 분리 → full 분리). 단일변수 원칙상 6L scaling과 **동시 최초 투입은 피하고**, 각각 검증 후 순차 결합은 허용한다.

---

## 4. 축 B — 학습 전략·가소성·커리큘럼 및 학술 레퍼런스

### B1. Shrink & Perturb (S&P)

- **원리**: Warm-start 시 가중치를 축소하고 가우시안 노이즈를 주입해 이전 태스크/분포에 대한 inertia를 깨고 새 데이터에 대한 plasticity를 회복한다. 수식: `theta_i <- lambda * theta_i + p_i`, `p_i ~ N(0, sigma^2)`.
- **원논문**: *On Warm-Starting Neural Network Training* — Jordan Ash, Ryan P. Adams (NeurIPS 2020, https://proceedings.neurips.cc/paper_files/paper/2020/file/288cd2567953f06e460a33951f55daaf-Paper.pdf, https://arxiv.org/abs/1910.08475).
- **Balatro FSD 적용 상태 (2종 S&P 경로 구분 필수)**: `[검증됨]`
  1. **Global uniform S&P (`trainer-only`)**: `--warmstart-shrink-alpha` (`train_token_ppo.py:843`, 기본 1.0=OFF), `--warmstart-perturb-std` (`:849`, 기본 0.0=OFF), `--warmstart-perturb-seed` (`:855`, 기본 0). `run_v32a_converge.py`에서는 `--extra-train-flag`로만 전달되며, **반드시 1-segment S&P 실행 후 release 세그먼트로 분리**해야 한다(다중 세그먼트 run에 유지하면 매 세그먼트마다 S&P가 재적용됨).
  2. **V42-R2 3-tier Selective Asymmetric S&P**: `train_token_ppo.py`는 `--v42-apply-asymmetric-sp` (`:453`) + `--v42-sp-l0-2-lambda` / `--v42-sp-l3-val-lambda` / `--v42-sp-pol-lambda` / `--v42-sp-seed` (`:463-481`)를 사용하고, `run_v32a_converge.py`는 **`--v42-sp-mode {off,on_start,adaptive}`** (`:2938`) + `--v42-sp-cooldown` (`:2942`)를 사용한다(partial Adam reset, EMA sync, critic warmup `>= 3` 포함, `BACKLOG.md:135`, commits `e3ba3b2`, `597f23e`).
  - 예시 초기값은 `lambda=0.80 / sigma=0.02 / seed=42` → 이후 release 세그먼트이며, **단일 고정값이 아니라 모델 스케일·regime에 따라 `lambda/sigma` sweep 가능**하다.
- **기대 효과**: `cfTV_nf`/`cfTV_h3` 상승(warm-start inertia 해소), L3/readout 재적응.
- **주의**: 축 A와 **직교** 결합 가능. 단, 과도한 `lambda`/`sigma`는 초기 승률 급락 유발 → `dignity`/White guard로 모니터. 검증 전 다른 미검증 축 B 기법과 혼합 금지.

### B2. Kickstarting Deep RL

- **원리**: teacher(스냅샷/이전 정책)의 출력에 KL/CE anchor를 두고 학습 초반 안정성을 확보한 뒤 계수(`beta`)를 0으로 감쇠해 자율 PPO로 전환한다. **아키텍처 불문(architecture-agnostic)**.
- **원논문**: *Kickstarting Deep Reinforcement Learning* — Simon Schmitt, Jonathan J. Hudson, Augustin Zidek et al. (DeepMind, 2018, https://arxiv.org/abs/1803.03835).
- **Balatro FSD 적용 상태**: 관련 플래그 구현됨 `[검증됨]`: `--kl-anchor-checkpoint` (`train_token_ppo.py:163`), `--kl-beta0` (`:1413`), `--kl-kickstart-steps` (`:1289`, env-step 기준 선형 감쇠 → 0, `kl_kickstart_beta` `policy_math.py:2235`).
  - **이종 아키텍처 호환성 확인**: `ppo_trainer.py:6888`은 `--kl-anchor-checkpoint`를 저장된 자체 `_anchor_cfg`로 로드하며 `obs_version`과 `use_physics_skip` 호환성만 검사하므로 4L→6L+ teacher 로드는 이미 가능하다. 다만 **6L+ student 생성**에는 `--num-layers` 플래그 추가(`ppo_trainer.py:6403` 현재 `num_layers=4` 하드코딩, `NEEDS_CODE_FIX`)가 선행되어야 한다.
- **기대 효과**: cold-start에서의 정책 붕괴 방지, 4L→6L+ 이종 아키텍처 지식 전이.
- **주의**: `beta`가 0으로 완전히 감쇠하기 전에는 자율 PPO 성능으로 오인하지 말 것. tether 잔존 시 `staleness_kl`/`pre_ev` 해석 주의.

### B3. Filtered BC (clean win trajectories) → autonomous PPO

- **원리**: 승리 궤적을 `cSell == 0`, `hl1_fatal == 0` 같은 클린 조건으로 필터링해 초기 시연을 수집하고, short BC warmup 후 가중치/보조 목적을 제거하고 순수 PPO로 전환한다. **참고**: `--max-csell 0`은 초기 클린 필터링 옵션이며, Balatro 실전의 정당한 전투 매각(Verdant Leaf 보스 해제, Luchador/Diet Cola/Invisible Joker 활용 등)을 영구 금지하는 규칙이 아니다.
- **관련 학술 레퍼런스 (BC → RL / 시연 부트스트랩)**:
  - *Learning Complex Dexterous Manipulation with Deep Reinforcement Learning and Demonstrations* (DAPG) — Aravind Rajeswaran, Vikash Kumar, Abhishek Gupta, John Schulman, Emanuel Todorov, Sergey Levine (RSS 2018, https://arxiv.org/abs/1709.10087).
  - *Overcoming Exploration in Reinforcement Learning with Demonstrations* — Ashvin Nair, Bob McGrew, Marcin Andrychowicz, Wojciech Zaremba, Pieter Abbeel (ICRA 2018, https://arxiv.org/abs/1709.10089).
  - Balatro FSD의 clean-winner 필터링(`--max-csell`, `--max-hl1-fatal`)은 위 시연 부트스트랩 계열을 자율 PPO 전에 적용하는 도메인 특화 오프라인 필터링 변형이다.
- **Balatro FSD 적용 상태**: helper commit `5447098` 검증됨 `[검증됨-브랜치]` — 브랜치 `feat/v43-wave-b-queue`에 `scripts/collect_filtered_winner_bc.py`(필터 `--max-csell`, `--max-hl1-fatal`, 출력 `--out-filtered`)와 `scripts/train_filtered_winner_bc.py`(`--dataset`, `--out-checkpoint`, `--epochs`, `--lr`, `--weight-decay`)가 존재하며 `main @ affc762`에는 아직 미병합.
- **기대 효과**: 비-Verdant 파괴적 패닉 매각 / `hl1_fatal` / `MACRO_MISS` 병목 완화, scratch cold-start(0~5% 정체) 탈출.
- **주의**: BC warmup이 장기 PPO 최적화를 왜곡하지 않도록 warmup 후 BC loss/가중치 제거를 확인. 승리 궤적 편향(selection bias)을 평가 시 분리 보고.

### B4. Jump-Start RL (JSRL)

- **원리**: guide policy가 prefix를 수행하고 learner가 tail을 탐색하는 backward curriculum(ante 역방향 등)으로 초기 탐색을 bootstrap한다.
- **원논문**: *Jump-Start Reinforcement Learning* — Ikechukwu Uchendu, Ted Xiao, Yao Lu, Banghua Zhu, Sergey Levine, Karol Hausman et al. (ICML 2023, https://arxiv.org/abs/2204.02372).
- **Balatro FSD 적용 상태**: **미구현, v44~v45 후보** `[미구현 / v44+ 후보]`. guide prefix curriculum 구현 필요.
- **기대 효과**: scratch/저승률 구간 탐색 가속, ante 역방향 커리큘럼.
- **주의**: guide 의존도가 높으면 자율 정책 평가와 혼동. guide 종료 지점/스케줄 명시.

### B5. Plasticity Injection

- **원리**: 새로운 branch를 추가하되 초기 출력 perturbation을 0으로 두어(0-shock) 기존 정책을 보존하면서 새로운 gradient pathway/plasticity를 주입한다.
- **원논문**: *Deep Reinforcement Learning with Plasticity Injection* — Evgenii Nikishin, Junhyuk Oh, Georg Ostrovski, Clare Lyle, Razvan Pascanu, Will Dabney, André Barreto (NeurIPS 2023, https://arxiv.org/abs/2305.15555).
- **Balatro FSD 적용 상태**: **미구현** `[미구현 / v44+ 후보]`. **S&P가 초기 승률 악화 또는 `cfTV_nf` 정체를 보일 경우 최우선 대안**.
- **기대 효과**: 0-shock으로 기존 성능을 유지하며 plasticity 회복.
- **주의**: branch 증가로 state_dict/EMA/optimizer param group·telemetry 배선 필요. 새 파라미터의 warm-start 로딩 경로 검증 필수.

### B6. ReDo (Dormant Neuron Recycling)

- **원리**: dormant 뉴런(활성화 정체)을 주기적으로 재초기화해 표현 용량을 재활용한다.
- **원논문**: *The Dormant Neuron Phenomenon in Deep Reinforcement Learning* — Ghada Sokar, Rishabh Agarwal, Pablo Samuel Castro, Utku Evci (ICML 2023 Oral, https://arxiv.org/abs/2302.12902).
- **Balatro FSD 적용 상태**: **미구현** `[미구현 / v44+ 후보]`. 현재 `dorm=0.29%`로 대기. **6L scaling 시 `dorm% >= 5%`에서 발동 트리거**.
- **기대 효과**: 용량 확장 후 dead FFN neuron 회수, `FAKE_CONVERGENCE` 방지.
- **주의**: 재초기화로 일시적 성능 dip 가능. 재초기화 주기/대상 layer를 명시하고 직후 eval 비교.

### B7. SIL & PAIR

- **원리**: SIL(Self-Imitation Learning)은 고보상 궤적을 재활용해 policy를 self-imitate하고, PAIR(Phasic Self-Imitative Reduction)는 self-imitation을 phase적으로 감소시켜 exploration과 exploitation을 전환한다. 오프라인 Filtered BC의 **온라인 확장**이다.
- **원논문**:
  - SIL: *Self-Imitation Learning* — Junhyuk Oh, Yijie Guo, Satinder Singh, Honglak Lee (ICML 2018, PMLR 80, https://arxiv.org/abs/1806.05635).
  - PAIR: *Phasic Self-Imitative Reduction for Sparse-Reward Goal-Conditioned Reinforcement Learning* — Yunfei Li, Tian Gao, Jiaqi Yang, Huazhe Xu, Yi Wu (ICML 2022, PMLR 162, https://proceedings.mlr.press/v162/li22g.html).
- **Balatro FSD 적용 상태**: **미구현** `[미구현 / v44+ 후보]`.
- **기대 효과**: `cSell`/`hl1_fatal`/`MACRO_MISS` 병목 완화, 고보상 행동 재활용.
- **주의**: self-imitation 비율 감쇠 스케줄 필요(PAIR). 오프라인 replay와 혼동하지 말 것.

### B8. Prioritized Level Replay (PLR)

- **원리**: 학습 난이도(learning potential / regret)와 staleness 기반으로 레벨(시드/스테이크/덱)을 우선 재생해 커리큘럼을 자동화한다.
- **원논문**: *Prioritized Level Replay* — Minqi Jiang, Edward Grefenstette, Tim Rocktäschel (ICML 2021, PMLR 139, https://proceedings.mlr.press/v139/jiang21b.html).
- **Balatro FSD 적용 상태**: fresh-seed/level-curriculum PLR(Jiang et al. 2021) 학습 루프는 **미구현** `[미구현 / v44+ 후보]`. 다만 `main @ affc762`에는 **정적 다중 덱 혼합(`--deck-mixture`, `train_token_ppo.py:487`, `run_v32a_converge.py:2944`)** 및 **FDR 내부 opt-in additive PLR 우선순위 루프(`--fdr-weighted-selection`, `train_token_ppo.py:496`, `run_v32a_converge.py:2945`, `ppo_trainer.py:8819-8834`)**가 이미 구현되어 있다.
- **기대 효과**: 15덱×8스테이크 전이 시 저성공 도메인 우선 학습.
- **주의**: 평가는 sealed multi-deck 창에서 수행, 학습 분포와 평가 분포 분리. Rust/Python 양측 배선 필요(`NEEDS_CODE_FIX`).

### B9. Stop Regressing (HL-Gauss) — **[현재 표준 기본값]**

- **원리**: Value function을 scalar MSE 회귀 대신 분류(HL-Gauss 51-bin cross-entropy)로 학습해 스케일링 시 안정성과 표현 학습을 개선한다.
- **원논문**: *Stop Regressing: Training Value Functions via Classification for Scalable Deep RL* — Jesse Farebrother et al. (ICML 2024, https://arxiv.org/abs/2403.03950).
- **Balatro FSD 적용 상태**: **이미 적용** `[검증됨]`. `--critic-mode hl_gauss --critic-num-bins 51` (`train_token_ppo.py:1251,1277`; 현재 Wave 1 및 표준 실행 모두 사용). `val_ece_pwin_g`(calibrated undiscounted head)와 `valECE`(discounted critic, 구조적 floor)를 구분 해석(`AGENTS.md` §8.5).
- **조합/충돌 규칙**: **현재 검증된 표준 기본값**이다. 타 기법 단일변수 A/B 시에는 통제변수로 유지하되, critic 자체 개선 실험 arm(예: 지원 범위/bin 수/분포 손실 A/B)에서는 변경을 허용한다.

---

## 5. 자율학습 에이전트용 증상→처방 의사결정 매트릭스 (Metric Trigger → Action)

> **핵심 원칙 (No Artificial Ceiling)**:
> - **하드 불변 가드**는 안전·무결성(`NaN/Inf=0`, SLA, Public-State-Only, Sealed Holdout 격리)과 붕괴 방지(`CLS_COLLAPSE`, `DORMANT_HIGH`, `FREEZE_WARN`)에만 적용한다.
> - 그 외 모든 수치 트리거(`L3_e90`, `polE90`, `bsCos`, `cfTV`, `cSell`, `dorm%`)는 **현 4L 기준 진단 가이드라인**이며, 아키텍처 스케일·승률 구간·덱 확장 시 재보정 가능하고 모델 성장의 상한으로 사용하지 않는다.
>
> **자율 Fallback 평가 순서**: **§5.1(실패/정체 분류) → Tier 0(안전/위생/설정) → Tier 1(즉시 실행 가능 처방) → Tier 2(`NEEDS_CODE_FIX`, v44+ 에스컬레이션)**. 일치하는 **단일 규칙 1개**만 선택해 단일변수로 등록한다. 동일 설정·동일 실패의 반복 실행은 최대 1회 재시도, 미검증 축 혼합 금지.

### 5.1 실패/정체 판정 기준 (Failure & Stall Entry Conditions)

| 분류 | 정량/통계 진입 조건 | 기본 조치 |
|---|---|---|
| **Hard Fail (즉시 중단)** | `NaN/Inf > 0`, `error_count > 0`, SLA 위반(`softlocks > 0` / `refused_actions > 0` / `max_logit_diff != 0.0` / `latency_p95_ms > 100`), White-100 guard 위반(`< --white-guard-pct`) | 즉시 STOP → Tier 0 평가 |
| **Structural / Plasticity Fail** (`AGENTS.md §8.2`) | `CLS_COLLAPSE`(`clsE90 <= 16` 또는 `clsR < 0.60`), `DORMANT_HIGH`(`dorm% >= 20%`), `FREEZE_WARN`(`readout`/`macro_head` `update_ratio < 1e-5`), `SUB_ENT_LOW`(`sub_ent < 0.80`), `SHOP_ENT_NULL` | Tier 0/1 우선 점검 → 지속 시 Tier 2 |
| **Cold-Start Stall** | Scratch 런에서 **Gold-500 바닥 지속 AND White-100 / Mean Ante 상승 추세 부재** (White/중간 스테이크에서 정상 등반 중이면 조기 중단 금지) | Tier 1 (T1-1) |
| **Regression / Plateau Stall** | `N=500` 이항 표준오차(`SE ≈ 2.0–2.2pp`)를 고려해 단일 세그먼트 노이즈로 중단하지 않음. **다중 세그먼트 하락 추세(또는 paired McNemar / `>= 2σ` 유의 하락) + Mean Ante / White-100 동반 악화**, 또는 **연속 3세그먼트 이상**(또는 합의된 평가 창) Gold-500·Mean Ante 동시 정체 | Tier 0 → Tier 1 → Tier 2 |

> **순수 RL 역할 분리 (`cSell` / `dignity_guard`)**: 학습 보상에는 `cSell` 페널티가 없으며, `cSell`/`dignity_guard`는 승격 차단기(Hard Fail)가 아닌 **읽기 전용 진단 청진기(`warn` 권장)**다. 모델 승격·핵심 평가는 **순수 승률(Gold-500 / Unseen-500) + 전략적 플레이 다양성(`strategic_diversity`) + 하드 무결성/표현 건강성**으로 수행한다.

### 5.2 3-Tier 의사결정 매트릭스

#### Tier 0 — 안전·위생·설정 트리아지 (최우선 평가)

| ID | 증상 / Metric Trigger | 축 | 1차 처방 (Action) | 결정 / 비고 |
|---|---|---|---|---|
| **T0-1** | `NaN/Inf > 0`, `error_count > 0`, SLA 위반, OOM/크래시 | Hygiene | 직전 안정 체크포인트 롤백, 로그/메모리/dtype 원인 분리 | `STOP_AND_ESCALATE` (재시도 전 원인 확정) |
| **T0-2** | `CLS_COLLAPSE` + `v42_readout_mode=balance_gate` (`ARM-A3` 폐기 계보) | Axis A | `--v42-readout-mode replace`로 전환 (폐기 계보 제거, §1.3) | `LAUNCH_ARM` (기존 검증 플래그) |
| **T0-3** | `FREEZE_WARN`(`update_ratio < 1e-5`), `SUB_ENT_LOW`(`sub_ent < 0.80`), `SHOP_ENT_NULL` | Hygiene | 아키텍처 변경 전 LR/entropy floor/로깅 회귀부터 점검 (`AGENTS.md §8.2`) | `STOP_AND_ESCALATE` |
| **T0-4** | 과도한 LR로 인한 불안정(`staleness_kl` 급등 / policy collapse / 유의한 승률 급락 확인) | Config | 해당 계보의 직전 안정 LR 대비 **상대 하향(`0.3x–0.5x`)** (특정 절대값 고정 금지 — scratch/S&P/신규 아키텍처의 고LR 탐색 허용) | `LAUNCH_ARM` (단일변수 LR 조정) |

#### Tier 1 — 즉시 실행 가능 Fallback (`[검증됨]` / `[검증됨-브랜치]`, 코드 수정 불필요)

| ID | 증상 / Metric Trigger | 축 | 1차 처방 (Action) | 결정 / 비고 |
|---|---|---|---|---|
| **T1-1** | Scratch cold-start stall (Gold-500 바닥 + White-100/Mean Ante 무상승) | Axis B | **Kickstarting (B2)** (`--kl-anchor-checkpoint/--kl-beta0/--kl-kickstart-steps`) 또는 **Filtered BC → PPO (B3)** 중 택1 | `LAUNCH_ARM` (Filtered BC는 `feat/v43-wave-b-queue @ 5447098` 체리픽/머지 선행) |
| **T1-2** | **비-Verdant 파괴적 패닉 매각**(`cSell` 상승 + `joker_count_drop` / `final_hand_effort_retained` 악화) 또는 `hl1_fatal` / `MACRO_MISS` 정체 | Axis B | **Filtered BC (B3)** (`--max-csell` / `--max-hl1-fatal` 필터; `--dignity-guard-mode warn` 진단 전용 권장). 정당한 보스/시너지 매각은 억제하지 않음 | `LAUNCH_ARM` (`5447098` 머지 선행) |
| **T1-3** | 성능·신규 피처 활용 정체 **동반** 하의 `cfTV_nf < 0.01` 또는 `cfTV_h3 < 0.001` (`NEW_FEATURE_BLOCKS_PARTIAL`, TV 단독 최적화 금지) | Axis B | **Shrink & Perturb (B1)** — uniform S&P(`--warmstart-shrink-alpha/perturb-std/perturb-seed`, `lambda/sigma` 튜닝 가능) 또는 V42-R2 `--v42-sp-mode on_start` | `LAUNCH_ARM` (`--warmstart-shrink-alpha`는 1-seg 분리 필수, §6.4) |
| **T1-4** | `bsCos >= 0.85` 지속 (진단 참고 지표, Blind/Shop overlap) | Axis A | `--use-v43-phase-routed-pma` + `--use-v42-layer-fused-pma` 실제 활성 여부 확인(eval/ckpt config). 미활성이면 켜서 1회 A/B, 이미 ON이고 표현 병목 지속 시 T2-2 검토 | `LAUNCH_ARM` 또는 T2-2 |

#### Tier 2 — 코드 변경 에스컬레이션 (`NEEDS_CODE_FIX`, v44+ 대기열; Tier 1 소진/부적용 시에만 진입)

| ID | 증상 / Metric Trigger | 축 | 1차 처방 (Action) | 결정 / 비고 |
|---|---|---|---|---|
| **T2-1** | Tier 1 이후에도 `L3_e90 <= 11` 또는 `polE90 < 25` 지속 *(4L `d=256` 진단 기준선, 6L+ 재보정)* | Axis A | **PPG (A5)** (1순위) 또는 **DAAC/IDAAC (A6)** (택1) | `NEEDS_CODE_FIX` (`val_l3_grad_scale=0.0`은 임시 차단) |
| **T2-2** | Phase-Routed PMA ON 상태에서도 `bsCos >= 0.85` 및 표현 병목 지속 *(4L 진단 기준선)* | Axis A | **Per-Layer Independent Readout LN/Proj (A1)** | `NEEDS_CODE_FIX` |
| **T2-3** | S&P가 초기 승률 악화 또는 피처 활용(`cfTV_nf`) 정체 | Axis B | **Plasticity Injection (B5)** (0-shock parallel branch) | `NEEDS_CODE_FIX` |
| **T2-4** | Kickstarting / Filtered BC 이후에도 Scratch stall 지속 | Axis B | **JSRL (B4)** (ante reverse curriculum) | `NEEDS_CODE_FIX` |
| **T2-5** | 오프라인 Filtered BC 이후에도 비-Verdant 파괴적 매각/`MACRO_MISS` 정체 | Axis B | **SIL / PAIR (B7)** (online high-reward self-imitation) | `NEEDS_CODE_FIX` |
| **T2-6** | `dorm% >= 5%` 급증(특히 6L+ 이후) 또는 `DORMANT_HIGH >= 20%` | Axis B | **ReDo (B6)** (periodic dormant neuron recycling) | `NEEDS_CODE_FIX` (현재 4L `dorm=0.29%`) |
| **T2-7** | `4L → 6L+` 용량 확장 (§1.2 / `AGENTS.md §8.3` 게이트 통과 후, 6L을 최종 상한으로 두지 않음) | Axis B | `--num-layers` CLI 배선(`ppo_trainer.py:6403` 하드코딩 `4`) + **Kickstarting (B2)** | `NEEDS_CODE_FIX` (anchor 로드는 이미 호환) |
| **T2-8** | Roadmap #7 (15-Deck × 8-Stake 확장) | Axis B | **PLR curriculum (B8)** (현재 `--stake-mix`/`--deck-mixture` 및 opt-in `--fdr-weighted-selection`만 구현, fresh-seed 레벨 커리큘럼 미구현) | `NEEDS_CODE_FIX` |

### 운영 메모 (Operational Notes)

- **플래그 선검증**: 실험 등록 전 §6.4 테이블로 플래그 존재/스코프(`trainer` vs `converge` vs `eval` vs `trainer-only → --extra-train-flag`)를 확인한다. 미존재 플래그를 명령에 넣고 실행하지 않는다.
- **`NEEDS_CODE_FIX`**: 코드 변경(신규 플래그/모듈/loss)이 필요한 처방은 실행 arm으로 바로 등록하지 말고, 구현·단위테스트 태스크로 분리한다(기존 단일변수 A/B 슬롯을 오염시키지 않음).
- **최대 1회 재시도**: **동일 설정·동일 실패의 반복 실행**에만 1회 상한을 적용한다. 하이퍼파라미터 수정, 신규 아키텍처 또는 확장 스케일에서의 재검증은 새로운 가설로 허용한다.
- **미검증 축 혼합 금지**: *미검증* 축 A 기법과 *미검증* 축 B 기법을 동시에 켜지 않는다. 이미 단일변수 A/B로 검증·승격된 기법은 기준선 스택에 누적한다(§6.1).
- **Seed/Namespace 격리**: 각 arm은 고유 `--seed-prefix`/출력 디렉터리/`artifact-prefix`를 사용해 교차 오염을 방지한다. `GOLD_HOLDOUT*`/`SEALED_HOLDOUT*`는 금지, 개발 평가는 `GOLD_BENCH_0..499`/`DIAG_PROBE_W_0..99`/`STAKE_DIAG_0..99`만 사용한다.

---

## 6. 기법 조합 규칙 및 자율 적용 프로토콜

### 6.1 단일변수 A/B 및 검증 기법 누적 원칙

- 한 실험(arm)에서는 **미검증 축 2개 이상을 동시에 변경하지 않는다.**
- **검증 기법 누적(Graduation & Stacking)**: 단일변수 A/B로 승격 검증된 기법은 새 기준선 스택에 편입하여 축 A·축 B 개선이 누적되도록 한다. 동시 투입 금지는 *미검증* 가설에만 적용한다.
- 고정 조건(환경/동일 관측 버전 — 현재 `v11_zero_drop_p2`, 향후 `v12` 등 업그레이드 시 별도 단일변수 검증 — /시드 분포/예산 `cycles`/평가 창/dignity guard)은 비교 대상 arm 간 동일하게 유지한다.
- 학습률·배치·스케줄 등 최적화 하이퍼파라미터 변경은 그 자체로 별도 arm이다(예: Wave 1 A1 `3e-6` vs A2 `1e-5` 깨끗한 LR A/B, A2는 해당 시점·계보에서 22.0%로 악화).
- `start_checkpoint` lineage가 다른 arm은 단일변수 A/B가 아님을 보고서에 명시한다(예: A3는 `balance_gate` lineage 교란).

### 6.2 직교 호환 조합 vs 경쟁/대체 관계

| 관계 | 조합/대상 | 규칙 |
|---|---|---|
| **호환(직교)** | **PMA(A3) + Decoupled Readout(A4) + Shrink & Perturb(B1) / Plasticity Injection(B5)** | 서로 다른 축·다른 모듈에 작용. 단, 검증 순서는 하나씩: 먼저 축 A 단일변수 → 고정 후 축 B 단일변수. `cfTV_nf` 정체 시 S&P→PI 순차 비교. |
| **호환(보강)** | **A1 Independent Layer Readout LN/Proj + A3 Layer-Fused PMA** | 보강 조합 가능하나 A1 readout은 미구현이므로 별도 arm. |
| **경쟁/확장** | **A2 Direct Mean+Max Replacement vs A3 Multi-Query PMA** | 직접 대체로는 PMA의 query 기반 정보 선택을 못 살림. Layer-fused PMA(`--use-v42-layer-fused-pma`)와 결합 시 통합 가능하나, `replace` 단독 vs `layer-fused PMA`는 단일변수로 비교. |
| **대체(임시→정식)** | **`--v43-val-l3-grad-scale 0.0` (임시 block) vs PPG(A5) / DAAC(A6) (정식 분리)** | `0.0`은 L3 critic gradient 차단으로 L3 E90 반등(`9→11`)을 만들지만 정식 해법은 PPG/DAAC. 둘 도입 시 `val_l3_grad_scale` 조정 여부를 별도 변수로 검증. |
| **경쟁(택1)** | **PPG(A5) vs DAAC/IDAAC(A6)** | 둘 다 policy-value 분리 계열. 동시 도입 금지, 택1 후보. |
| **대체/순차** | **Kickstarting(B2) → S&P(B1) / Plasticity Injection(B5)** | warm-start inertia(B1/B5)와 cold-start transfer(B2)는 문제 상황이 다름. 같은 arm에 동시에 켜지 않는다. |
| **확장** | **Filtered BC(B3) → SIL/PAIR(B7)** | 오프라인 필터 BC로 초기 정책 확보 후 온라인 self-imitation 확장. 동시 투입 대신 단계적 검증. |
| **현재 표준 기본값** | **HL-Gauss(B9)** | 타 A/B 시 통제변수로 유지; critic 자체 개선 실험 arm에서는 변경 허용. |
| **금지/폐기** | **`balance_gate` (`ARM-A3` 폐기 계보)**, **Spectral 0% 재조사** | §1.3 참조. 특정 폐기 계보만 제외(다른 설계의 learnable gating 전반 금지 아님). |

### 6.3 자율 적용 프로토콜 (Agent Checklist)

1. **Read metrics**: 최신 eval JSON(우선순위: `gold500` → `white100`)과 steering report/progress에서 §5 트리거 지표(`L3_e90`/`polE90`/`clsR`/`bsCos`/`dorm%`/`cfTV_nf`/`cfTV_h3`/`hl1_fatal`/`missed_oneshot_total`/Win%, `strategic_diversity`, 진단 전용 `cSell`)를 읽는다. eval JSON을 1차 source of truth로 삼고 tail 평균과 최종 cycle 값을 구분한다.
2. **Identify trigger**: §5.1로 분류 후 §5.2를 Tier 0 → Tier 1 → Tier 2 순으로 평가해 첫 일치 **단일 규칙**을 선택하고 처방 1개를 고정한다.
3. **Pick single hypothesis**: 미검증 축 A 또는 축 B 중 하나만 변경한다. 나머지 조건(관측/시드/예산/critic/guard)은 기준선과 동일하게 고정한다.
4. **Parser-verify**: §6.4 테이블로 플래그 존재·스코프를 확인한다. 필요 시 `run_v32a_converge.py`의 `parse_converge_args`/`build_train_cmd` 또는 `train_token_ppo.py` `--help` 파싱 검증(CPU-only, 학습 실행 금지)을 수행한다. 미구현 처방은 `NEEDS_CODE_FIX`로 분리한다.
5. **Register isolated output/seed prefix**: 고유 `--seed-prefix`, 출력 디렉터리, `artifact-prefix`를 등록하고 `--start-checkpoint` lineage를 기록한다. `GOLD_HOLDOUT*`/`SEALED_HOLDOUT*` 사용 금지.
6. **Respect hardware & non-interference (`AGENTS.md §4`)**: 호스트 RAM 80% 이내를 유지하고 디바이스 경합을 피한다(MPS 동시 경합 주의; 병렬 실행 시 성능 수치 오염 여부 명시). 실행 중 학습 프로세스·`_native.abi3.so`·worktree를 건드리지 않는다.
7. **Audit result**: 완료 후 eval JSON/SLA(`softlocks==0`, `refused_actions==0`, `max_logit_diff==0.0`, `latency_p95_ms<=100`), NaN/Inf/오류 0, **전략적 플레이 다양성(`strategic_diversity`)**, 진단 전용 `dignity`/`cSell` 로그, 표현/행동 지표를 교차검증하고, `AGENTS.md` §8 보고 형식(Win & Death-Bucket, Strategic Play Diversity, Macro vs Subset `missed_oneshot`+`hl1_fatal`, Representation/Layer/Plasticity Health, Active Flags & root-cause verdict)을 충족하는 보고서를 남긴다. 동일 설정·동일 실패는 최대 1회 재시도 후 STOP.

#### Autonomous Fallback Agent Decision Record (출력 계약)

자율 Fallback 에이전트는 실패/정체 판정마다 아래 필드를 빠짐없이 기록해 의사결정 일관성과 감사 추적성을 보장한다.

```yaml
failed_arm: "<arm_id 또는 run 경로>"
failure_class: "HARD_FAIL | STRUCTURAL_FAIL | COLD_START_STALL | REGRESSION_PLATEAU"
matched_rule_id: "T0-1..T0-4 | T1-1..T1-4 | T2-1..T2-8"
axis: "Hygiene | Config | Axis A | Axis B"
decision: "LAUNCH_ARM | NEEDS_CODE_FIX | STOP_AND_ESCALATE"
selected_action: "<처방 1개 요약 및 단일 변경 변수>"
retry_count: "0 | 1" # 최대 1회
cli_scope_checked: true # §6.4 Scope 확인 및 parser 검증 완료 여부
```

### 6.4 CLI 플래그 검증표 (코드 교차검증)

> 검증 방법: `scripts/train_token_ppo.py`, `scripts/run_v32a_converge.py`, `src/balatro_fsd/training/segment_runner.py`, `src/balatro_fsd/training/ppo_trainer.py`, `scripts/eval_token_transformer.py`의 argparse/`build_train_cmd` 정적 검사(read-only). `file:line`은 `main @ affc762` 기준.
> **권장 단일 프리셋 (`feat/cli-cleanup-and-arg-fixes`)**: v43 Pure-RL 표준 실행 시 ~40개 `--extra-train-flag` 대신 **`--preset v43-{auto,mps,cuda,cpu}`**(`src/balatro_fsd/cli_presets.py`)를 사용한다.
> **Scope 표기**: `trainer` (`train_token_ppo.py`) · `converge` (`run_v32a_converge.py`) · `eval` (`eval_token_transformer.py`) · `trainer-only -> --extra-train-flag` (converge 미노출, token 단위 전달 필수) · `converge-only` (trainer 미노출) · `branch` (main 미병합).

| 플래그 | 상태 | Scope | 코드 근거 (`file:line`) | 비고 |
|---|---|---|---|---|
| `--v42-readout-mode` | `[검증됨]` | `trainer` / `converge` / `eval` | `scripts/train_token_ppo.py:335`, `scripts/run_v32a_converge.py:2921`, `src/balatro_fsd/training/segment_runner.py:687`, `scripts/eval_token_transformer.py:2498` | choices: `legacy`, `replace`, `direct_pool_replace`, `balance_gate` |
| `--v42-readout-gate-init` | `[검증됨]` | `trainer` / `converge` / `eval` | `train_token_ppo.py:347`, `run_v32a_converge.py:2926`, `eval_token_transformer.py:2508` | `balance_gate` 전용(폐기 계보) |
| `--v42-decoupled-readout` | `[검증됨]` | `trainer` / `converge` | `train_token_ppo.py:365`, `run_v32a_converge.py:2927` | A4 opt-in |
| `--use-v42-layer-fused-pma` | `[검증됨]` | `trainer` / `converge` | `train_token_ppo.py:375`, `run_v32a_converge.py:2928`, `segment_runner.py:695` | A3 opt-in |
| `--v42-pma-pol-queries` | `[검증됨]` | `trainer` / `converge` | `train_token_ppo.py:384`, `run_v32a_converge.py:2929` | 기본 4 |
| `--v42-pma-val-queries` | `[검증됨]` | `trainer` / `converge` | `train_token_ppo.py:390`, `run_v32a_converge.py:2930` | 기본 4 |
| `--v43-val-l3-grad-scale` | `[검증됨]` | `trainer` / `converge` | `train_token_ppo.py:396`, `run_v32a_converge.py:2931`, `segment_runner.py:702`, `token_model.py:1350-1361` | 범위 `[0.0,1.0]`; 기본 `None`(체크포인트 config 보존, fresh init 1.0) |
| `--use-v43-phase-routed-pma` | `[검증됨]` | `trainer` / `converge` | `train_token_ppo.py:405`, `run_v32a_converge.py:2932` | `--use-v42-layer-fused-pma` 필수 |
| `--use-v43-combat-macro-gate` | `[검증됨]` | `trainer` / `converge` | `train_token_ppo.py:414`, `run_v32a_converge.py:2933` | pointer_v1 + split phase + physics skip 필수 |
| `--v42-backbone-lr-mult` / `--v42-head-lr-mult` / `--v42-gate-lr` | `[검증됨]` | `trainer` / `converge` | `train_token_ppo.py:424,433,442`, `run_v32a_converge.py:2935-2937` | warm-start 안전 가드 |
| `--v42-apply-asymmetric-sp` | `[검증됨]` | `trainer-only -> --extra-train-flag` | `train_token_ppo.py:453`, `segment_runner.py:719`, `ppo_trainer.py:7087` | V42-R2 selective asymmetric S&P 스위치 (converge에서는 `--v42-sp-mode` 사용) |
| `--v42-sp-mode` | `[검증됨]` | `converge-only` | `run_v32a_converge.py:2938`, `segment_runner.py:753` | choices: `off`, `on_start`, `adaptive` |
| `--v42-sp-cooldown` | `[검증됨]` | `converge-only` | `run_v32a_converge.py:2942` | `adaptive` S&P 쿨다운(기본 4) |
| `--v42-sp-l0-2-lambda` / `--v42-sp-l3-val-lambda` / `--v42-sp-pol-lambda` / `--v42-sp-seed` | `[검증됨]` | `trainer` / `converge` | `train_token_ppo.py:463-481`, `run_v32a_converge.py:2939-2943` | V42-R2 3-tier S&P 하이퍼파라미터 |
| `--warmstart-shrink-alpha` | `[검증됨]` | `trainer-only -> --extra-train-flag` | `scripts/train_token_ppo.py:843`, `ppo_trainer.py:6569` | B1 uniform S&P, 기본 1.0=OFF. 적용 시 `ema_state_dict` 자동 재동기화. **다중 세그먼트 run에 유지 금지(1-seg 분리 실행)** |
| `--warmstart-perturb-std` | `[검증됨]` | `trainer-only -> --extra-train-flag` | `scripts/train_token_ppo.py:849`, `ppo_trainer.py:6570` | B1 uniform S&P, 기본 0.0=OFF. **1-seg 분리 실행** |
| `--warmstart-perturb-seed` | `[검증됨]` | `trainer-only -> --extra-train-flag` | `scripts/train_token_ppo.py:855`, `ppo_trainer.py:6571` | B1 uniform S&P, 기본 0 |
| `--critic-mode hl_gauss` | `[검증됨]` | `trainer` / `converge` | `scripts/train_token_ppo.py:1251`, `run_v32a_converge.py:2906` | B9, choices `scalar`/`hl_gauss` |
| `--critic-num-bins 51` | `[검증됨]` | `trainer` / `converge` | `scripts/train_token_ppo.py:1277`, `run_v32a_converge.py:2907` | 기본 51 |
| `--kl-anchor-checkpoint` | `[검증됨]` | `trainer` / `converge` | `scripts/train_token_ppo.py:163`, `run_v32a_converge.py:2909`, `ppo_trainer.py:6888` | B2 Kickstarting anchor (`kl_beta0 > 0`일 때만 로드) |
| `--kl-beta0` | `[검증됨]` | `trainer` / `converge` | `scripts/train_token_ppo.py:1413`, `run_v32a_converge.py:2910` | trainer 기본 0.05, converge preset `DEFAULT_KL_BETA0` |
| `--kl-kickstart-steps` | `[검증됨]` | `trainer` / `converge` | `scripts/train_token_ppo.py:1289`, `run_v32a_converge.py:2911`, `policy_math.py:2235` | env-step 기준 beta→0 선형 감쇠 |
| `--combat-ent-mult` | `[검증됨]` | `trainer-only -> --extra-train-flag` | `scripts/train_token_ppo.py:1327` | 기본 0.35; Wave 1 `0.0` 사용 |
| `--stake-mix` | `[검증됨]` | `trainer` / `converge` | `scripts/train_token_ppo.py:173`, `scripts/run_v32a_converge.py:2903`, `segment_runner.py:594` | episode별 stake mixture(range 표기 가능). per-segment stake curriculum 플래그는 없음 |
| `--white-guard-pct` | `[검증됨]` | `converge-only` | `scripts/run_v32a_converge.py:2995` | White guard 기준. trainer 인자 아님 |
| `--dignity-guard-mode` | `[검증됨]` | `converge-only` | `scripts/run_v32a_converge.py:2997` | choices `warn/block/off`; legacy `--dignity-guard` alias 존재. **순수 RL 승격 차단기(`block`) 대신 진단 전용(`warn`) 권장** |
| `--use-ema-eval` | `[검증됨]` | `converge` / `eval` | `scripts/run_v32a_converge.py:3072`, `scripts/eval_token_transformer.py:2403` | trainer 인자 아님 |
| `--no-start-checkpoint-use-ema` | `[검증됨]` | `converge-only` | `scripts/run_v32a_converge.py:3074` (반대형 `--start-checkpoint-use-ema` BooleanOptionalAction), `scripts/run_v41.py:337`, `scripts/run_v42.py:257,532` | `--start-checkpoint-use-ema`의 negative boolean form |
| `--use-v41-cls-readout` | `[검증됨]` | `trainer` / `converge` / `eval` | `scripts/train_token_ppo.py:292`, `run_v32a_converge.py:2916`, `eval_token_transformer.py:2462` | v41 adapter |
| `--v41-cls-readout-init-std` | `[검증됨]` | `trainer` / `converge` / `eval` | `scripts/train_token_ppo.py:300`, `run_v32a_converge.py:2917`, `eval_token_transformer.py:2471` | v41 adapter init |
| `--use-v41-new-feature-adapter` | `[검증됨]` | `trainer` / `converge` / `eval` | `scripts/train_token_ppo.py:309`, `run_v32a_converge.py:2918`, `eval_token_transformer.py:2480` | v41 adapter |
| `--v41-new-feature-init-std` | `[검증됨]` | `trainer` / `converge` / `eval` | `scripts/train_token_ppo.py:317`, `run_v32a_converge.py:2919`, `eval_token_transformer.py:2489` | v41 adapter init |
| `--v41-adapter-lr-mult` | `[검증됨]` | `trainer-only -> --extra-train-flag` | `scripts/train_token_ppo.py:326`, `scripts/run_v42.py:200`, `scripts/run_v41.py:264` | converge 직접 인자 아님 |
| Filtered BC collector/trainer flags (`--max-csell`, `--max-hl1-fatal`, `--out-filtered`, `--dataset`) | `[검증됨-브랜치]` | `branch` | `feat/v43-wave-b-queue` commit `5447098`: `scripts/collect_filtered_winner_bc.py`, `scripts/train_filtered_winner_bc.py` | main `affc762` 미병합 — 사용 시 체리픽/머지 필요 |
| 제거된 dead 플래그 (`--init-checkpoint`, `--value-mean-override`, `--value-std-override`, `--pipelined-rollout`, `run_v31c_converge.py --resume`/`--plan-only`) | `[제거됨]` | — | `feat/cli-cleanup-and-arg-fixes` | 테스트 참조 0건 무영향/중복 alias 정리 |
| `--preset v43-{auto,mps,cuda,cpu}` | `[검증됨-브랜치]` | `trainer` / `converge` | `src/balatro_fsd/cli_presets.py` (`feat/cli-cleanup-and-arg-fixes`) | Pure-RL v43 단일 프리셋 (`--init-from-ema` BooleanOptionalAction 지원) |
| `--num-layers` (6L+ student 생성) | `[미구현 / v44+ 후보]` | — | `src/balatro_fsd/training/ppo_trainer.py:6403` (`num_layers=4` 하드코딩) | `NEEDS_CODE_FIX` — 6L+ scaling 선행 조건 |
| PPG / DAAC / IDAAC | `[미구현 / v44+ 후보]` | — | 대응 CLI 플래그/모듈 없음 | `NEEDS_CODE_FIX` |
| JSRL / Plasticity Injection / ReDo / SIL / PAIR | `[미구현 / v44+ 후보]` | — | 대응 CLI 플래그/모듈 없음 | `NEEDS_CODE_FIX` |
| PLR curriculum (15-Deck × 8-Stake) | `[미구현 / v44+ 후보]` | — | 트레이닝 레벨 PLR 플래그 없음(FDR 내부 additive PLR은 별개) | `NEEDS_CODE_FIX` |

### 6.5 한계·주의

- 본 문서의 기준선 수치는 `main @ affc762` 시점 스냅샷이며, 승격 체크포인트 갱신 시마다 최신 eval JSON으로 대체해 해석한다.
- `artifacts/` 하위 산출물은 untracked 로컬 데이터로 git 이력에 포함되지 않으며, 수치 재현 시 해당 시점의 eval JSON 존재 여부를 확인한다.
