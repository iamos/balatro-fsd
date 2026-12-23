# Balatro FSD 강화학습(RL) · Laya LoRA 통합 벤치마크 리포트

**최종 목표**: 모든 스테이크(White → Gold Stake)에서 **Ante 8 보스 블라인드 클리어**가 가능한 FSD AI 구축.

---

## 1. 9개 모델 500판 고정 시드 아레나 종합 비교 (`White Stake, Red Deck`)

- Rust/BC/Laya 계열은 동일 시드 `FSD_BENCH_0..499`, SB3 `MaskablePPO` 4종은 동일 미공개 정수 시드 `10000000..10000499` (500판, `max_steps=2000`, `deterministic=True`) 기준 실측입니다.
- 전 모델 **소프트락 `0건` / 거부된 액션 `0건`** 달성.

| 순위 | 모델 / 트랙 | 학습량 / 방식 | Ante 8 승률 | 최대 도달 Ante | 평균 도달 Ante | 평균 돌파 블라인드 | 평균 에피소드 길이 | 추론 지연 (ms) | 소프트락 / 거부 |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **Hybrid v3 (Rust 솔버 + 휴리스틱)** | 무학습 (규칙 + Bit-exact 솔버) | **2.8% (14/500)** | **10** | **3.588** | **9.120** | 83.74 | **0.001** | 0 / 0 |
| **2** | **PPO `25m-bigbatch` (`384,384`, `batch=8192`)** | 순수 PPO `25.0M` 스텝 (CPU `17.9k FPS`) | 0.0% (0/500) | 6 | 2.150 | 4.718 | 68.36 | ~0.2 | 0 / 0 |
| **3** | **PPO `25m-base` (`256,256`, `batch=4096`)** | 순수 PPO `25.0M` 스텝 (CPU `15.8k FPS`) | 0.0% (0/500) | 6 | 2.118 | 4.664 | 65.19 | ~0.2 | 0 / 0 |
| **4** | **PPO `25m-deep` (`512,512`, `ent=0.015`)** | 순수 PPO `25.0M` 스텝 (CPU `13.2k FPS`) | 0.0% (0/500) | 6 | 2.116 | 4.654 | 75.97 | ~0.3 | 0 / 0 |
| **5** | **PPO `25m-blind-heavy` (`256,256`)** | 순수 PPO `25.0M` 스텝 (CPU `15.7k FPS`) | 0.0% (0/500) | 6 | 2.098 | 4.538 | 66.86 | ~0.2 | 0 / 0 |
| **6** | **19M Entity Transformer BC + Rust 솔버** | MPS BC `109.5k` 스텝 (`val_acc 81.80%`) | 0.0% (0/500) | 7 | 1.952 | 3.856 | 35.15 | 7.41 | 0 / 0 |
| **7** | **4.8M Entity Transformer BC + Rust 솔버** | MPS BC `109.5k` 스텝 (`val_acc 82.46%`) | 0.0% (0/500) | 7 | 1.814 | 3.388 | 30.50 | 6.94 | 0 / 0 |
| **8** | **Laya + MLX LoRA + Rust 솔버** | MLX LoRA `12k` 분기 (`val_acc 35.1% → 90.25%`) | 0.0% (0/500) | 6 | 1.592 | 2.590 | 24.91 | 11.13 | 0 / 0 |
| **9** | **Base Laya (zero-shot) + Rust 솔버** | 무학습 `convaiinnovations/laya` | 0.0% (0/500) | 6 | 1.478 | 2.288 | 22.15 | 11.05 | 0 / 0 |

---

## 2. 실험별 세부 분석 및 병목 진단

1. **Hybrid v3 (Rust 솔버 + 휴리스틱)가 현재 압도적 1위인 이유**:
   - 전투(`PlayHand` 1~5장 + 조커 배치 순서)를 `balatro-solver`가 bit-exact로 처리하고, 상점 `$25` 이자·초반 조커 확보·업그레이드 판매·바우처·플러시/페어 보존 디스카드가 오차 없이 결합되어 **500판 중 14승(2.8%), 최대 Ante 10**을 달성.
2. **순수 PPO 4종 (총 1억 스텝) 비교 결과**:
   - `25m-bigbatch` (`384,384`, `n_envs=256`, `batch_size=8192`, `lr=2e-4`, `gamma=0.998`)가 4종 중 1위(`mean_ante=2.150`, `mean_blinds=4.718`).
   - 그러나 **500개 이산 액션(1~5장 카드 조합을 전부 인덱스로 학습)**을 바닥부터 탐색하는 구조적 한계 때문에, 2,500만 스텝에서도 Ante 6을 넘지 못함.
3. **19M BC vs 4.8M BC (`Entity Transformer`)**:
   - 오프라인 검증 정확도는 4.8M(`82.46%`)이 근소하게 높았으나, 실제 500판 아레나 플레이에서는 **19M BC(`mean_ante=1.952`, `blinds=3.856`)가 4.8M(`1.814`, `3.388`)를 명확히 앞섬**.
   - 다만 BC 모델들은 아직 **RL 파인튜닝(자체 플레이 중 발생하는 분포 이탈 보정)**을 거치지 않아 평균 에피소드 길이(`35.15`)가 짧고 Ante 1~2에서 조기 탈락하는 비율이 높음.
4. **Laya + MLX LoRA (`val_acc 35.10% → 90.25%`)**:
   - 전략 분기 데이터(`shop`, `pack_opening`, `blind_select`) 12,000건 × 3 Epoch만으로 정확도가 **`35.1% → 90.25%`**로 급상승했고, 아레나에서도 Base Laya 대비 모든 지표가 상승(`mean_ante 1.478 → 1.592`, `blinds 2.288 → 2.590`).
   - 성적이 BC보다 낮았던 직접적 원인은 **`laya_lora_train.jsonl`에 `selecting_hand`(Play vs Discard 판단) 예제가 포함되지 않아**, 전투 중 디스카드 판단이 zero-shot 수준으로 남아있었기 때문.

---

## 3. 최종 단일 챔피언 트랙 제안

### 우선 추천: **트랙 ① — `Rust 솔버 + 19M Entity Transformer (BC → BigBatch PPO 하이브리드 웜스타트)`**
1. **이유**:
   - 이미 Windows `.dll` / `balatro-infer` 통합에 가장 적합한 경량 구조(539K/4.8M/19M)이며, 실전 아레나에서 `19M BC`가 `Laya + LoRA`보다 이미 우위(`mean_blinds 3.86` vs `2.59`)이고 추론 지연도 더 빠름(`7.41ms` vs `11.13ms`).
   - 순수 PPO 실험에서 검증된 최적 세팅(`bigbatch`: 큰 배치 `8192`, `gamma=0.998`, `lr=2e-4`)을 **500개 카드조합 액션이 아닌 26개 매크로 전략 액션 + `balatro-solver` 전투 전담 환경**에 붙여 `19M BC` 체크포인트에서 1억~2억 스텝 PPO 파인튜닝을 진행하면 `Hybrid v3(2.8%)`를 크게 넘어설 잠재력이 가장 높음.
2. **Laya + LoRA 활용 방식 (교사/보조 트랙 ②)**:
   - `selecting_hand`까지 포함해 LoRA를 추가 학습시키거나, 상점 조커 시너지가 까다로운 고스테이크 데이터를 `Laya + LoRA`로 생성해 `19M Entity Transformer`에 증류하는 교사(Teacher) 파이프라인으로 유지.
3. **Entity-Token 2L Transformer 트랙 (`feat/entity-token-transformer`, Phase 3D)**:
   - **기준선**: `entity_token_2l_native_det_phase_multi.pt` BC 1000+1000 **1042/2000 (52.1%)** (Fixed 513, Blind 529; mean ante 7.179 / 7.278). P2 macro-KL c3 1049/2000 (+0.35pp, `p=0.752`)는 승격 보류.
   - **진단**: 병목은 아키텍처가 아니라 online 학습량(최대 98k transitions, 단일 순차 env ~380 steps/s)과 정책 동결(`approx_kl 0.0008–0.002`). P1 detach / P3 DAgger / P4 value clipping·LR decay는 기각했고 추가 DAgger 반복은 중단한다.
   - **Step 0 (44-token schema) — 완료**: 슬롯 상한 `hand=16, jokers=10, consumables=4, shop=8, pack=5`(43 entity + 1 global = 44), truncation counter/로깅, 패딩 그래디언트 희석 방지 테스트. 29-token BC의 `pos_embeddings` slot-remap warmstart로 8 epochs BC(`val KL 0.1130`). native dual-gate 1000+1000 **`1061/2000` (53.05%)** (Fixed 534, Blind 527; 기존 1042/2000 대비 +19), `truncation 0`, SLA 통과 → **게이트 통과**.
   - **Step 1 (Rust native token pipeline) — 완료**: `balatro-core` token encoder 포팅(bit-exact parity), `NativeHybridVecEnv`/`RustHybridVecEnv`/`NativeEvalArena` token + `obs_v4` 동시 zero-copy 버퍼, 병렬 collector 전환. parity/결정성 테스트 및 throughput **`5.2k–6.6k steps/s`** 확인 → **게이트 통과**.
   - **Step 2 (장기 online PPO)**: `1M → 5M → 10M` transitions, `approx_kl 0.008–0.015`, teacher KL 감쇠 후 개선. 평가 3단 게이트: 500+500 추세/붕괴 감지 → 1000+1000 paired McNemar(`p<0.05`, Fixed/Blind 양쪽 비하락) → 별도 sealed holdout 최종 승격 후보.
   - **Step 3 (더 강한 teacher)**: main `entity_2l_mlp_critic_pbt_champion.zip`(Fixed 65.0% / Blind 63.0%) teacher, `_teacher_logits_and_value`의 `vf_features_extractor` 명시 경로 + `max_abs_diff < 1e-5` value 패리티 테스트, 1회성 BC warmstart 후 즉시 online PPO.
   - **Step 4 (조건부)**: 65% 벽/EV 붕괴 확인 시에만 아키텍처 변경 검토. `d_model % nhead == 0`, `head_dim >= 32`, `d_model=256, nhead=4` 기준선 유지. 모든 평가에서 `softlocks==0`, `refused==0`, `max_logit_diff==0.0`, `latency_p95<=100ms`를 유지한다.

4. **다음 실행 순서 (합의된 3원칙 기준)**:
   1. **Windows 11 실게임 패리티 1회 점검**: 현재 1위인 `Hybrid v3` (`balatro-infer --serve`) + `19M BC` 사이드카를 [BalatroFSD.lua](../mods/balatro_fsd_bridge/BalatroFSD.lua)에 연결해 실게임 JSON 덤프 오차 `0` 검증.
   2. **단일 챔피언 본학습**: `balatro-solver` + `19M Entity Transformer` 하이브리드 PPO 트레이너를 로컬 GPU 환경에서 1억+ 스텝 장기 학습 → White Stake 고승률 확보 후 Blue/Gold Stake 커리큘럼 확장.
