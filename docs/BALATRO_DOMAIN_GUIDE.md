# Balatro FSD — 도메인 지식 & RL 튜닝 가이드

> 출처 참고: [`namu.wiki/w/Balatro#s-3`](https://namu.wiki/w/Balatro#s-3) (게임플레이 시스템) 및 `balatro-fsd` 누적 텔레메트리([`EXPERIMENT_LOG.md`](./EXPERIMENT_LOG.md)).
> 용도: 모델 학습 결과(`reports/handoff_latest.json`)를 분석해 **관측 피처(`obs`)·보상(`reward`)·매크로 액션(`macro`)·전술 솔버** 튜닝 방향을 결정할 때 참조하는 도메인 기준서.

---

## 1. 점수 계산 공식과 Ante 지수 스케일링
- **기본 공식**: $\text{최종 점수} = (\text{족보 기본 칩} + \text{득점 카드 칩} + \text{조커 }+Chips) \times (\text{족보 배수} + \text{카드/조커 }+Mult) \times \prod (\times Mult)$
- **Ante별 구간 성격 (White Stake 기준)**:
  - **Ante 1~2 (초반 저점 구간)**: 기본 칩과 소폭 $+Mult$만으로 돌파 가능. 이 구간에서는 $25 이자 종잣돈을 모으면서 즉전력 $+Mult / +Chips$ 조커 1~2장으로 버티는 것이 핵심.
  - **Ante 3~4 (전환 벽 — 현재 최다 탈락 구간)**: 요구 칩이 가파르게 올라 단순 $+Mult$ 조커만 5장 채워서는 컷을 못 넘김. **초반용 약한 조커를 매각하고 $\times Mult$ 조커·스케일링 조커(Green Joker, Ride the Bus, Constellation, Hologram 등)로 갈아타야 하는 시점.**
  - **Ante 5~8 (지수 스케일링 구간)**: $\times Mult$ 다중 곱연산(예: $\times 1.5 \sim \times 3.0$ 이상), 행성 레벨링된 주력 족보(칩 $\times$ 배수 동시 상승), 덱 내 Steel/Glass/Red Seal 카드가 승패를 가름.
- **엔지니어링 시사점**:
  - Rust 솔버(`balatro-solver`)는 `--optimize-order` opt-in(기본 `False`) 시 조커 순서(`+Mult` 왼쪽 → `×Mult` 오른쪽) 최적화를 제공함.
  - 현행 v3.0 전략 신경망은 **엔티티 토큰 관측(`v7` / `v8_physics` / `v9_all_deck` / `v10_zero_drop` / `v11_zero_drop_p2`)**을 보고 순수 RL(Ante 8 승리 보상)로 $\times Mult$ 확보·전환을 학습함(`obs_v2.1`은 레거시 평면 인코더 호환용).

---

## 2. 조커(Joker) 4대 역할 및 슬롯 운용
발라트로의 기본 5개 조커 슬롯은 역할 분담과 교체가 핵심이다:
1. **Chips 조커** (예: Runner, Square, Blue Joker, Stuntman): 초반~중반 족보 칩 부족을 보완.
2. **+Mult 조커** (예: Green Joker, Ride the Bus, Supernova, Fortune Teller): 반드시 **왼쪽**에 배치해 이후 $\times Mult$의 밑수를 키움.
3. **×Mult 조커** (예: Cavendish, Card Sharp, Blackboard, Constellation, Hologram, Blueprint/Brainstorm): **오른쪽**에 배치해 후반 지수 성장을 담당. Negative 에디션이 아닌 한 Ante 4 전후로 최소 1~2개 필수.
4. **경제/유틸리티 조커** (예: Golden Joker, Cloud 9, Rocket, Mail-In Rebate, Egg, Riff-Raff): 초반 자금 회전용이며, 후반 컷이 빡빡하면 매각(`SellCard`)해 전투용 $\times Mult$로 치환.

- **튜닝 체크포인트 (진단용)**:
  - `mean_jokers_held_ante4`가 ~4.98인데 Ante 4 탈락이 많다면 "슬롯은 찼으나 약한 초반 조커를 안 팔고 버티는 상태". 보상 셰이핑을 추가하는 대신 Pure-RL 신용 할당과 상점/전투 가치 학습 상태를 점검.

---

## 3. 포커 족보, 행성 카드(Planet) 및 덱 압축(Deck Thinning)
- **족보 집중 전략**: 12종 족보를 골고루 올리는 것보다 **주력 1~2개 족보**(예: Pair/Two Pair, Flush, Full House, Straight)에 행성 카드를 몰아주는 편이 기댓값이 훨씬 높음.
  - 현행 `v7..v11_zero_drop_p2` 엔티티 토큰 관측이 핸드 레벨·족보 정보를 제공함(`obs_v2.1`은 레거시 평면 인코더 호환용).
- **타로(Tarot) & 스펙트럼(Spectral) 활용 (`View Deck` 정보 활용)**:
  - **덱 압축 (`The Hanged Man`)**: 약한 저랭크 비강화 카드를 지워 주력 족보 드로우 확률을 상승시킴.
  - **고효율 복제 (`Death`)**: 우측 카드 효과를 좌측 카드에 덮어쓰므로 Red Seal / Glass / Steel / Polychrome 카드를 불려 기댓값 극대화.
  - **강화 & 씰**: `Steel Card`(손에 들고 있으면 $\times 1.5$), `Glass Card`($\times 2$), `Gold Card`(라운드 종료 +$3), `Blue Seal`(라운드 종료 행성 생성), `Purple Seal`(디스카드 시 타로 생성).
- **서브셋 선택 아키텍처 (구현 완료)**:
  - 현행 `pointer_v1 + SubsetScorerHead`는 최고점 핸드 1개에 고정되지 않고 합법적인 Play/Discard 서브셋 전체에서 신경망 정책이 직접 선택할 수 있음(Steel/Blue/Gold Seal 보존 및 Scaling 조커 파밍 플레이 가능).

---

## 4. 경제($), 이자(Interest) 및 블라인드 스킵 규칙
- **이자 규칙**: 라운드 종료 시 보유 자금 `$5`당 `$1` 이자 지급, 기본 상한 **`$25`(= 매 라운드 `+$5`)** (Seed Money `$50`, Money Tree `$100`).
- **남은 핸드 보너스**: 라운드 클리어 시 **남은 Hand 1회당 `+$1`** 지급 → 1방 클리어 가능한 패를 두고 불필요하게 핸드를 쪼개면 점수뿐 아니라 돈 손실이 발생.
- **상점 리롤 타이밍**:
  - 이자 캡(`$25`) 미만에서는 무리한 리롤을 피하고 자금 축적 우선(단, 다음 보스를 못 깰 게 명백한 응급 상황 제외).
  - `$25` 초과분(또는 $30+) 여유 자금으로 `Reroll`을 돌려 $\times Mult$ 조커·핵심 행성을 찾는 것이 `Hybrid v3` 승률의 핵심 비결(`pct_rounds_at_interest_cap_25 ≈ 43%`).
- **Small / Big Blind 스킵과 태그**:
  - 스킵 시 클리어 보상($3~$4+)과 **상점 1회 방문 + 스케일링 조커 성장 기회**를 포기하게 됨.
  - 예외적으로 가치가 높은 태그(Negative Tag, Polychrome Tag, 무료 Rare Joker, Investment Tag $25 등) 외에는 대체로 플레이 후 상점을 여는 편이 안정적.

---

## 5. 주요 패인 보스 블라인드(Boss Blind) 카운터 매트릭스
우리 아레나 텔레메트리(`top_killer_bosses`)에서 반복적으로 등장한 치명적 보스별 대응 전략:

| 보스 블라인드 | 효과 | 현재 엔진 상태 & 차후 튜닝 방향 |
| :--- | :--- | :--- |
| **The Wall** | 목표 칩 4배 | Ante 4~6 최대 패인. $\times Mult$ 조커 조기 확보 + Glass/Steel/행성 집중 투자 필요 |
| **The Needle** | **핸드 1회만 플레이 가능** (목표칩 1x) | 첫 턴에 모든 Discard를 소진해서라도 **최고 족보 1방**을 맞춰야 함 (불필요 조기 Play 억제) |
| **The Mouth** | 이번 라운드 **처음 낸 족보 종류만** 인정 | 첫 핸드 선택이 전체 라운드를 잠금 → 1핸드에 비주력 족보(예: High Card)로 간보기 금지 |
| **The Flint** | 기본 족보 Chips와 Mult 절반 | 조커 자체의 $+Chips / +Mult / \times Mult$ 및 카드 강화 의존도가 높은 빌드로 대응 |
| **The Manacle** | 핸드 크기 `-1` | 5장 족보(Flush/Straight/Full House) 성립이 급감 → Pair/High Card 백업 또는 덱 압축 중요 |
| **The Water** | **Discard 0회**로 시작 | 첫 8장 패 안에서 바로 족보가 나와야 함 → 핸드 크기/낮은 난이도 족보/강화 카드 유리 |
| **The Club / The Head / The Goad / The Window** | 특정 문양 카드 전체 무효화(디버프) | 단색 Flush 몰빵 시 직격탄. 2개 이상 문양 균형 또는 족보 다변화·조커 매각/보스 리롤 대응 |
| **Verdant Leaf** | **조커 1장 팔 때까지** 모든 카드 무효화 | 현행 `pointer_v1`의 `POINTER_ACT_SELL_JOKER`(최대 10 조커 슬롯)로 처리(`macro_v2` `SELL_JOKER_0..4`는 레거시 호환) |
| **Cerulean Bell** | 매 턴 강제 선택 카드 1장 고정 | `PointerMask::card_forced_mask` 및 `smart_discard_indices`에서 강제 포함 처리 완료(`choose_consumable_targets`는 `legacy-heuristic` 전용) |

---

## 6. 텔레메트리(`failure_telemetry_blind_500`) → 튜닝 의사결정 규칙 **[아카이브 / 폐기 — Phase 1–2 레거시]**

> **현행 Pure-RL 원칙 (`AGENTS.md §3, §8`)**: 아래 표의 보상 셰이핑 보너스/페널티(`early_joker_bonus`, `zero_discard_penalty`, `cSell` 페널티 등) 및 `ent_coef` 하드 상한(`0.020`)은 **Phase 1–2 레거시로 폐기**되었다. 현행 학습은 **순수 Ante 8 승리(`+1.0`) + 전략적 플레이 다양성 + 표현 건강성**을 최적화하며, 튜닝 의사결정은 [`docs/RL_METHODOLOGY_PLAYBOOK.md`](RL_METHODOLOGY_PLAYBOOK.md)를 따른다.

| 관측된 텔레메트리 징후 | 원인 해석 (도메인 관점) | 우선 적용할 튜닝 액션 |
| :--- | :--- | :--- |
| `pct_rounds_at_interest_cap_25 < 25%` & Ante 4 급락 | 초반 상점 과소비로 이자 `$5/라운드` 상실 → 후반 리롤 불가 | `early_joker_bonus` 축소, `interest_cap_bonus` 상향, `Hybrid v3` BC 웜스타트 |
| `unused_consumables_at_death_avg > 0.5` | 행성/타로를 들고만 있다가 파워업 없이 사망 | `consumable_use_bonus`↑, 사망 시 `unused_consumable_penalty`↑ |
| `zero_score_discard_waste_rate_pct > 32%` | 높은 `ent_coef` 또는 무의미한 족보 노리기 남발 | `ent_coef` 상한(`0.020`) 제한 + `zero_discard_penalty` 적용 |
| `mean_jokers_held_ante4 ≈ 5.0` & Ante 4 탈락 다수 | 초반 잡조커로 5슬롯이 꽉 차서 $\times Mult$ 교체가 안 일어남 | `SellCard` 후 고가치 조커 구매 시퀀스 보상 / 오라클 데이터 보강 |
| `The Mouth` / `The Needle` 사망 급증 | 1핸드 제약·족보 고정 보스 조건을 전술 솔버/보상이 미반영 | 보스 블라인드 조건을 고려한 전술 솔버·핸드 선택 필터링 추가 |
