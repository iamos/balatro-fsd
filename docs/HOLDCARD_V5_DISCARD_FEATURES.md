# Hold Card — v5 `discard_value` Combat Scalars (`entity_token_v5`, `deck_summary` 64→66)

**Status**: DESIGN LOCKED / ON HOLD (2026-12-18). 코드 수정·빌드 없음. 아래 트리거 조건이 충족될 때만 단일 변수로 구현한다.

**Related**: `entity_token_v4` (`deck_summary` 48→64, `43e015e`), `docs/EXPERIMENT_LOG.md` 2026-12-18 항목, `MASTER_PLAN.md` Phase 3D.

---

## 1. 목적과 피처 정의

Discard/PlayHand 판단에 필요한 **counterfactual 기대값** 2종을 명시적 스칼라로 제공한다.

1. **`best_discard_ev`**
   - 정의: 현재 `smart_discard_indices`가 고른 picks로 카드를 버렸을 때, 공개 카드 풀의 hypergeometric 분포로 추정한 다음 턴 최선 플레이 기대 점수.
   - 정규화: `min(2.0, best_discard_ev / blind_chips)` — 기존 solver feature(`best_score / remaining` ratio)와 동일한 `[0, 2]` 스케일.
   - 구현: 전수 draw 조합 enumeration 없이 rank/suit multiplicity DP + 점수 proxy 사용. `Game` clone/step을 족보별로 반복하지 않는다.
2. **`discard_upgrade_prob`**
   - 정의: 같은 discard 조건에서 1회 discard 후 현재 `combat.expected_score`를 **초과**하는 족보가 성립할 확률.
   - 정규화: `clamp01` (`[0.0, 1.0]`).

두 값 모두 **Public-State-Only**를 엄수한다: RNG seed, draw pile 순서, 미공개 카드 참조 금지. `StateSnapshot`의 공개 필드(hand, `deck_summary.remaining_rank_counts`/`remaining_suit_counts`, `discards_left`, `deck_remaining`, joker key, `round_played_hands`, `poker_hands`, blind 정보)만 사용해 native/live parity를 유지한다.

---

## 2. 계산 위치와 속도

- **순수 추정 함수는 `balatro-solver`**: 입력은 공개 정보 구조체(hand 카드, draw pile rank/suit 카운트, discards/deck_remaining, joker key 목록, blind 제약, 종족 레벨, 현재 `expected_score`, discard picks). `estimate_discard_features(...) -> (f64, f64)`.
- **호출 지점은 `balatro-infer`**: `smart_discard_indices`를 이미 호출하는 `hybrid_env.rs` / `eval_arena.rs` / `main.rs`에서 계산해 `CombatSolution`/`CombatHint`에 2개 `f64` 필드로 전달.
- **encoder는 전달받은 값만 기록**: `balatro-core`의 encoder는 `Game`/`StateSnapshot`만으로 재계산하지 않고 `CombatHint`의 2개 스칼라를 새 컬럼에 정규화해 쓴다.
- **알고리즘**:
  - Rank multiplicity DP(Pair/Two Pair/Trips/Quads/Full House) — 13 ranks, `r <= 5`.
  - Suit multivariate hypergeometric(Flush/Straight Flush).
  - Straight window 근사(10 windows)와 union 근사(`1 - Π(1-p_T)` 또는 포함-배제 절단).
  - 점수 proxy: 현재 `poker_hands` 레벨 + `combat.expected_score` 비례 상수 + joker key 보정.
- **속도 목표**: 호출당 **5~20µs**. 현재 native throughput(≈14.8k steps/s)과 eval p95(≈4.5–7ms, SLA 100ms)에서 **수% 미만 오버헤드**로 무시 가능. `evaluate_subset`식 Game clone을 족보별로 반복하면 수백 µs~1ms가 되므로 금지.

---

## 3. 예외 처리

- **discard 불가/비권장**: `phase != selecting_hand`, `combat.is_none()`, `discards_left == 0`, `smart_discard_indices`가 빈 picks 반환 → `(0.0, 0.0)` sentinel.
- **draw 불가**: `deck_remaining == 0` 또는 `r = min(picks.len(), deck_remaining) == 0` → `upgrade_prob = 0.0`, `best_discard_ev`는 kept hand 기준 best score(또는 0.0).
- **Cerulean Bell**: `forced_selection` 카드는 `smart_discard_indices` picks에 항상 포함되므로 그대로 `k`에 반영.
- **Banner (`j_banner`)**: discard 후 `discards_left' = discards_left - 1`만큼 chips 보너스 감소(`extra * discards_left`)를 보수적으로 반영.
- **Green Joker (`j_green_joker`)**: discard 후 `ability.mult`의 `discard_sub`(보통 1) 영구 감소를 보수적으로 반영. snapshot-only에서 `extra`/`discard_sub`를 읽을 수 없으면 과대평가하지 않는 하향 보정 또는 카탈로그 상수 사용. Mystic Summit 등 discard 후 조건이 바뀌는 joker bonus는 제거하는 보수적 처리.
- **The Eye**: `round_played_hands`(또는 `eye_hands`)에 이미 플레이된 족보는 debuff로 `S(T) = 0` 처리, upgrade 대상 제외. 모든 족보가 금지되면 `upgrade_prob = 0.0`, EV 최소화.
- **The Mouth**: `Game`에서는 `blind.mouth_hand`를 직접 사용. snapshot-only에서는 lock 이후 `round_played_hands`의 true 항목이 lock 족보와 동일하므로 그 족보만 유효 처리. Turn 1 lock 전에는 기존 `mouth_repeatability_weight`로 반복 가능성이 낮은 족보 EV를 할인(또는 반복 가능 족보만 반영).
- **disabled blind**: `blind.disabled`이면 Eye/Mouth 제약 무시.
- **기타 보스**: The Flint는 현재 `expected_score` ratio에 흡수. The Arm(플레이 족보 레벨 −1)은 proxy에서 보수적으로 무시하거나 해당 족보 레벨 −1로 보정하고 문서화.

---

## 4. 스키마 배치 (`deck_summary` 64→66)

- **64→80 금지**: 사용하지 않는 dead zero 컬럼을 미리 만들지 않는다. 실제 사용하는 **2칸만** 연다.
- **변경 상수**:
  - `DECK_SUMMARY_FEAT_DIM: 64 -> 66`
  - `GROUP_DIMS["deck_summary"]: 64 -> 66`, 새 컬럼 `feats[64] = best_discard_ev` normalized, `feats[65] = discard_upgrade_prob`.
  - `GROUP_FLAT_DIM: 600 -> 602`
  - `GROUP_FLAT_OFFSETS: [0,128,228,232,296,331,395,455,519,552,600] -> [0,128,228,232,296,331,395,455,521,554,602]` (`deck_summary` 455:521, `vouchers` 521:554, `tags` 554:602).
  - Token slot layout/offsets(49 tokens)와 attention/readout 구조는 **불변**.
  - `OBS_VERSION: "entity_token_v4" -> "entity_token_v5"` (구현 시).
- **Function-preserving expansion**: `scripts/expand_token_context_tokens.py`의 기존 group widening(구 64컬럼 1:1 복사, 신규 2컬럼 zero-init)으로 체크포인트 확장. `forward max_abs_diff=0.0` 검증.
- **Legacy 호환**: `slice_token_inputs_for_model`이 넓어진 `deck_summary` 66차원을 legacy 64차원으로 자동 slice하므로 구 체크포인트 평가/anchor/진단은 그대로 동작.

---

## 5. Parity·구현 비용 (구현 시)

- **Rust**:
  - `balatro-solver`: 추정기 + 단위 테스트(소형 덱 brute-force 대조, `discards_left=0`, Banner/Green Joker, Mouth/Eye, forced_selection).
  - `balatro-infer`: `CombatSolution`/`CombatHint` 필드 전달 및 `hybrid_env.rs`/`eval_arena.rs`/`main.rs` 호출부.
  - `balatro-core`: `token_encoder.rs` 상수/새 컬럼 2개.
  - `balatro-py`: `RawCombatHint`/`parse_combat_hint`에 `#[serde(default)]` 필드 2개 추가.
- **Python**:
  - `token_encoder.py`: `DECK_SUMMARY_FEAT_DIM=66`, `_encode_deck_summary_context`에 2개 값 전달(현재 `encode_entity_tokens(snapshot, *, solver_feats=...)` 경로를 4→6 또는 별도 인자로 확장).
  - 기존 fixtures는 `combat` 부재 시 신규 컬럼 0으로 호환. nonzero 값 parity 테스트 fixture 1개 추가(Rust `encode_entity_tokens_json` vs Python `encode_entity_tokens` f32 bit-exact).
- **검증 순서**: `cargo fmt --check` → `clippy -D warnings` → `cargo test --workspace` → Python parity/unit tests → **학습/평가 프로세스가 없을 때만** `_native.abi3.so`/`balatro-infer` release 재빌드.
- **예상 비용**: Rust 추정기+테스트 0.5~1일, Python/parity/expansion 0.5일, 153-cycle PPO 약 30분 + 평가 500+500/1000+1000.

---

## 6. 실행 트리거 (보류 조건)

현재 순서를 유지하고 **지금은 구현하지 않는다**:

1. 진행 중인 **v4 (`deck64`) 153-cycle PPO 완료 → 500+500 평가**로 fresh0 post-solver(1728/2000) / v4 init(851/1000) 대비 추세 확인.
2. **스테이징된 솔버 2차 패치**(클리어 후보 Gold/Blue/Steel 보존 tie-break + 비클리어 정크 끼워 내기, `crates/balatro-infer/src/lib.rs` 작업 트리 변경분) **1000+1000 무재학습 A/B**로 순수 솔버 점수 확인.
3. 그 합산 결과로 분기:
   - **88–90% 근접**: v5(64→66) 없이 **SEALED_HOLDOUT2** 검증 → 상위 스테이크/덱 커리큘럼으로 이동.
   - **87–88% + Discard/PlayHand 판단 오차 잔존**(phase-action discard 비중, `missed_oneshot_clear_rate_pct`, `zero_score_discard_waste_rate_pct`, 실패 replay 진단): 이 설계를 **v5 단일 변수**로 투입(최강 체크포인트에서 function-preserving expansion → PPO → 500+500 → 1000+1000 paired McNemar).

**Non-goals**: 64→80 dead 컬럼, 새 토큰(49→50), `obs_v4`/`GLOBAL_TOKEN_DIM` 변경, `global_proj` widening.

---

## 7. PlayHand tie-break 방향 (Gold Seal 구분)

- **Discard 보호(현행 2차 솔버 패치)**: `is_discard_value_card` = `m_steel`, `m_gold`, Blue Seal, Gold Seal 모두 보호한다. Gold Seal을 discard하면 플레이 시 받을 $3을 잃으므로 보호가 맞다. Purple Seal만 의도적으로 제외(discard 시 Tarot 획득).
- **추후 PlayHand 1-hand 클리어 tie-break 추가 시 방향 구분**:
  - **플레이에서 제외(held-in-hand 가치)**: `m_gold`(라운드 종료 시 held-in-hand $3), `m_steel`(held-in-hand ×1.5 Mult), Blue Seal(held-in-hand로 라운드 종료 시 Planet 생성).
  - **플레이에 포함(played 가치)**: **Gold Seal**은 played cards with Gold Seal earn $3 when scored이므로, 1-hand 클리어 tie-break에서 클리어에 필수가 아닌 다른 카드보다 우선해 플레이 hand에 포함한다.
- 현재 스테이징된 2차 솔버 패치는 Discard 경로만 수정하며 PlayHand tie-break는 미구현. 추후 도입 시 이 구분을 별도 패치·단위 테스트로 고정한다.

---

## 8. 평가/재빌드 순서 (단일 변수 분리, 엄수)

deck64 c153 완료 직후 **반드시** 아래 순서를 지킨다:

1. **재빌드 금지**: 현재 `_native.abi3.so`(entity_token_v4 encoder + 솔버 1차 패치까지만 반영)로 먼저 **deck64 c153 500+500 평가** → 추세 통과 시 **1000+1000 paired 평가**(vs fresh0 post-solver 1728/2000 = 86.4%, v4 init 851/1000). 이 값이 **deck64 순수 효과**다.
2. 위 평가 완료 후에만 스테이징된 **2차 솔버 패치**(`crates/balatro-infer/src/lib.rs`: 클리어 후보 Gold/Blue/Steel+Gold Seal 보존 tie-break, 비클리어 정크 끼워 내기)를 `cargo fmt --check` / `clippy -D warnings` / `cargo test --workspace`로 검증하고 release 재빌드 + `_native.abi3.so` 복사.
3. 동일 체크포인트(deck64 c153, fresh0 등)와 동일 시드(0..999)로 **1000+1000 무재학습 A/B** 재평가(pre = 1단계 결과, post = 재빌드 후). 이 차이가 **2차 솔버 패치 순수 효과**다.
4. 두 효과를 섞지 않고 결과 표를 공유한 뒤, 87–88%+ 여부에 따라 `SEALED_HOLDOUT2` 검증 타이밍과 v5 투입 여부를 결정한다.
