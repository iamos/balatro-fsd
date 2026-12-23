# Hold Card — v6 `upcoming_boss_impact` Scalars (`entity_token_v6`, `deck_summary` 66→68)

**Status**: DESIGN LOCKED / IMPLEMENTING (2026-12-18).

**Related**: `entity_token_v5` (`deck_summary` 64→66, `a1bddea`), `docs/HOLDCARD_V5_DISCARD_FEATURES.md`, `docs/EXPERIMENT_LOG.md`, `MASTER_PLAN.md`.

---

## 1. 목적과 피처 정의

Shop + BlindSelect + Combat **공통**으로, 현재 덱·조커·핸드 레벨 기준으로 다음(또는 현재) 보스 규칙을 적용했을 때의 압박을 2개 스칼라로 노출한다.

1. **`boss_score_ratio`** (`deck_summary[66]`, clamp `[0.0, 2.0]`)
   - 정의: 대표 최고 핸드의 **보스 규칙 적용 후 점수 ÷ 평소 점수**.
   - `The Flint`(chips/mult 각각 절반 후 floor), `The Arm`(족보 레벨 −1), `The Eye`/`The Mouth`(사용 가능 족보 제한), 슈트/페이스 디버프(`The Club/Goad/Window/Head/Plant`), `Verdant Leaf`(전체 플레잉 카드 디버프), `Crimson Heart`(조커 1개 평균 비활성)의 직접 점수 충격을 반영한다.
   - `The Wall/Vessel`(칩 배수만 변경), `The Needle`(핸드 수만 제한), `The Water`(디스카드 0), 경제/간접 보스는 직접 핸드 점수를 바꾸지 않으므로 `1.0`.
   - 보스 규칙이 없거나 `blind.disabled == true`이면 `1.0` (중립).
2. **`boss_expected_hands_ratio`** (`deck_summary[67]`, clamp `[0.0, 4.0]`)
   - 정의: `(보스 목표 칩 / 보스 적용 기대 1핸드 점수) / 가용 핸드 수`.
   - 보스 목표 칩은 active boss면 공개 `blind.chips_required`(없으면 `blind_chips`)를 사용하고, 아니면 `ante`·`stake` 기반 추정값을 쓴다.
   - 기대 1핸드 점수는 `boss_score_ratio` 계산에 쓴 **보스 적용 후 최고 핸드 점수**다.
   - 가용 핸드 수는 active boss면 남은 `hands_left`(최소 1), 아니면 `max(4, hands_left)`(상점/블라인드 선택의 공개 값). `The Needle`이면 active/예정 모두 `1`.
   - `> 1.0`이면 현재 스펙(기대 1핸드 점수 × 가용 핸드)으로 보스 칩을 못 넘는다는 경고 신호.
   - 보스 키가 전혀 없으면 `0.0` sentinel(계산 불가). `disabled` 보스는 칩 목표만 실제 감소된 공개 값(`Wall ÷2`, `Vessel ÷3`)을 쓰고 규칙 점수 충격은 `1.0`으로 중립화한다.

두 값 모두 **Public-State-Only**다: `StateSnapshot`의 공개 필드(`blind`, `upcoming_boss_key`, `ante`, `stake`, `hands_left`, `poker_hands`, `jokers`, `deck_summary`, `deck_total`, `hand_size`, `round_played_hands`, `most_played_hand`)만 사용한다. RNG, draw pile 순서, 미공개 카드는 읽지 않는다.

---

## 2. 계산 위치와 구조

- **순수 함수는 `balatro-solver`**: `estimate_boss_impact(snapshot: &StateSnapshot) -> BossImpactHint`.
  - `BossImpactHint { boss_score_ratio: f64, boss_expected_hands_ratio: f64 }`는 `balatro-core::encoder`에 정의해 encoder/solver/infer/py가 공유한다.
  - `Default`: `{ boss_score_ratio: 1.0, boss_expected_hands_ratio: 0.0 }`.
- **호출 지점은 `balatro-infer`**: `hybrid_env.rs`의 `reset`/`step`, `eval_arena.rs`의 `prepare_decision`이 snapshot 추출 직후 `estimate_boss_impact(&snap)`를 계산해 `encode_entity_tokens(&snap, hint.as_ref(), Some(&boss_impact))`로 전달한다.
- **encoder는 전달받은 값만 기록**: `balatro-core`는 재계산하지 않고 `deck_summary[66..68]`에 clamp 저장한다. 인자 미전달(`None`) 시 `0.0` sentinel.
- **속도 목표**: 호출당 Rust worker 내부 `~50–150µs` 이하, 1사이클 오버헤드 `< 3%`. 전수 게임 clone/step 없이 공개 테이블 순회만 수행한다.

### 2.1 대표 핸드 점수 proxy

- `poker_hands[0..12]`에서 족보별 `chips`/`mult`를 읽고 비면 `FALLBACK_CHIPS/MULT`(v5와 동일)를 쓴다.
- 조커 집계: 비-debuffed 조커의 `chips_val`, `mult_val` 합과 `x_mult_val`(>0, 곱)을 사용.
- 플레이 카드 기여: `deck_summary.full_deck_rank_counts`로 덱 평균 카드 칩(2..10=rank, J/Q/K=10, A=11)을 구해 5장 기준 `5 × avg_card_chips`를 chips에 더한다.
- 조커/보스 스코어: `score(h, card_chip_loss) = (hand_chips(h) + 5·avg·(1-loss) + joker_chips) × (hand_mult(h) + joker_mult) × joker_x`.
- 대표 점수는 12개 족보 중 최댓값. 보스 규칙별 `under_boss_best`와 `unrestricted_best`의 비(比)가 `boss_score_ratio`다.

### 2.2 보스별 점수 규칙 매핑

| 보스 키 | 점수 충격 |
| --- | --- |
| `bl_flint` | 최종 chips/mult 각각 `floor(v*0.5+0.5).max(0/1)` → 약 `0.25×` |
| `bl_arm` | `level > 1` 족보는 `jackdaw_data::HANDS`의 `s_chips/s_mult/l_chips/l_mult`로 레벨−1 재계산 |
| `bl_eye` | `round_played_hands[h]`인 족보 제외, 남은 최고 점수 |
| `bl_mouth` | 이미 플레이한 족보가 있으면 그 족보만 유효(반복 강제), 없으면 무제한 |
| `bl_club`/`bl_goad`/`bl_window`/`bl_head` | Clubs/Spades/Diamonds/Hearts 디버프. 비-flush 계열은 `suit_count/deck_total`, flush 계열(`Flush Five/Flush House/Straight Flush/Flush`)은 `C(suit_count,5)/ΣC(·,5)` 만큼 플레이 카드 기여 손실 |
| `bl_plant` | `face_cards/deck_total` 만큼 플레이 카드 기여 손실 |
| `bl_final_leaf` | Verdant Leaf: 모든 플레잉 카드 디버프 → 카드 기여 전부 손실 |
| `bl_final_heart` | Crimson Heart: 조커 평균 1개 비활성 → 조커 보너스 `(n-1)/n` 비례 축소 |
| `bl_final_acorn`/`bl_final_bell` | Joker 회전/강제 선택은 직접 점수 배율 없음 → `1.0` |
| `bl_pillar`/`bl_mark` | ante 내 플레이 카드/뒤집힌 카드의 카드별 공개 플래그가 snapshot에 없음 → 보수적 `1.0` (한계 문서화) |
| `bl_psychic`/`bl_manacle`/`bl_hook`/`bl_water`/`bl_needle`/`bl_wall`/`bl_final_vessel`/`bl_ox`/`bl_tooth`/`bl_fish`/`bl_serpent`/`bl_house`/`bl_wheel` | 직접 핸드 점수 변화 없음 → `1.0` |

`blind.disabled`이면 규칙 점수 충격은 중립(`1.0`)이며, `under_boss_best = unrestricted_best`로 둔다.

### 2.3 보스 선택과 목표 칩 추정

- **보스 선택 우선순위**:
  1. active boss: `snapshot.blind`가 존재하고 `is_boss == true`이며 key가 non-empty → 그 key (disabled여도 active로 취급).
  2. 없으면 `snapshot.upcoming_boss_key`(non-empty).
  3. 둘 다 없으면 섹션 1의 sentinel.
- **목표 칩**:
  - active boss: `blind.chips_required > 0` → 그 값; 아니면 `snapshot.blind_chips > 0` → 그 값; 둘 다 0이면 아래 추정.
  - 추정: `jackdaw_data::blind_amount(scaling, ante.max(1)) × boss_mult(key)`.
    - `scaling`: `stake >= 6 → 3`, `stake >= 3 → 2`, 그 외 `1`.
    - `boss_mult`: `bl_wall → 4.0`, `bl_final_vessel → 6.0`, `bl_needle → 1.0`, 그 외 `2.0`.
- **가용 핸드 수**: `The Needle`이면 1; active boss면 `max(1, hands_left)`; 아니면 `max(4, hands_left)`.
- **ratio**: `expected_score <= 0`이면 `4.0`(불가 경고), 아니면 `(chips_target / expected_score / available_hands).clamp(0.0, 4.0)`.

---

## 3. 스키마 배치 (`deck_summary` 66→68)

- **66→72 등 dead 컬럼 확장 금지**: 실제 사용하는 2칸만 연다.
- **변경 상수**:
  - Rust `DECK_SUMMARY_FEAT_DIM = 68`, `GROUP_DIMS = [8,10,1,8,7,64,60,68,33,48]`.
  - Rust `GROUP_FLAT_OFFSETS = [0,128,228,232,296,331,395,455,523,556,604]`, `GROUP_FLAT_DIM = 604` (`deck_summary` 455:523, `vouchers` 523:556, `tags` 556:604).
  - Python `OBS_VERSION = "entity_token_v6"`, `DECK_SUMMARY_FEAT_DIM = 68`, `GROUP_DIMS`/offsets 자동 계산(604).
  - 신규 컬럼: `feats[66] = clamp(boss_score_ratio, 0, 2)`, `feats[67] = clamp(boss_expected_hands_ratio, 0, 4)`.
  - 49 token layout / slot offsets / attention / `GLOBAL_TOKEN_DIM` / `global_proj` 불변.
- **Function-preserving expansion**: `scripts/expand_token_context_tokens.py`로 v5_init(66) → v6_init(68) widening(기존 66컬럼 1:1 복사, 신규 2컬럼 zero-init). synthetic + fixtures `forward max_abs_diff == 0.0` 검증.
- **Legacy 호환**: `slice_token_inputs_for_model`이 68차원을 v4(64)/v5(66) 모델 입력으로 자동 slice.

---

## 4. Parity·API

- **Python encoder**: `encode_entity_tokens(snapshot, *, global_feats=None, solver_feats=None, combat=None, boss_impact=None)`, `_encode_deck_summary_context(snapshot, combat=None, boss_impact=None)`. `boss_impact` 미전달 시 신규 2컬럼 `0.0`.
- **Python online**: `encode_step(snap, obs_vec, amask, combat=None, boss_impact=None)`.
- **Rust PyO3 (`balatro_fsd._native`)**:
  - `encode_entity_tokens_json(snapshot_json, combat_json=None, boss_impact_json=None)`.
  - `estimate_boss_impact_json(snapshot_json) -> JSON {"boss_score_ratio": f64, "boss_expected_hands_ratio": f64}`.
- **Parity 경로**: native worker는 `estimate_boss_impact(&snap)`를 내부 호출; Python 테스트/평가 parity는 `estimate_boss_impact_json(snapshot_json)`로 같은 Rust 계산값을 받아 두 encoder에 동일 전달. `encode_entity_tokens_json`의 `boss_impact_json` 미전달 시 Rust도 `None` → `0.0` sentinel.
- **eval/teacher/distill/PPO Python 경로**: `estimate_boss_impact_json`으로 힌트를 만들어 `encode_step`/`encode_entity_tokens`에 전달(또는 native 경로는 zero-copy 버퍼 그대로).

---

## 5. 검증 순서

1. `balatro-solver` 단위 테스트: Wall(칩 4배 목표 반영), Needle(1핸드 고정), Flint(~0.25×), 무영향 보스(`1.0`), disabled, active/upcoming 칩 추정, Arm/Eye/Mouth/슈트/Plant/Crimson Heart.
2. Python/Rust bit-exact parity: fixtures + synthetic `boss_impact`(nonzero) + native vec-env/arena token buffers.
3. `cargo fmt --all -- --check` → `cargo clippy --workspace --all-targets -- -D warnings` → `cargo test --workspace` → Python unit tests.
4. 학습/평가 프로세스가 없을 때만 release 재빌드 + `_native.abi3.so` 복사.
5. v5_init → v6_init widening(`max_abs_diff == 0.0`) 및 sanity 평가.
6. 동일 조건 PPO(`512×32,768`, fresh-only, `lr=5e-5`, `beta0=0.03`, `--stop-on-win`, `--steering-log`, 153 cycles).
7. 500+500 추세 → 1000+1000 paired McNemar vs v4 챔피언/v5_init(1740/2000) + RerollBoss 가능·미사용률, near-loss, BuyAndUse 추이 확인. 개선 게이트 충족 시에만 승격/Moving KL Anchor 교체.

**Non-goals**: dead 컬럼 확장, 49→50 토큰, `obs_v4`/`GLOBAL_TOKEN_DIM`/`global_proj` 변경, v5 컬럼 제거, `SEALED_HOLDOUT2` 조기 개봉.
