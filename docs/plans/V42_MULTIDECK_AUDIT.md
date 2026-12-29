# V42 Multi-Deck × 8-Stake Readiness Read-Only Audit

> Source: `V42-MULTIDECK-READINESS-AUDIT` (100% Read-Only)
> `_native.abi3.so` / `crates/` / `vendor/` / `artifacts/` 및 V41 `task-489` 무접촉. 파일 수정·빌드·평가 실행 없음.
>
> 확인된 v11 레이아웃: `GLOBAL_TOKEN_DIM_V11=252`, `GROUP_FLAT_DIM_V11=1497` (`crates/balatro-core/src/token_encoder.rs:185-189`, 오프셋 `[0,128,558,562,914,1154,1232,1316,1416,1449,1497]` `:137`; `docs/ZERO_DROP_CONTRACT_NOTES.md:99-100,163-168`). Python/Rust 1:1 parity 동일 차원 (`src/balatro_fsd/training/obs_versions.py:150-290`).

---

## ① Tier 1/2/3 즉시 학습 가능 여부 표

### 15 Decks (v11 유지 상태)

| Tier | Deck | 상태 | 근거 | 리스크/비고 |
|---|---|---|---|---|
| T1 | Red (`b_red`) | 즉시 가능 | `vendor/.../generated.rs:9171-9201` (discards+1), `run.rs:391-469`; `token_encoder.rs:1226-1234` | 유일하게 V40/V41 학습 도메인(나머지 덱 컬럼 Red-locked) |
| T1 | Blue (`b_blue`) | 즉시 가능 | `generated.rs:9202-9232` (hands+1); `token_encoder.rs:98-114` | base hands/discards 명시 컬럼 없음(현재 `hands_left`만) |
| T1 | Yellow (`b_yellow`) | 즉시 가능 | `generated.rs:9233-9263` (dollars+10) | 규칙 자체는 스칼라 없이 `dollars`/one-hot으로 반영 |
| T1 | Magic (`b_magic`) | 즉시 가능(주의) | `generated.rs:9330-9366` (c_fool×2 + v_crystal_ball); consumables/vouchers 토큰/전역 인코딩 | Perkeo/추가 슬롯으로 consumables>4 시 F5 truncation (`token_encoder.rs:50`) |
| T1 | Nebula (`b_nebula`) | 즉시 가능 | `generated.rs:9367-9400` (consumable_slot-1, v_telescope); `GLOBAL[120]` consumable_limit | `headroom` 정상, 큰 리스크 없음 |
| T1 | Ghost (`b_ghost`) | 즉시 가능 | `generated.rs:9401-9434` (c_hex, spectral_rate=2); `GLOBAL[209]` spectral_rate/2 | live spectral_rate 파생 `balatrobot_adapter.py:3763-4028`와 일치 |
| T1 | Zodiac (`b_zodiac`) | 즉시 가능 | `generated.rs:9497-9534` (3 starting vouchers); vouchers token + `used_vouchers` 전역 multi-hot | 시작 voucher 3종은 사용완료 상태라 토큰에 반영됨 |
| T2 | Black (`b_black`) | 즉시 가능(주의) | `generated.rs:9299-9329` (hands-1, joker_slot+1); `hybrid_env/tests.rs:2020` joker_limit=6 | Negative joker 다수 시 jokers>10 → F5 cap/pointer slot 소실 (`BACKLOG.md:104`); `joker_limit` 절대값 컬럼 없음([14]/[186] ratio만) |
| T2 | Checkered (`b_checkered`) | 즉시 가능 | `run.rs:440,944-957` (Clubs→Spades/Diamonds→Hearts); deck_summary suit counts로 표현 | 전용 suit-count 단위테스트 부재(간접 rollout/oracle만) |
| T2 | Abandoned (`b_abandoned`) | 즉시 가능 | `run.rs:421` remove_faces; `generated.rs:9435-9465`; `hybrid_env/tests.rs:2022` deck_total=40; `eval_arena/tests.rs:842` | `deck_total=40` 절대값 컬럼은 없고 비율/one-hot/face_cards=0으로만 표현 |
| T2 | Painted (`b_painted`) | 즉시 가능(주의) | `generated.rs:9535-9568` (hand_size+2→10, joker_slot-1); `hybrid_env/tests.rs:2021` hand_size=10 | Troubadour 등으로 hand>16 시 u16 subset bitmask(`balatro-solver/src/types.rs:24-27`, `combat.rs:721`) 및 F5 hand cap 이슈 (`BACKLOG.md:104`) |
| T2 | Anaglyph (`b_anaglyph`) | 즉시 가능(주의) | `tags.rs:332-338` Boss 후 Double Tag; tags token/`GLOBAL[171]` | Double Tag 슬롯/중복 semantics는 F16으로 손실 (`test_zero_drop_sensitivity.py:1933`); 전용 unit test 부재 |
| T2 | Erratic (`b_erratic`) | 즉시 가능(주의) | `run.rs:443`; `generated.rs:9631-9660` randomize_rank_suit; solver >4-rank discard 테스트 `all_deck_solver_regressions.rs:368-408` | deck_summary는 집계만(F7 per-card/discard 소실); live fallback이 standard 52 가정 (`balatrobot_adapter.py:3078-3100`, `BACKLOG.md:105`) |
| T3 | Green (`b_green`) | 즉시 가능 | `generated.rs:9264-9298` (no_interest, money_per_hand=2, money_per_discard=1); `GLOBAL[205,207,208]`; `rules.rs:71-89` no_interest=0 interest | 스칼라 인코딩은 완비; `no_interest`은 physics_summary[56]에도 존재 |
| T3 | Plasma (`b_plasma`) | 즉시 가능(주의) | `generated.rs:9600-9630` (ante_scaling=2); `GLOBAL[206]=1.0`, `[210]` flag; scoring balance `balatro-solver/src/boss.rs:136-137,198-221`; vendor `tags.rs:342-343` | live `combat_physics.py:494,968`는 `"b_plasma"`만 비교 vs Rust `is_plasma_deck`는 `"Plasma Deck"` 허용 (`BACKLOG.md:102`, P1) |

> 모든 15덱은 시뮬레이터 생성·rollout·oracle 범위에 포함: `single.rs:250-258` (15덱만 허용, `b_challenge` 거부), `hybrid_env/tests.rs:1977-2045`, `eval_arena/tests.rs:785-880`, `tests/unit/test_r2_shop_lookahead_and_decks.py:48-94`, `crates/balatro-solver/tests/oracle_signoff.rs:224-279`(15×8 combat), `:501-561`(15×8×8×4 boss), `:564-663`(15×3×10×4 economy), `:665-...`(15덱 cache).

### 8 Stakes (전부 구현·테스트 존재)

| Stake | 상태 | 근거 |
|---|---|---|
| White(1) | 즉시 가능 | `run.rs:355-389` `apply_stake`; `extract.rs:893-908`; `oracle_signoff.rs:501-663` |
| Red(2) | 즉시 가능 | `no_blind_reward_small` (`GLOBAL[181]`); `run.rs:359-364` |
| Green(3) | 즉시 가능 | `scaling=2` (`GLOBAL[182]`), `rules.rs:10-17` |
| Black(4) | 즉시 가능 | `enable_eternals_in_shop` (`GLOBAL[183]`), `run.rs:366-368` |
| Blue(5) | 즉시 가능 | `starting_params.discards-=1` (`run.rs:369-371`); `GLOBAL[11]` 현재 discards에만 간접 반영(별도 flag 없음) |
| Purple(6) | 즉시 가능 | `scaling=3` (`run.rs:372-376`), `GLOBAL[182]=1.0` |
| Orange(7) | 즉시 가능 | `enable_perishables_in_shop` (`GLOBAL[184]`) + shop/pack perishable/perish_tally 토큰 |
| Gold(8) | 즉시 가능 | `enable_rentals_in_shop` (`GLOBAL[185]`) + shop/joker rental 토큰; `test_boss_impact_stake_parity.py:130-185` |

---

## ② v11 유지로 바로 가능한 범위 vs v12 Rust 재빌드 필수 범위

### A. v11 유지 + Python/설정만으로 즉시 가능 (Rust 재빌드 불필요)
1. **단일 덱 × 스테이크 학습/평가**: `--deck`/`--back`/`--stake`/`--stake-mix` 이미 end-to-end 배선 (`scripts/train_token_ppo.py:81-88,169-179`; `native_collector.py:121-158,340-462`; `shared_ring.py:655-727`; `ppo_trainer.py:4359,4478-4482,6530-6535`; `eval_token_transformer.py:1928-1948,354-362`).
2. **15덱 순차/세그먼트 로테이션 커리큘럼**: `segment_runner.SegmentSpec` (`segment_runner.py:479-497`), `run_v32a_converge.py:2790-2793`의 단일 `--deck`/`--stake-mix`를 세그먼트별로 갈아끼우는 래퍼/스케줄러 추가 (단일 체크포인트 유지, 한 rollout 안의 덱 혼합은 불가).
3. **Tiered sealed multi-deck 평가 래퍼**: `eval_token_transformer`에 deck/stake가 이미 있으므로 `(deck,stake)` 셀 루프 + 결과 집계 스크립트 추가. 단 `compare_checkpoints.py`는 `--deck` 부재 + `checkpoint_compare.py:155` `deck="b_red"` 하드코딩 → 수정 필요. `run_v41.py:447-455` (`DEFAULT_DECK`, `--stake 8`) 및 `run_v38_pipeline.py:766` (`"b_red"`)도 Python-only 수정 대상.
4. **Red-locked 대응 학습 신호/평가**: v11에 15덱 one-hot 및 6 rule scalars가 이미 있으므로 덱별 단일 실행 평가·세그먼트 로테이션으로 Red-locked 컬럼에 학습 신호를 공급 가능.
5. **Plasticity/진단 (Python-only)**: `--weight-decay` 옵션 추가(`ppo_trainer.py:231` `base_weight_decay` 인자 존재, 호출부 `:5680-5688`는 `0.0` 하드코딩), critic 옵티마이저 `:4375`도 노출; `repr_health.py`에 weight stable-rank/실행 중 주기 모니터 추가; `SteeringMetrics` 대신 obs `GLOBAL[190:205]`에서 deck one-hot을 디코드한 per-deck×stake 집계; `ppo_update` backward(`:2978`)–step(`:3135`) 구간 밖/내 삽입으로 per-deck gradient cosine 산출. 기존 `apply_warmstart_shrink_perturb`(`:308,5457-5472`)는 기본 no-op로 이미 존재.
6. **Live P1 Python-only 수정**: `combat_physics.py:494,968` Plasma 판별을 `b_plasma`/`Plasma Deck` 대소문자 무관으로; `balatrobot_adapter.py:3078-3100` Erratic fallback 정정; `checkpoint_compare.py:155` deck 파라미터화; seed registry에 multi-deck 예약창 추가.

### B. v12 Rust 재빌드 + bit-exact/패리티 검증이 반드시 필요한 범위
1. **단일 체크포인트 multi-deck 혼합 샘플링**: `deck_mixture: Vec<(CenterId,f64)>`가 `HybridEnvCore`/`HybridVecEnvCore`에 없음. 현재 `back: CenterId` 고정 (`single.rs:261-265`), `sample_stake`만 존재(`:599-623`), `Game::new_run`은 `self.back` 사용(`:749-753`), PyO3/collector/config 전면 덱 단일 (`crates/balatro-py/src/vec_env.rs:24-56`, `shared_ring.py:655`, `ppo_trainer.py:6531`).
2. **PLR/ADR/DORAEMON 핵심**: `FdrConfig`/`FdrSnapshot`/`FdrRestoreMeta`는 uniform sampling·ante/seed/replay만 보유 (`fdr.rs:29-50,102-116,178-204,348-365,414-445`); learning potential/staleness/deck 메타데이터 없음. `reset_queue`는 `(String, u8)`로 deck 슬롯 없음 (`single.rs:280`, `vec_pool.rs:539-561`), `StepOutcome`/`SteeringEpisode`에 deck 없음 (`single.rs:224-230`, `steering.rs:8-30,140-151,301-304`). per-(deck,stake) success-rate 기반 동적 가중치 및 PyO3 setter/steering bucket은 Rust 변경 필요.
3. **Overflow / F5 / shop ordering / v12 spec**:
   - `GROUP_MAX_SLOTS` hand16/jokers10/consumables4/shop8/pack5 (`token_encoder.rs:50`; F5 `test_zero_drop_sensitivity.py:1433`).
   - shop 토큰 순서 `shop_items → shop_vouchers → shop_boosters` (`token_encoder.rs:1440-1448`; Python `token_encoder.py:1503-1507`)로 8슬롯 초과 시 voucher/booster가 우선 소실; pointer는 대응 슬롯 없는 action type을 mask에서 탈락 (`pointer.rs:95-96,555-572`; F24 parity test `test_zero_drop_sensitivity.py:2100,2275-2287`; `docs/ZERO_DROP_CONTRACT_NOTES.md:115-119,223-226`).
   - Painted hand>16 u16 subset bitmask(`types.rs:24-27`, `combat.rs:721`), Black+Negative jokers>10, Magic/Perkeo consumables>4 (`BACKLOG.md:104`).
   - 선택적 v12 GLOBAL 후보(현재 누락/암묵): explicit `joker_limit`, base starting hands/discards(Blue/Red/Blue stake/Black modifier), absolute `deck_total`, `interest_amount`/`rental_rate`(actor GLOBAL에는 없고 `physics_summary[46,47]`에만 존재 `physics_summary.rs:62-63,312-315`), F7 deck[]/discard 조성, F16 tag 중복/슬롯, F12 clamp, F17 joker counter mixing, strategic_missing `blind.dollars`/`blinds.*.chips`. v12 추가 시 `obs_versions.py`, Rust/Python encoder, fixtures, `adapt_v11_state_dict_to_v12` warm-start, parity/signoff 동반 필요.
4. **Eval arena 자체의 mixed-deck slot 지원**을 원할 경우 Rust 변경(없으면 Python 셀 루프로 우회 가능).

---

## ③ V42 권장 실행 로드맵 요약 (minimal-risk)

1. **Phase 0 (Python-only, V41 train 비간섭, 지금 가능)**
   - 덱/스테이크 하드코딩 제거: `checkpoint_compare.py:155`, `compare_checkpoints.py` `--deck`, `run_v38_pipeline.py:766`, `run_v41.py:447-455` 일반화.
   - Live P1: `combat_physics.py:494,968` Plasma 정합, Erratic fallback 정정.
   - 공정 평가 기반: canonical `UNSEEN_` 예약창(예: 24000+; 기존 22000-23999 v39d EXIT_TRAIN과 수치 충돌 회피) + multi-deck tier별 셀 평가 스크립트/레지스트리 메타데이터 스키마, `(deck,stake,seed)` 키로 페어링.
   - 모니터링/Plasticity: `--weight-decay` 노출(기본 0.0 bit-exact 유지), `repr_health` weight stable-rank/per-deck×stake dashboard/gradient cosine 훅, 세그먼트별 deck 로테이션 스케줄러.
2. **Phase 1 (단일 v12 Rust 빌드, V41 세그먼트 종료 후)**
   - `deck_mixture` + episode deck 샘플링(seed-hash), `reset_queue`에 deck 추가, `StepOutcome`/`SteeringEpisode`에 deck + `by_deck_stake` + death buckets.
   - FDR 확장: snapshot priority/staleness/last-generation/deck 메타, weighted selection, PyO3 priority setter + PLR 메타 노출.
   - F5/overflow 정리(또는 최소한 truncation 텔레메트리/assert + shop ordering spec), 필요 시 v12 토큰 append 및 v11→v12 warm-start.
   - 표준 게이트: `cargo fmt/clippy/test` (default + legacy-heuristic), `verify_solver_signoff.py`, `verify_bit_exact_256x128.py`, `otool -L` clean.
3. **Phase 2 (커리큘럼 학습)**
   - 기존 v41 champion에서 `deck_mixture` Tier1 우선 + stake mix(`8:0.75,7:0.15,6:0.05,1:0.05`) 시작; FDR 0.25 유지, PLR(learning potential = replay 개선/가치 오차, staleness bonus) opt-in A/B.
   - ADR/DORAEMON: per-(deck,stake) win-rate/생존 통계 기반 성공률 밴딧/자동 분포 확장(성공률 낮은 도메인 우선? 또는 frontier 확장 규칙 사전등록). 도메인 확장 경계에서 `warmstart_shrink_perturb` opt-in + plasticity 지표(`dormant_pct`, `e90`, stable rank, per-deck grad cosine) 감시.
4. **Phase 3 (공정 sealed multi-deck 평가)**
   - 기존 Red 지표(`DIAG_PROBE_W_0..99` stake1, `GOLD_BENCH_0..499` stake8, `UNSEEN_20000..20499`, V41 `UNSEEN_V41_21500..22999`)는 **동결 유지**.
   - 신규 Tier 1 sealed gate → PASS 시 Tier 2, 이후 Tier 3 순차 확장; 각 덱×stake 셀 동일 seed-window 페어링, Tier별 최소 표본/게이트 사전등록; safety gate(nan/inf/refused/softlocks/SLA) 셀 전체 0 요구. `SEALED_HOLDOUT*`/`GOLD_HOLDOUT*`는 계속 금지.

---

## 5개 감사 항목 핵심 Findings

1. **Observation/Zero-Drop**: v11 레이아웃은 15덱 one-hot `GLOBAL[190..204]`, 규칙 스칼라 `[205..210]` (`token_encoder.rs:1226-1242`), stake `GLOBAL[8]` + stake flags `[181..185]` (`encoder.rs:250`; `token_encoder.rs:1341-1354`)로 Green/Plasma/Ghost/Checkered/Abandoned/Erratic 등의 상태 규칙을 커버하나, **V40/V41 Red-only 학습으로 `[190..210]` 전 구간이 Red-locked(상수)** 상태. `GLOBAL[210]`은 b_plasma one-hot `[203]`과 중복, `GLOBAL[213]`은 structural dead slot(`public_field_allowlist.json:455,4711`), legacy dead slots jokers[14]/pack[14]/boss[63]/deck_summary[44..47] (`ZERO_DROP_CONTRACT_NOTES.md:102-103`; `test_zero_drop_sensitivity.py:109-150`). 암묵/누락: base hands/discards, 절대 joker_limit, deck_total, `interest_amount`/`rental_rate`(GLOBAL 외 physics_summary만), F7/F12/F16/F17/F5.
2. **Simulator completeness**: 15덱 × 8스테이크 모두 vendor `jackdaw` config + `apply_stake`/`back_apply_to_run` 구현(`run.rs:355-469`) 및 native rollout/oracle 테스트 존재. 즉시 학습 불가 덱은 없음. 주의 리스크는 Painted/Black/Magic의 엔티티 cap 초과, Plasma/Erratic/Anaglyph의 live/test coverage 격차. **Baseball Card 3.375x 관련 문서/테스트는 저장소에 없음** (grep 0건); `j_baseball`은 vendor config `extra=1.5` (`generated.rs:3228-3257`), adapter xmult 1.5 (`balatrobot_adapter.py:472,563`), order-sensitive 목록(`combat.rs:93`)뿐 → Sim2Live 차분(`verify_sim2sim_diff.py`, `BACKLOG.md:67`)으로 별도 확인 필요.
3. **Curriculum/sampler**: `--stake-mix`는 Rust hash 기반 재현 가능 샘플링(`single.rs:599-623`)과 collector/config까지 완비. FDR은 public `PlayerView` snapshot ring + loss-only capture + uniform restore + max_replays로 견고하나(`fdr.rs`), PLR 학습진행/staleness/priority, deck 혼합, per-deck 성공률 기반 ADR/DORAEMON은 미구현. `reset_queue`가 이미 `(seed,stake)` FIFO + panic-safe commit 구조(`single.rs:690-710`, `vec_pool.rs:539-561`)여서 PLR 확장 기반은 좋음.
4. **Plasticity/diagnostics**: base `weight_decay=0.0` 하드코딩(`ppo_trainer.py:4375,5687`), `repr_health`는 eval-time 전용(`eval_token_transformer.py:1103-1121,1593-1625`)이며 SVD eff-rank/e90/dormant만 제공, stable-rank·per-deck gradient cosine·per-deck×stake steering 없음. 삽입점은 `ppo_update` backward(`:2978`)–step(`:3135`) 및 `SteeringMetrics`(`steering.rs:140-151,301-304`), `MODULE_DIAG_GROUPS`/`module_grad_norms`(`:213-220,3345-3360`).
5. **Fair multi-deck eval**: `eval_token_transformer`는 deck/stake 단일 실행은 지원(`:1928-1948`)하지만 `run_v41`/`checkpoint_compare`/`run_v38_pipeline`이 b_red·stake8 하드코딩. `seed_registry.validate_eval_seed_window`는 정확히 `UNSEEN_` prefix만 검증(`seed_registry.py:966-980`)하므로 V41 `UNSEEN_V41_`은 registry bypass 상태(run_v41 자체 guard만 존재). Promotion gate는 단일 도메인 seed-key 전제(`promotion_stats.py`, `seed_registry.py:983-1040`)이므로 multi-deck은 `(deck,stake,seed)` 키와 셀별 집계/게이트 확장이 필요. 기존 Red White/Gold/V41 창은 그대로 보존 가능.

---

## Blockers

**P0**
- `deck_mixture`/per-episode deck 샘플링 부재 + `reset_queue` deck 차원 부재 (`single.rs:261-265,280,599-623`; `vec_pool.rs:539-561`) → 단일 체크포인트 15덱×8스테이크 혼합 학습·PLR 불가 (Rust rebuild).
- `checkpoint_compare.py:155`/`compare_checkpoints.py`/`run_v38_pipeline.py:766`/`run_v41.py:447-455` 하드코딩으로 공정 multi-deck 평가게이트 부재 (Python-only).
- F5 slot cap/shop ordering(`token_encoder.rs:50,1440-1448`; `pointer.rs:95-96`) + Painted/Black+Neg/Magic+Perkeo overflow → 멀티덱 학습 시 침묵 truncation·pointer action 소실 (Rust rebuild/spec).
- V40/V41 체크포인트 Red-locked `GLOBAL[190..210]` → 멀티덱 zero-shot/전이는 사실상 학습 필요.
- PLR/ADR/DORAEMON 핵심(priority/staleness/동적 deck-stake 가중치/성공률 통계) 미구현 (Rust rebuild; Python 세그먼트 로테이션은 부분 대체).

**P1**
- Actor GLOBAL 관측 암묵/누락: explicit joker_limit, base hands/discards, deck_total, interest_amount/rental_rate(physics_summary만), Blue stake discard modifier flag.
- Live parity: `combat_physics.py:494,968` Plasma 판별 불일치, Erratic fallback `balatrobot_adapter.py:3078-3100`; live `back` 문자열 키 정규화 위험(`player_view_adapter.py:1455`).
- Multi-deck unseen registry/promotion schema 미확장(`seed_registry.py:966-1040`); `UNSEEN_V41_` registry bypass.
- Per-deck×stake steering/D1–3 dashboard·gradient cosine·stable-rank 부재; `repr_health` eval-only; base weight_decay 0.0.
- Anaglyph(F16)/Checkered/Erratic 전용 단위테스트 및 full Sim2Live 차분(`verify_sim2sim_diff.py`) 부재.

**P2**
- F7 deck[]/discard 조성, F12 clamp, F16 tag 슬롯/중복, F17 scaling counter, F4 consumable edition, `blind.dollars`/`blinds.*.chips` strategic_missing.
- `GLOBAL[210]` one-hot 중복/비정규 기준값(0.5), `GLOBAL[213]` dead slot, legacy dead slots.
- `player_view_adapter`/`balatrobot_adapter` 덱·스테이크 파생 규칙 중복 구현(드리프트 위험).
