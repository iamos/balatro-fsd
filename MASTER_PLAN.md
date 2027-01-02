# Balatro FSD AI — MASTER PLAN (v4.0, Single Source of Truth)

> **Single Source of Truth**: 본 문서는 Balatro 실시간 자율주행(FSD) AI 에이전트의 현행 아키텍처, 검증된 기준선과 인과 교훈, 과거 Stage A–D 아카이브, 그리고 **2027-01-02 (`origin/main @ d6fa829`) 기준 Section 9 차세대 70%+ 돌파 로드맵(Post-AlphaGo 3 Pillars & Phase A–D)** 및 표준 실험/운영 규격을 통합 정의한다.
> 도메인 전략, 보스 블라인드, 이자, 텔레메트리 기준은 [docs/BALATRO\_DOMAIN\_GUIDE.md](https://www.google.com/search?q=docs%2FBALATRO_DOMAIN_GUIDE.md)를 참조한다.

## 1. 최종 목표 및 핵심 원칙

### 북극성 (North Star)
- **White Stake (Phase 1 — CLOSED)**: `v4` 4L Entity Token Transformer로 **Sealed Holdout `87.0%` (`870/1000`, `SEALED_HOLDOUT2`)** 달성. 이후 `v31b Seg 9`에서 `92.0%` (`DIAG_PROBE_W_0..99`) 확인.
- **Gold Stake & All-Deck × All-Stake (활성 목표)**: **15개 표준 덱 × 8개 스테이크 단일 체크포인트**로 Gold Stake `50%+` → `70–80%+` → `90%+` (인간 최상위 프로 수준) 달성.
- **Windows 라이브 게임 연동 (실전 배포 완료 / 지속 고도화)**: Steam Balatro + Steamodded 얇은 Lua 브릿지 ↔ 로컬 실시간 추론 서버(기본 **탐색 0회, 휴리스틱 0%, `~25ms` 초저지연 순수 정책 추론**, 선택적 Tier 2/3 Lookahead 모드 지원: **3-Tier 추론 데드라인 Tier 1 `p95 <= 100ms` / Tier 2 `p95 <= 300~500ms` / Tier 3 `<= 1,000ms`**).
- **전략적 다양성의 즐거움 (Playstyle Diversity)**: 단일 안전 메타에 고착되지 않고, 시드와 상황에 맞춰 **모든 조커 시너지, 스펙트럴, 행성, 타로 카드**를 폭넓게 시도하고 구사하여 매 판 다른 빌드와 예상치 못한 콤보의 재미를 살린다 (탐험 엔트로피와 덱/보스/조커 표현력 건강성으로 뒷받침).
- **라이브 관전 및 영감 경험 (Live Spectator & Inspiration UX)**: 켜놓고 보기 좋고 재미있는 게임 내 AI 파트너를 지향한다. 조커와 소모품을 가리지 않는 **동적 3-Zone 상단 바**, 부드럽게 출렁이는 **실시간 승률 Eval Bar**(레드→골드→에메랄드 연속 색상, `±5%p` 급변 시 `Δ` 강조), `[F5]` **`FSD ↔ HINT ↔ AUTO-PILOT`** 전환, Balatro 고유 팔레트와 **Sticky Decision**(1, 2순위 추천 깜빡임 없음)으로 관전의 재미와 플레이 영감을 함께 제공한다.

### 실행 환경 및 디바이스 중립 원칙
- **디바이스 중립(Device-Neutral) 설계**: 특정 하드웨어 전용 하드코딩(예: 전체 롤아웃 버퍼 VRAM 상주)을 금지하고 CPU/MPS/CUDA 공용 최적화를 유지한다.
- **확장성**: 단일 머신 학습에서 멀티-GPU/클라우드 대규모 학습으로 확장 가능하도록 설계한다.

### 5대 엔지니어링 불변 원칙
1. **엄격한 역할 분담 (Pure Physics vs. Neural Strategy)**:
   - **`jackdaw-balatro`**: 순수 게임 엔진 & 스코어 계산기 (`vendor/jackdaw-balatro` 고정 커밋 `8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975` path snapshot) — **0줄 수정** (upstream 바이트 불변; 향후 변경이나 업그레이드는 별도 기능별 커밋 + 물리/bit-exact 검증 필수).
   - **Rust (`crates/`)**: **100% 순수 물리 계산 및 인프라 전용** — 218-subset 전수 점수 및 특수카드 카운트(`10-dim`), 조커/카드 순서 자동 최적화(`optimize_order`), 결정론적 `K=4` 덱 프로브, Combat Phase 0 및 1~2-ply Shop Lookahead, 리셋 시드 큐(PLR), read-only clone. **전략 휴리스틱 0줄** (`scripts/verify_solver_signoff.py` `STATIC_GATE=PASS` 필수).
   - **신경망 (`EntityTokenTransformer + pointer_v1 + SubsetScorerHead`)**: 상점, 경제, 덱빌딩, 타겟 선택(`pointer_v1`), 전투 전략 선택(`SubsetScorerHead`), 형세 판단(`Critic V(s)`).
2. **Public-State-Only Contract (영구 제약)**:
   - 학습, 평가, 탐색(Search) 전 구간에서 실게임 Lua 전역 상태(`G`)에서 정직하게 읽을 수 있는 **공개 정보**만 사용한다.
   - face-down 카드/조커(House, Amber Acorn 등)와 Stone Card의 숨겨진 속성은 스냅샷, 토큰, 솔버, 프로브 전 경로에서 마스킹하며, 셔플된 다음 드로우 순서, 내부 RNG 시드, 미공개 리롤/팩 결과를 엿보는 행위는 절대 금지한다(확률적 탐색은 독립 재시드 결정화만 허용).
3. **하위 호환성 & 실시간 SLA 게이트**:
   - `v7 (186/666)`, `v8_physics (190/825)`, `v9_all_deck (211/825)`, `v10_zero_drop (211/1497)`, `v11_zero_drop_p2 (252/1497)` 차원 및 인코더 호환성, 레거시 기본 경로(`max_logit_diff == 0.0`) 보존.
   - 체크포인트 `state_dict` 키 수 불변 계약: 레거시 4L `d=256` `v8_physics` (`play_score_prior_init=0.0`: **165**, `>0.0`: **166**), **현행 프로덕션 4L `d=256` `v11_zero_drop_p2` + V43: `285-key state_dict`** (상수 버퍼 `persistent=False`; 향후 `6L d=384~512` 스케일업 시에만 버전 관리된 v2 스키마로 명시적 전환).
   - **고속 학습 + 오프라인 탐색 교사 자가 증류 + 초저지연 라이브 추론 (Searchless-First, Optional Tier 2/3)**:
     - 기본 Windows 라이브 FSD는 **탐색 0회, 휴리스틱 0%, `~25ms` 초저지연 순수 정책 Transformer**로 동작한다.
     - 학습 파이프라인은 초고속 순수 RL 처리량을 유지하되, 오프라인/백그라운드 `0.39ms` Rust **Belief-Aware Macro Value Search**를 교사(Teacher)로 활용해 매크로 의사결정 능력을 순수 정책망으로 반복 **자가 증류(Self-Distillation)**한다.
     - 선택적 토너먼트/Think 모드에서만 학습된 Policy + 보정 `p_win` Critic 위에 Tier 2/3 탐색을 병행한다.
   - **3-Tier 추론 데드라인 정책**:
     - **Tier 1 (Fast — 기본 라이브 FSD 및 고빈도 루틴)**: 전투 핸드/디스카드, 블라인드 선택, 캐시아웃, 기본 Searchless 플레이 → **`p95 <= 100ms`** (실측 `~25ms`, 권장 `<= 80ms`).
     - **Tier 2 (Strategic — 선택적 핵심 경제/빌드 분기 탐색)**: 상점(구매/판매/리롤), 부스터 팩 선택, 타로/스펙트럴 사용 → **`p95 <= 300~500ms` (Hard Cap `1,000ms`)**.
     - **Tier 3 (Critical — 선택적 고위험 의사결정 / Think 모드)**: 보스 리롤 판단, Ante 4~8 핵심 피벗 → **`<= 1,000ms`** (옵션 Think 모드 최대 `2,000ms`).
   - 모든 평가 및 승격 게이트 공통 불변식: `nan_count == 0`, `inf_count == 0`, `refused_actions == 0`, `softlocks == 0`, `truncated_games == 0`, Public-State-Only 엄수, Rust `crates/` 전략 휴리스틱 0줄.
4. **봉인 평가 데이터 격리 (Sealed Holdout Hygiene)**:
   - `GOLD_HOLDOUT1_0..999` 및 `SEALED_HOLDOUT2`는 학습, PLR, 개발 평가에 절대 사용 금지 (최종 봉인 평가 전용).
   - 개발, 진단, 비교 평가는 `DIAG_PROBE_W_0..99` (White 100), `STAKE_DIAG_0..99` (Stakes 4–8 각 100), `GOLD_BENCH_0..499` (Gold 500) 및 15-Deck `GOLD_BENCH_` / 릴리즈 검증 전용 unseen `GOLD_HOLDOUT_`를 엄격히 분리해 사용한다.
5. **안전한 증분 실험 & 레포/Worktree 운영 정책**:
   - **단일 `origin/main` fast-forward push 원칙 (PR 미사용)**: 상시 단일 `main` worktree를 유지하며, 장시간 GPU 학습 중 병렬 개발이 필요할 때만 임시 worktree 1개를 생성하고 머지 즉시 제거한다.
   - Rust release 빌드(`_native.abi3.so`) 교체 및 학습/평가는 실행 프로세스 0개 확인 후 순차 실행.
   - `configs/v15*`, `configs/v16*`, `model-v43-best-gold` 및 과거 마일스톤 체크포인트 영구 보존. 모든 리포트, 코드, 문서 내 개인 절대경로, 사용자명, 호스트명, IP **0건** 유지.

### 자가개선 설계 원칙 4가지 및 영구 순수 RL 가드레일 (Pure RL Contract)
1. **영구 순수 RL 가드레일 (Pure RL Only)**:
   - **추론 시 휴리스틱 및 강제 액션 오버라이드 전면 금지**: 예) 킬각 시 `PlayHand` 강제, 하드코딩된 상점/조커/리롤 규칙 금지.
   - **인간 임의 보상 쉐이핑 페널티 전면 금지**: 예) `Discard`/`Sell` 임의 감점, `cSell` 보상 페널티 금지(보상 항 0 — Verdant Leaf, Luchador, Diet Cola, Invisible Joker 등 정당한 전투 매각 억제 방지).
   - **순수 학습 가능 신경망 배선 유지**: `v43_combat_macro_gate`, `physics_skip`, `mean_pool_skip` 등 미분 가능한 아키텍처 스킵 경로는 휴리스틱이 아닌 순수 표현 구조로 유지한다.
   - **사전식 최적화(Lexicographic Optimization)**: 1순위 목적함수는 순수 Ante 8 승리(`+1.0`)로 유지해 탐사의 순수성을 지킨다. 동률 구간 tie-breaker가 필요할 경우 (a) 지배성 불변(`ε << 1`), (b) 할인율(`gamma`) 방향 일치, (c) 비해킹성 3조건을 모두 충족해야 한다.
2. **지표/보상 레드팀 규칙(분모 축소 / 보상 해킹 사전 검증)**: 새 보조 지표나 보상을 도입하기 전에 봇이 직전 행동(조커 매도 등)으로 분모를 줄여 `1.0` 착시를 만들 수 있는지 먼저 검증한다. 전투 노력 진단은 `effort_current` 단독 사용을 금지하고, 블라인드 진입 스냅샷 기준 `final_hand_effort_retained` + `joker_count_drop` + `final_blind_score_ratio`를 함께 오프라인 지표로 확인한다. `cSell`/`dignity_guard`는 승격 차단기(blunt `block`)가 아닌 **읽기 전용 진단 청진기(`warn` 권장)**로만 운용한다.
3. **이론 우선 및 안전 마이그레이션 원칙**: 기존 코드 제약(예: HL-Gauss `v_min=0.0`, 레거시 heuristic 혼재) 때문에 이론적으로 덜 깔끔한 우회안으로 타협하지 않는다. 이론에 맞게 코드를 수정하되 체크포인트 메타데이터 명시, 안전 전환(`reproject_hl_gauss_value_head`, Cargo feature 격리), 수치 단위 테스트를 항상 세트로 구현한다.
4. **검증 완료 플래그 기본값 승격 원칙**: 신규 실험 플래그는 1세대 실전 검증 전까지만 opt-in으로 두고, 우위가 증명되면 즉시 표준 기본값(`STANDARD_DEFAULTS`)으로 승격하며 사장된 구세대 플래그는 과감히 제거한다.

## 2. 현행 코드베이스 아키텍처 & 완료된 인프라 마일스톤

### Rust 워크스페이스 (`crates/`)
- **`balatro-core`**:
  - `rules.rs` (stake/boss target/interest `f64` 단일 진실 공급원), `action_map.rs` (macro/pointer 공통 해석 및 `validated_pointer_card_targets`), `encoder.rs`, `token_encoder.rs` (`v7` / `v8_physics` / `v9_all_deck` / `v10_zero_drop` / `v11_zero_drop_p2`), `extract.rs` (face-down/Stone 마스킹, `BlindView.mouth_hand`/`eye_hands`), `pointer.rs`, `privileged.rs`, `physics_summary.rs`, `public_reseed.rs`, `vocab.rs`, `schema.rs`.
  - 통합 회귀: `tests/` 6개 테스트 모듈 (`all_deck_core_regressions.rs`, `luajit_oracles.rs`, `public_field_contract.rs` 등).
- **`balatro-solver`** (구 단일 `lib.rs` 5,415줄 분리 완료):
  - `lib.rs` (얇은 facade, `pub use` 재수출), `types.rs`, `combat.rs` (조커·카드 순서 탐색, `solve_combat_with_subsets_opt`, 단위 테스트 `combat_tests.rs`), `discard.rs` (5-field 히스토그램 + `Five of a Kind`), `boss.rs` (Flint/Crimson Heart/Needle+Burglar 프록시), `physics_probe.rs` (`back` 포함 thread-local LRU + shared plan cache), `fallback.rs` (Eye/Mouth 필터), `order_opt.rs`.
  - 통합 회귀: `tests/oracle_signoff.rs` (**5/5 PASS**), `tests/all_deck_solver_regressions.rs` (8/8 PASS).
- **`balatro-infer`**:
  - `lookahead.rs` (락프리 Zero-Copy Combat Phase 0 + 결정론적 1~2-ply Shop/Pack Lookahead, successor별 fresh `PhysicsProbeCache`), `eval_arena/` (디렉터리 모듈), `hybrid_env/` (디렉터리 모듈, 15개 표준 덱 `deck`/`back`, `step_pointer` 미사용 `CombatCandidates` 생략), `anytime_pimc.rs`, `closed_loop.rs`, `closed_loop_pool.rs`, `discard_subsets.rs`, `live_order.rs`, `action_helpers.rs`, `heuristic.rs` (`legacy-heuristic` feature), `server.rs`, `main.rs`.
  - 통합 회귀: `tests/fixtures_parity.rs`, `tests/order5_integrity_contracts.rs`.
- **`balatro-py`**: PyO3 zero-copy bindings (`NativeHybridVecEnv`, `NativeEvalArena`, `write_shop_lookahead_into`, `step_batch_with_cards_followups_i64`, `deck`/`back` 옵션).

### Python 모델·학습 스택 (`src/balatro_fsd/`, `scripts/`, `tests/unit/`)
- **모델 & 학습 코어 (`src/balatro_fsd/training/`)**:
  - `token_model.py`: `4L d=256 EntityTokenTransformer` + `pointer_v1` (17-way Action Type + 49-token Entity Pointer + Autoregressive Card-Target Pointer) + `SubsetScorerHead` (`10-dim` 순수 물리 + `play_score_prior`) + 선택 모듈(`aux_survival_head`, `p_win_calib_head`, physics-skip, V42 `use_v42_layer_fused_pma`, V43 `v43_val_l3_grad_scale`/`use_v43_phase_routed_pma`/`use_v43_combat_macro_gate`). 상수 인덱스/스케일 버퍼 `persistent=False`, `_pointer_card_target_terms` 활성 행 슬라이싱 및 zero-sync `scatter_`.
  - `token_encoder.py` (`v7 186/666`, `v8_physics 190/825`, `v9_all_deck 211/825`, `v10_zero_drop 211/1497`, `v11_zero_drop_p2 252/1497`), `token_online.py` (atomic save, `optimizer_state_dict`/`rng_state` 저장·복원), `segment_runner.py` (공용 수렴 드라이버·process group 종료·crash-safe partial resume), `shared_ring.py` (2-slot async ring buffer, `deck`/`back` 전달).
- **현행 `scripts/` (30개 Python 스크립트)**:
  - 학습/드라이버: `train_token_ppo.py`, `run_v32a_converge.py`, `run_v38_pipeline.py`, `run_v41.py`, `run_v42.py`, `run_v31c_converge.py` (레거시).
  - 평가/감사/GRVC/운영: `eval_token_transformer.py`, `eval_shop_search.py`, `eval_closed_loop_search.py`, `compare_checkpoints.py`, `calibrate_pwin_grvc.py`, `review_lost_games.py`, `review_pure_rl.py`, `audit_*`, `inspect_postmortem.py`, `probe_postmortem_solvability.py`, `run_balatrobot_agent.py`, `run_companion_receiver.py`.
  - 검증/CI: `verify_batch_a_physics.py`, `verify_r1_r2_audit.py`, `verify_solver_signoff.py`, `verify_bit_exact_256x128.py`, `verify_luajit_oracles.py`, `verify_sim2sim_diff.py`, `ci_lint_changed_lines.py`.
- **현행 주요 CLI 옵션**:
  - `--obs-version {v7,v8_physics,v9_all_deck,v10_zero_drop,v11_zero_drop_p2}`, `--deck`/`--back` (기본 `b_red`), `--allow-v8-to-v9-warmstart`, `--resume-partial`, `--milestone-interval-sec`, `--milestone-interval-cycles`, `--milestone-keep`.
- **테스트 (`tests/unit/`, 167개 `test_*.py` 모듈)**:
  - 핵심 신규: `test_bit_exact_hotpath_opt.py`, `test_python_p0_refactor.py`, `test_r2_shop_lookahead_and_decks.py`, `test_all_deck_regressions.py`, `test_pointer_head.py`, `test_v8_physics.py`, `test_play_score_prior.py`, `test_token_online.py` 등.

### 완료된 엔지니어링 마일스톤 (DONE)
- **R1 Solver 리팩터링** (`artifacts/r1_refactor_report.md`): 단일 `solver/lib.rs` 6개 모듈 분리, `rules.rs`/`action_map.rs`/`lookahead.rs` 분리, thread-local LRU cache, zero-copy Combat Lookahead, golden `max_abs_diff == 0.0`.
- **R2 Shop Lookahead + 15-Deck** (`artifacts/r2_shop_lookahead_report.md`): Public-State-Only 1~2-ply Shop/Pack Lookahead(`write_shop_lookahead_into`, `step_batch_with_cards_followups_i64`) 및 15개 표준 덱 `deck`/`back` 연동 완료.
- **All-Deck Edge-Case 수정 & Sign-Off** (`artifacts/all_deck_fix_report.md`, `artifacts/solver_signoff_report.md`): P0 3 / P1 10 / P2 8 수정, **`oracle_signoff` 5/5 PASS (`failed_jokers: 16 → 0`)**, `STATIC_GATE=PASS`, `v9_all_deck` 15-deck × 5-state (75-state) Rust↔Python parity **`max_abs_diff = 0.0`**.
- **Python P0/P1 리팩터링** (`artifacts/python_p0_refactor_report.md`): `segment_runner.py` + `run_v31c_converge.py`, 30분/120-cycle 마일스톤 체크포인트, crash-safe partial resume, `v8 → v9` zero-init warm-start 어댑터, 단일 pass weight hash, `evaluate_buffer` 벡터화.
- **5단계 무손실 핫패스 최적화 (`af4fbfa`~`497749c`, CPU 검증 완료 / MPS 실측 대기)**:
  - `token_model.py` 상수 버퍼 `persistent=False` (`af4fbfa`), `_pointer_card_target_terms` 활성 행 슬라이싱 & 17회 호스트 동기화 제거 (`50881c8`).
  - `train_token_ppo.py` `SubsetScorerHead` 활성 행 슬라이싱 & `beta==0` no-grad Teacher KL (`9e5b49a`).
  - `combat.rs` 불필요한 `game.clone()` 및 top-16 재시뮬 생략·스택 배열 무할당 순서 탐색 (`91bbd3f`), `step_pointer` 미사용 레거시 `CombatCandidates` 생략 (`497749c`).

## 3. 누적 벤치마크 기준선 & 확정된 인과 교훈 (2026-12-23 기준 아카이브)

### Phase 1–2 아카이브 (완료)
- `Hybrid v3` (무학습 휴리스틱): White `2.8%`.
- `mlp_v2` (CPU Async PBT): White `55.1%` (Fixed `52.2%` / Blind `58.0%`) → 초기 교사 역할 종료.
- **`v4` Champion (`4L d=256 EntityTokenTransformer`)**: White Dev `87.0%`, **`SEALED_HOLDOUT2` `87.0%` (`870/1000`)** — Phase 1 종료.

### Gold Stake 진화 기록 (`GOLD_BENCH_0..499`, 500판 기준)

| 버전 / 구간 | 핵심 변경 | Gold 500 OFF | Gold 500 Lookahead ON | White 100 | 비고 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `v16` (100M) | 36-macro + Rust Greedy | 5.2% | — | 86.9% | 구 Gold 천장 |
| `v24 Seg 3` (`c0b9de9`) | 10-dim `SubsetScorer` + `PureWin` | 7.2% | — | 88.0% | 구 5% 천장 돌파 |
| `v26` (`ae1d711`) | `optimize_order=True` | 7.6% | — | 88.0% | `36-macro` 최고치 |
| `v29 Main Seg 13` | `v8_physics + pointer_v1` Async PPO (`convex_progress_win`) | 9.8% | — | 91.0% | `7.6%` 천장 돌파 |
| `v29c Seg 2` | Batch A 물리 패치 적응 | 11.6% (audit 12.4%) | **14.8%** (`+2.4%p`) | 84.0% | Combat Phase 0 GO |
| `v30 c1 / c1b` | Lookahead Offline Distillation | 9.2% / 11.4% | 11.2% / 13.2% | 80.0% / 83.0% | **NO-GO 확정** |
| `v31a Seg 5` | `pure_win` 전환 (5 Seg) | 16.2% (audit 15.4%) | **19.4%** (`+4.0%p`, `p=0.0151`) | 80.0% | `p95=60.82ms` |
| **`v31b` (진행 중, cutoff `21:15 KST`)** | `pure_win` 연장 + White 5% (`8:0.75,7:0.15,6:0.05,1:0.05`) | **19.4% (`97/500`, Seg 10)** | Stage A 벤치 대기 | **92.0% (Seg 9)** / 85.0% (Seg 10) | NaN/softlock/refused/retry `0` |

### 확정된 인과 교훈
1. **`v30` Offline Distillation NO-GO 확정**: 오프라인 증류(`c1`/`c1b`)는 교사 스케일 불일치 보정 후에도 원본 정책 대비 하락해 폐기했으며, **순수 온라인 PPO + 추론 시 Lookahead** 조합을 공식 채택했다.
2. **`v8_physics + pointer_v1 + pure_win` 돌파구**: 구 `36-macro` 7.2–7.6% 천장을 깨고 `pure_win` 단독(Lookahead OFF) `19.4%`까지 상승 중이며, 추론 시 Combat Lookahead가 추가 `+2.4~4.0%p` 이득을 일관되게 제공했다.
3. **잔존 병목**: `v31a` 기준 사망 시 `xMult0` 비중(`73.05%`)·패배 시 보유 골드(`$17.4`)·리롤(`4.27회/런`) 등 상점/가치판단 병목이 남아 있으며, **Stage A 2-ply Shop Lookahead**와 **Stage C Distributional Critic(HL-Gauss)**이 핵심 해소 수단이다.
4. **순수 물리 오프로딩 효과**: 조커·카드 순서 최적화(`optimize_order`)는 학습 없이 핸드 점수를 개선하며, `oracle_signoff` 5/5로 150개 조커·15개 덱의 물리 정합성을 확보했다.

## 4. 과거 4단계 실행 로드맵 아카이브 (Stage A → Stage D)

### Stage A — 통합·릴리스 빌드·기준 벤치마크 (`v31b` 종료 `21:15 KST` 직후)
1. 실행 중인 학습 프로세스 0개 확인 후 단일 `main` 브랜치로 통합 및 여분 worktree 제거(필요 시 직후 커밋 메타데이터 정리).
2. `_native.abi3.so` release 빌드.
3. MPS 커널/빈 슬라이스 + 전체 Rust/Python 통합 게이트 재검증 (`max_logit_diff == 0.0`, `SLA PASS`).
4. `v31b BEST` **500판 3-way 벤치마크 (`--obs-version v8_physics`, `OFF` / `Combat ON` / `Combat + 2-ply Shop ON`)** 및 `af4fbfa`~`497749c` 최적화 10-cycle `s/cycle` A/B 실측.

### Stage B — `v31c` 수렴 학습 (`scripts/run_v31c_converge.py`)
- **설정**: Lookahead OFF, `pure_win` PPO, **`v9_all_deck (211/825)`** (Seg 1만 `v31b BEST`에서 `--obs-version v9_all_deck --allow-v8-to-v9-warmstart` 0-손실 전환 로드, `+5,376 params / +0.12%`; Seg 2부터 `v9_all_deck` 네이티브 로드), `stake_mix=8:0.75,7:0.15,6:0.05,1:0.05`, `4L` (`state_dict` 구조 불변), 30분/120-cycle 마일스톤 & crash-safe partial resume.
- **수렴 상태 머신**: `2.5e-5 → 1.25e-5 → 6.25e-6` (각 단계 Gold-500 3연속 미개선 시 감쇠, 마지막 단계 3연속 미개선 시 `CONVERGED_STOP`).
- **안전 가드**: White-100 `< 82.0%` 시 BEST 승격 차단 및 경고/복구 플래그 기록.

### Stage C — All-Deck × All-Stake 브레이킹 업그레이드 & 클라우드 스케일업
- **전환 조건 (택 1)**:
  1. Stage B 정식 `CONVERGED_STOP`.
  2. 조기 목표 달성 (`Gold OFF >= 40%` 또는 `Lookahead ON >= 50%`).
  3. `1.25e-5` 감쇠 이후 승률·`pre_ev` 정체 및 4.4M 용량/스칼라 Critic 한계 확인.
- **5대 핵심 작업**:
  1. **`v9_all_deck (211/825)` 15개 덱 통합**: Stage B에서 이미 `v9_all_deck` 네이티브 체크포인트 확보 → 별도 `v8→v9` 마이그레이션 없이 15개 덱 × 8개 스테이크 단일 모델 학습 진입.
  2. **입출력 스키마 단일 브레이킹 업그레이드**: `P1-1`(Black 6번째+ 조커 판매 / Magic 3번째+ 소모품 `macro_head` 확장), `hand > 16` pointer, `ConsumableView.debuffed`·`JokerView.pinned` 일괄 반영.
  3. **Distributional Critic (HL-Gauss / Categorical) + 데이터 기반 용량 선택**: 스칼라 MSE Critic 한계 해소; `4L` 유지 vs `6L/wide`는 Stage B 수렴 결과와 **3-Tier 추론 데드라인(Tier 1 `<= 100ms`, Tier 2 `<= 300~500ms`)**을 기준으로 결정.
  4. **조건부 후반부 집중 커리큘럼**: Stage B 사망 분포에서 Ante 6–8 비중이 높으면 Rust `HybridVecEnv`에 Ante 5–7 Snapshot Ring-Buffer Reset (`20–30%`, RNG 재시딩) 투입.
  5. **대규모 스케일업**: 로컬 3세그먼트 안정성 검증 → 멀티-GPU/클라우드 환경(`n_envs=2048`)에서 500M–1B 스텝 학습 및 체크포인트 동기화. **목표**: Gold `40–50%+ OFF` / `50–65%+ ON`, All-Deck × All-Stake.
- *(운영)* Stage B가 `main`에서 구동 중인 동안에는 Stage B와 무관한 확정 항목(② 스키마 확장, ③ opt-in HL-Gauss, ⑤ CUDA `n_envs=2048` 프로필)만 임시 worktree에서 CPU-only 선행 개발 가능.

### Stage D — 최종 배포 & 봉인 평가 (Final Delivery)
- Windows 11 Steam Balatro + Steamodded Lua 브릿지 연동 (`Combat + 2-ply/3-ply Shop Lookahead`, **3-Tier 추론 데드라인: Tier 1 `p95 <= 100ms` / Tier 2 `p95 <= 300~500ms` (Hard Cap `1,000ms`) / Tier 3 `<= 1,000ms` (Think `<= 2,000ms`)**, `refused_actions == 0`, `softlocks == 0`, `truncated_games == 0`, Public-State-Only, 전략 휴리스틱 0건).
- 실게임 JSON 덤프↔시뮬레이터 1:1 패리티 확인 및 **Sealed Holdout 최종 1회 평가**.

## 5. 표준 실험 기록 및 리포트 규격

모든 실험 완료 시 아래 산출물을 atomic 저장한다(개인 경로·사용자명·호스트명·IP **0건** 스크럽 필수).
- **진행/최종 리포트**: `artifacts/<exp_id>_progress.json`, `artifacts/<exp_id>_report.json`, `artifacts/<exp_id>_report.md`.
- **필수 포함 지표**:
  - `GOLD_BENCH 500`, `DIAG_PROBE_W 100`, `STAKE_DIAG 100` (Stakes 4–8) 승률 및 평균 Ante.
  - 사망 Ante 분포(`A1–A8`), `A7 도달 → 승리 전환율`, Lookahead 3-way 비교(`OFF` / `Combat ON` / `Combat + 2-ply Shop ON`).
  - 전략적 플레이 다양성(`strategic_diversity`: 조커/핸드/소모품/덱 활용 다양성 및 엔트로피 건강성).
  - 경제·전투 감사(진단 전용): `xMult0`, `mean_dollars_at_death`, `mean_rerolls_per_run`, `clear_miss`, `Steel NP`, `Blue Seal NP`.
  - 안전성·SLA: `nan_count`, `inf_count`, `refused_actions`, `softlocks`, `truncated_games`, `max_logit_diff`, `latency_p50_ms`, `latency_p95_ms`.

## 6. 과거 마일스톤(v31c → v36b) 및 30.4% → 50%+ 연구 아카이브 (2026-12-26)

### 6.1 검증된 Red Deck Gold-500 (`GOLD_BENCH_0..499`) 진화표

| 버전 | 주요 변경 | Gold-500 (승/500) | 평균 Ante | White-100 | 비고 |
|:---|:---|---:|---:|---:|:---|
| `v31c` | `v9_all_deck` 스칼라 Critic + KL Kickstart | 18.6% | — | ~88–90% | Stage B 초기 기준선 |
| `v32b` | 51-bin HL-Gauss + 128-step + `sub_ent` 안정화 | 24.6% (123/500) | — | 90.0% | `+6.0%p` |
| `v33b` | Post-readout Queries + Split Heads + Two-timescale GAE + Rust FDR | 28.0% (140/500) | — | — | `+3.4%p` |
| `v34` | Rust `64d physics_summary` Skip 직결 | 28.8% (144/500) | — | — | `+0.8%p` |
| `v35a_ext` | 5x Skip LR(`wd=0`) + Dual Privileged Critic | 29.6% (148/500) | 5.198 | 89.0% | `+0.8%p` |
| **`v36a_seg6`** | **`64d` Nonlinear Physics-Skip Residual MLP + LR Warmup** | **30.4% (152/500)** | **5.132** | **89.0% (8.09)** | **GitHub Release `v36a-seg6`** (`A7->W 84.9%`, `D6-7 14.2%`) |
| `v36b` *(진행 중)* | Context-Conditioned FiLM MLP + Aux Survival Head + `val_calib_coef=8.0` | Seg 1: **30.4%** | **5.192** | **91.0% (8.15)** | `L3 E90 9→10`, `qro_e90 23→25`, `aux_surv 0.66→0.18` |

### 6.2 완료된 핵심 인프라 마일스톤
- **Rust 4-경계 패닉/데드락 하드닝 + PGO `_native.abi3.so`** (`b7e69d5`, SHA-256 `2ec9a330...`): 프로덕션 Rust `unwrap`/`expect`/`panic!` **0건**, 10개 전 게이트 PASS, `cargo test` **152/152**, 21-버퍼 SHA-256 **0-ULP 일치**.
- **Windows 11 실게임 BalatroBot JSON-RPC 어댑터** (`cde59ec`): `src/balatro_fsd/bridge/balatrobot_adapter.py`, `scripts/run_balatrobot_agent.py`, 단위 테스트 33개 포함 총 **272/272 OK**.
- **GitHub Releases 체크포인트 배포 정책** (`fc03af4`, `AGENTS.md` §9): `.pt` Git 미커밋, `v36a-seg6` Release 자산(`78.94 MiB`) 업로드 완료.

### 6.3 문헌 교차검증 기반 핵심 진단 (2024–2026)
1. **Discounted `V(s)` vs. Undiscounted `val_ece` 구조적 불일치 (최우선 발견)**:
   - 현행 `ValueCalibrationTracker`는 `gamma=0.996` 할인된 `V(s)`를 비할인 이진 승패 `{0, 1}`과 직접 비교한다. 따라서 `pre_ev >= 0.93`으로 완벽히 수렴하더라도 **`val_ece ~ 0.12–0.16`의 하한선**이 물리적으로 남는다.
   - `val_calib_coef`를 할인된 Critic에 과도하게 올리면 오히려 PPO GAE 부트스트랩을 왜곡할 수 있으므로, **비할인 `gamma=1.0` 승률 전용 헤드 분리**가 정석 해법이다.
2. **Readout Rank Collapse (`CLS_COLLAPSE`: `clsE90=9`, `polE90/valE90=12`, `cls/pool=0.45`)**:
   - 최근 Transformer 표현 붕괴 문헌과 일치하게, `L1/L2` 내부 표현(`eff_rank ~96`)이 단일 `[CLS]` readout에서 정보 절반 이상을 잃고 있다. **`mean_pool` zero-init skip 결합**이 가장 안전한 Collapse-Free Readout 해법이다.
3. **장기 크레딧 / 희소 보상 (`D1-3 30.6%`, `Macro Discard ~95%`)**:
   - AlphaDefect / SpireNet (2026) 및 Transformer RL 문헌 기준, 밀집 보조 태스크(`clear_blind`, `survive_next_ante`), 교정된 Value 기반 **PIMC / 다중 라운드 탐색**, 그리고 **`ExIt`(Expert Iteration) 증류**가 30% → 50%+ 도약의 검증된 표준 경로다.
4. **현재 `v36b` 스티어링 판정: `[HEALTHY_CONTINUE]`**:
   - `Seg 1`부터 `30.4%` 타이(Ante **`5.192`**, `White 91.0%`), `L3 E90` `9→10`·`qro_e90` `23→25` 상승, `aux_surv` `0.66→0.18` 급감, `pre_ev=0.927~0.934`, `gnorm=1.0~1.38`, `s/cyc=7.75s`, `NaN/Error=0`. **`v36b`는 중단 없이 자연 완주/수렴까지 유지한다.**

### 6.4 후속 3단계 돌파 로드맵 (`v37a → v37b → v38`, `v36b` 종료 후 순차 실행)
- **`v37a` — 비할인 `p_win_head` (`gamma=1.0`) + Collapse-Free `mean_pool` Readout Skip** *(100% Python, 0-ULP warm-start)*:
  - 기존 `p_win_head`를 `gamma=1.0` 비할인 이진 MC 승패 BCE(Public-State-Only, truncated-tail 마스킹)로 학습해 **진짜 `val_ece(p_win) < 0.08`**을 달성하고, `value_head`(`gamma=0.996`)는 PPO GAE 전용으로 역할 분리.
  - `head_in`에 `mean_pool` **zero-init projection**을 추가해 `polE90/valE90`을 `12 → 30+`, `cls/pool`을 `0.45 → 0.70+`로 끌어올림.
- **`v37b` — `6L × d=256` 깊이 확장 A/B + Gradient Accum `2×` 선택 적용** *(`AGENTS.md` §8.3 충족 직후)*:
  - `v37a`에서 `cls/pool >= 0.70`, `polE90 >= 30`, `val_ece(p_win) < 0.08`, `dorm% < 5%` 충족 시 `6L × d=256` 깊이 확장 A/B 수행 (`minibatch_size=4096` 유지 + 필요 시 Grad Accum `2×`로 실효 배치 분산 완화).
- **`v38` — 교정 `p_win_head` 기반 Search 해금 + ExIt 증류 (`EXIT_TRAIN_0..1999`)**:
  - `val_ece(p_win) < 0.08` 확보 후 Tier-2 `Shop Lookahead` / 다중 라운드 `Combat Rollout` 재평가(`GOLD_BENCH_0..499`, `p95 <= 300~500ms`) 및 탐색 오버라이드 턴 ExIt 증류(`GOLD_BENCH`/Sealed 완전 격리)로 Greedy와 Search 동반 상승.

### 6.5 v38 Public-State-Only Post-Game Review & Iterative ExIt Self-Improvement Plan

1. **Motivation & Empirical Trigger**:
   - `v37b` Seg 1 실측에서 비-Verdant Leaf 전투 중 조커 매도 **`combat_sell_joker_count` (`cSell`) = `1,213`회** (`338 / 500` Gold-500판, **`67.6%`**)가 관측되었다. 근본 원인은 `pure_win` + Two-timescale GAE (`gamma=0.996`) 하에서 조커 매도가 핸드를 소모하지 않은 채 소지금/빈 슬롯을 늘려 **`gamma * V(s') - V(s) > 0` 환상 양의 TD 오차(phantom positive TD error)**를 만들기 때문이며, 여기에 만성적인 `MACRO_MISS` (`Discard`, `m1sM% = 93.1%`)와 상점 `xMult` 스킵이 겹쳐 있다.
   - 순수 PPO 단독 학습은 **`~30.4%` (`152/500`) 플래토**에 도달했다. 반면 `20x LR` + 빠른 EMA warmup으로 보강된 비할인 **`p_win_calib_head`**가 교정되면서, 패배 판의 분기점을 신뢰성 있게 채점하는 반사실(counterfactual) 기보 복기가 가능해졌다.

2. **Research Foundations**:
   - **ExIt** *(Anthony et al., NeurIPS 2017)*: 탐색 기반 Expert가 만든 고가치 교정 행동을 Apprentice 정책에 증류하고, 개선된 Apprentice로 다시 탐색하는 반복 자가발전 루프.
   - **Kickstarting RL** *(Schmitt et al., DeepMind 2018)*: 보조 CE/KL 증류 손실에 감쇠 가중치 `beta(t) -> 0`를 적용해, 정책이 고정 교사(teacher) 천장에 갇히지 않고 능가하도록 유도.
   - **MuZero Reanalyze** *(Schrittwieser et al., 2021)*: 세대가 넘어갈 때마다 최신 체크포인트로 기보를 재분석(re-review)해 낡은 타깃(stale-target) 과적합을 방지.
   - **Pluribus / ReBeL** *(Brown & Sandholm, 2019–2020)*: **Public-State-Only determinization** — 원본 에피소드의 미래 RNG 시드를 재사용하지 않고 공개 관측 스냅샷에서 새 무작위 미래 RNG 시드 **`K >= 16`**개로 재샘플링(미래 시드 누수 `0%`).

3. **Exact Annealing & Generation Schedule**:
   - **손실 함수**: `L_total = L_ppo + beta(t) * L_exit_ce` (검증된 반사실 액션에 대한 **fp32 masked CE**, `privileged=None`).
   - **감쇠 스케줄 (`v38a`부터 기본 적용)**: 초반 **10사이클 선형 warmup ramp** (`0 -> beta_0`) 이후 세그먼트에 걸쳐 **`beta_0 -> beta_min` cosine annealing**:

   | 세대 | 기보 복기 데이터셋 | 출발 체크포인트 | `beta` Cosine 스케줄 (10c warmup 후) | 목표 게이트 |
   |:---|:---|:---|:---|:---|
   | **Gen 1 (`v38a`)** | `EXIT_TRAIN_0..499` | `v37b_seg1` *(또는 `v37b` BEST)* | **`0.15 -> 0.04`** | `cSell -50%+`, Gold-500 **`> 32%`** |
   | **Gen 2 (`v38b`)** | `EXIT_TRAIN_500..999` *(Reanalyze)* | `v38a` BEST | **`0.12 -> 0.03`** | Gold-500 **`> 35%`**, `AGENTS.md` §8.3 충족 시 `6L × d=256` 해금 |
   | **Gen 3 (`v38c`)** | `EXIT_TRAIN_1000..1999` *(Reanalyze)* | `v38b` BEST | 보정 후 재설정 | 라이브 Windows Tier 2/3 PIMC 탐색 통합 |

4. **Safety & Isolation Guardrails**:
   - **시드 완전 격리**: 오직 **`EXIT_TRAIN_0..1999`**만 허용 (`GOLD_BENCH_*`, `WHITE_BENCH_*`, `GOLD_HOLDOUT1*`, `SEALED_HOLDOUT2*` 엄격 금지).
   - **통계적 유의성 필터**: **`delta_pwin >= 0.05` AND `z >= 1.645`** (합성 SE z-score) 통과 건만 증류셋에 채택.
   - **자동 과적합/붕괴 차단**: **`exit_acc > 0.95`** 또는 **`sub_ent < 0.80`** 감지 시 `beta`를 즉시 절반(`beta *= 0.5`)으로 감쇠.
   - **순수 물리 원칙**: Rust `crates/` 내 전략 휴리스틱 **0줄**, Public-State-Only(`privileged=None` at review/eval/inference), `softmax`/`KL`/`HL-Gauss`/`CE` 전부 **fp32** 유지.

5. **Fast Reanalyze Hardware Preset (fp32-only, M5 Ultra / MPS, `feat/cli-presets` 정합)**:
   - 다음 세대 `EXIT_TRAIN_0..1999` Pool Reanalyze 기본 권장 플래그(`scripts/review_lost_games.py`, **2,000시드 ~4~5분 목표**):
     ```bash
     --rollout-engine pool --pool-subpools 2 --pool-slots 1024 \
     --rayon-threads 24 --n-threads 24 --replay-slots 256 \
     --n-slots 128 --torch-threads 2 --device mps
     ```
   - **정밀도 정책 (strict fp32)**: `AGENTS.md` §7.1-6 원칙에 따라 **Encoder `bf16` autocast는 적용하지 않고 전 구간 fp32를 유지**한다.
   - 추가 허용 최적화(fp32 동치 유지): `torch.inference_mode()` 전환 및 2-프로세스 MPS 샤딩(`0..999` + `1000..1999`).

## 7. v39b 이후 5-Phase 로드맵 아카이브 (2026-12-28)

> 기존 5대 엔지니어링 불변 원칙·자가개선 설계 원칙 4가지·Public-State-Only 계약을 그대로 계승한다.

| Phase | 핵심 목표 | Exit Gate |
|:---|:---|:---|
| **Phase 1 (v39b)** | 완전 0-heuristic + H3 14슬롯 + R1~R7 Rust 최적화 + B4 FFI + 리롤 상한 64 + R2 Paired-CRN/Split-Half | Unseen-500 >= 40.0%, joker_count_drop <= 0.45, heuristic-v3 == 0 |
| **Phase 2 (v39c)** | R2 `--positive-mining ON` (승리 런 Ante 2~5 xMult/스케일링 피벗) + 2세대 연속 상승 검증 | Unseen-500 >= 43~45% 또는 Teacher Gap 포화 실측 |
| **Phase 3 (엔진 자립 & 진실 검증)** | jackdaw-balatro 내부 vendor 이관 완료(`vendor/jackdaw-balatro` 고정 커밋 스냅샷) + 동결 LuaJIT 오라클(150조커/28보스/2,260핸드) CI 편입 + TOP 10 엣지 Sim-to-Sim/Real 차분 검증 + Engine↔Model Zero-Drop 감사(P1 4건·P2 F4~F26, obs version bump + contract tests) | 외부 sibling 경로 의존 0, vendored upstream 바이트 불변, 치명 물리 오차 0 |
| **Phase 4 (Tier 2 라이브 PIMC)** | BalatroBot v1.5.2 pinned 유지 + Lua Companion Exporter(full PlayerView) + persistent TCP NDJSON + 4배속 애니메이션 이내 150~400ms 선택적 PIMC 탐색 + 상태 복원 정합성 | 단일 정책 대비 +5~10pp, 체감 지연 <= 400ms, full PlayerView 100% export |
| **Phase 5 (15 Decks x 8 Stakes)** | Red x 8 -> Tier A(5덱) -> Tier B(6덱) -> Tier C(Plasma/Anaglyph/Erratic) -> 15x8 통합 Replay Mix | 전 15덱 Gold Stake 균일 고승률 + Sealed Holdout 검증 |

### 운영 원칙 (Operating Principles)
1. 공식 승격·릴리즈 판정은 100판 대신 완전 미사용 Unseen 500판(SE ±2.2%)과 시드 창 완전 격리를 기준으로 삼는다.
2. 모델 아키텍처는 `AGENTS.md §8.3` 표현·보정 건강성 게이트(`clsR >= 0.70`, `polE90 >= 30`, `val_ece_pwin_g < 0.08`, `dorm% < 5%`, `update_ratio >= 1e-5`)를 충족하면 `6L × d=256` 이상으로 확장할 수 있다(고정 4L 상한 없음).
3. 컴퓨트 우선순위: 관측 정밀도 -> 교사 신호 순도 -> 추론 시 탐색(PIMC) 순서를 따른다.

### Engine↔Model Zero-Drop 감사 등록 (Phase 3/4)
- **P1 4건(프로덕션 수정 미적용)**: F1 Idol/Mail-In/Ancient/Castle H3 slots 33..42 hidden RNG leak (WT-Z 메모가 `player_view.rs` face-up gate vs `extract.rs:628-635` 확인; 수정 대기), F2 joker public internal counters/targets, F3 pack joker functional stats, F8 Orbital Tag `orbital_hand`.
- **P2 F4~F26 그룹**: 감사 ID별 추적, v39d 또는 Phase 3/4에서 obs version bump + contract tests와 함께 순차 처리 예정. WT-Z 계약 테스트 스위트 (commit `2a189e77`, `docs/ZERO_DROP_CONTRACT_NOTES.md`)는 워크트리 QA PASS, main 미머지 — v39c 종료 후 머지 대기.

### 확정 Phase 4 데이터 경로·통신 및 배포 방향
- **BalatroBot / 데이터 경로**: BalatroBot v1.5.2는 fork하지 않고 pinned 유지(RPC·기본 UI 제어 위임). 공개 상태(PlayerView) 100%는 자체 초경량 Lua Companion Exporter가 Lua `G` 테이블에서 직접 export(Phase 4 설계 기준선).
- **통신**: HTTP polling을 persistent localhost TCP NDJSON(event-driven push; fallback: atomic JSON file)으로 대체 — Phase 4 기본 후보. full PlayerView snapshot 기반 `verify_sim2sim_diff.py` Sim-to-Real 물리 차분 검증 자동화.
- **외부 사용자 원클릭 배포·패키징**: 전체 repo를 `%AppData%/Balatro/Mods/`에 clone하지 않고 임의 경로에 clone 후 원클릭 런처가 `mods/BalatroFSD*`만 자동 설치·버전 체크. GitHub Release에 `.pt` + prebuilt Windows `_native.pyd`(PyO3 abi3, `target-cpu=native` 금지, baseline x86-64) + `SHA256SUMS.txt` 동봉. release tag 기반 GitHub Actions(`windows-latest`) 자동 빌드. BalatroBot v1.5.2 호환을 위해 현재 pinned Steamodded(smods)+Lovely 버전 유지.

### 진행 현황 (2026-12-28 기준)
- **Phase 1 (v39b)**: Seg1..9 학습 완료 (Seg9 `converged_stop`, BEST `seg5` Gold-500 39.8% / mean Ante 5.610 / White-100 94.0%); Unseen-500 37.2% vs `v39a_seg4` 38.0% (Δ-0.80pp), promotion-gate REJECT — Exit Gate 미달, GitHub Release v39b 미배포.
- **Phase 2 (v39c)**: exit review window hardening + `RerollBoss` 반영 완료 (merge: 4872044); 사전 게이트 P1 수정 GRVC sub-window validator 정합화 + positive_mining final cluster pruning (commit: `f0f1a1c`; merge: d6ab669; origin/main: 9a1813e); 재검증 PASS — GRVC 1600/400 gap 0.019684, audit PASS (accepted 383/11,800, combat_panic_sell 30, noncombat induced 0.0%, guard override 0.0%), positive_mining 최종 0행(미달 4클러스터 8행 prune). 현 clean audit PASS dataset·positive 0행으로 v39c Seg1..12 detached 학습 실행 중 (완료 후 Unseen-500 비교, Release 자동 업로드 금지); v39d positive_mining 선정량/클러스터 커버리지 확장은 별도 실험. WT-Z 계약 테스트 스위트(`2a189e77`, `docs/ZERO_DROP_CONTRACT_NOTES.md`)는 워크트리 QA PASS·v39c 종료 후 머지 대기.
- **Phase 3 (엔진 자립 & 진실 검증)**: `vendor/jackdaw-balatro` 고정 커밋 스냅샷 이관 완료(upstream 바이트 불변; merge: a2f5610); 동결 LuaJIT 오라클 fast/full 게이트 추가 (`scripts/verify_luajit_oracles.py`; pinned SHA-256 manifest 15종; merge: 2035d51), CI 워크플로우 배선은 후속; Engine↔Model Zero-Drop 감사 결과 등록(P1 4건·P2 F4~F26, 프로덕션 수정 미적용 — 상단 감사 섹션 참조); `verify_sim2sim_diff.py`는 full PlayerView snapshot 기반 자동 차분 검증으로 구현 대기.
- **Phase 4 선행**: PublicView `from_player_view` reseed + FDR hidden-state 누수 봉합 + `PublicSnapshotRing<3>` 프리미티브 완료 (merge: 2035d51); 데이터 경로·통신·원클릭 배포 방향 확정(상단 확정 섹션 참조), Tier 2 라이브 PIMC 본 구현 대기.
- **Main 기준선**: `origin/main` `9a1813e` (v39c 사전 게이트 P1 수정 `f0f1a1c` 머지·push 완료); Step 2-1 통합(`332b750`) 단일 PGO native SHA `07ead279094487c76a4714ff87f17aff59cc900acd65995dfbdcc894156a5279` (4,310,752 bytes), bit-exact 20/20 / solver signoff / R1–R2 / H3 parity / Python 677 OK (skipped=1).

## 8. V42 / V43 및 Standalone 배포 현황 아카이브 (`main @ 73ebe3e`, 2026-12-31)

- **당시 기준선 (`main @ 73ebe3e`, 2026-12-31)**:
  - **네이티브 (`_native.abi3.so`)**: Phase 0B 통합 리빌드(`73ebe3e`: `fix/rust-pimc-leaf-scoring` `7f673f9` 적용; `e49dc58`/`87a266b`/`8524197`는 기반영 확인), SHA-256 `56782c677ea89d14d86d60d18cb544962e99c76d5322791b1da01e1f4c940f5a` (4,388,096 bytes; `bitexact_post_merge.json` vs `bitexact_cycle1.json` 20/20 exact match, `steering_exact=True`, `otool -L` clean).
  - **V41/V42 지표**: `v41_main_seg6` Gold-500 `27.2%` / White-100 `91.0%` (`val_ece_pwin_g=0.0387`), `v42_highlr` s2 Gold-500 `29.0%` / White-100 `84.0%`, `v42_r1_pma` s2 Gold-500 `26.6%` / White-100 `92.0%` (`val_ece_pwin_g=0.0162`).
  - **V42/V43 트랙**: `deck_mixture` + additive PLR(`fdr.rs`) + `V42-R1`/`R2`/`R3` opt-in 및 **V43 근본 수정(`affc762`: L3 critic gradient 격리, phase-routed PMA, combat macro gate, `truncated_values` end-to-end)** 머지 완료 (`AGENTS.md §8.3` 통과 후 `6L × d=256+` 확장 허용).
  - **병합 완료 엔지니어링 트랙**: Sim2Live `combat_physics`(`4ecd57a`), 테스트/경합(`3f598ee`), S2 Pure Lovely 코드·Lua·테스트(`ee348ec` + `b5f6cc0`), Telemetry `kl_t1`/`pwin_calib_ece` 무결성(`c0cbbc0`), Eval/Postmortem 세분화 진단(`9fcebc9`), Shop Search `p_win_prob`(`8f55d64`), Safe Teacher KL 단일화(`61af3ed`), 테스트 위생·`XFAIL-2` 승격(`ec739f4`), 공용 `bridge/rules.py`+`encode_live_frame_json`(`889e1af` + `0aa0997`), Cycle 1A `TimeLimit.truncated`(`f4c52de` + `affc762`), Cycle 1B Latency Phase B(`c8bbdf7`), `Python P2-LibOpt`(`04366a2`), S2 Windows standalone 마무리(`66e18e3`), S3 TCP Action Dispatcher 16액션·`XFAIL-4` 승격(`16a384c` + `4da2cd8`), CLI 정리·`v43` 프리셋(`8f615ff`/`3b13a3f`), V43 Wave-B 큐(`cb68e92`/`5447098`), PIMC 공정 leaf 가치평가(`73ebe3e`/`7f673f9`).
  - **Standalone 배포 트랙 (Verdict B)**: `S2 Pure Lovely`(standalone installer/preflight·anchor validator 머지 완료; `uninstall.ps1`·실기 Steam 검증 잔여) → `S3 TCP Action Dispatcher`(16액션, `16a384c` 머지 완료) → `S4-short` 경량 패키징 / `S4-long` ONNX·Rust 추론.
  - **잔여 우선순위** (상세 Top-16 로드맵·기술부채는 [docs/BACKLOG.md](https://www.google.com/search?q=docs%2FBACKLOG.md)): ① 교정 `p_win_calib_head`(`val_ece_pwin_g <= 0.039`) 기반 Tier-2/3 탐색 Gold-500 실측 A/B(`eval_shop_search.py` 배선은 `8f55d64` 완료), ② `MACRO_MISS`(`Discard` 78.5–83%) 및 비-Verdant `cSell` 원인 감사(진단 전용 — 보상 페널티/승격 차단기 비사용; Spectral `0%`는 과거 회계 아티팩트로 종결 완료), ③ V43 실험·후속(상세 [docs/RL\_METHODOLOGY\_PLAYBOOK.md](https://www.google.com/search?q=docs%2FRL_METHODOLOGY_PLAYBOOK.md)). (#4 `61af3ed`, #5 `ec739f4`, #6 `f4c52de`+`affc762`, #9 `16a384c`는 모두 `main` 머지 완료.) F5 상점 overflow(`>8`)는 실측 eval `0/164,200`판·학습 `<=0.00342%` 에피소드로 확인되어 `v12` 스펙으로 보류.

## 9. V43 이후 15덱 자율 RL 기준선 (Waves 0–10) 및 차세대 70%+ 돌파 로드맵 (2027-01-02)

### 9.1 현행 기준선 및 검증된 체크포인트 (`origin/main @ d6fa829`, 2027-01-02)
- **엔진 및 런타임 기준선**: `origin/main @ d6fa829`, Rust `jackdaw-core` (`_native.abi3.so` SHA-256 `3c9bad29680d69bbb8f536b57ea2bd74ae43327b78ace5802ad7116ed57db5c6`, `0.39ms` / `p95 0.40ms`, Python 대비 `5.4x`, 120-snapshot parity `0.0`).
- **모델 기준선**: 4L `d=256`, `nhead=4`, `dim_feedforward=1024`, `token_seq_len=49`, `v11_zero_drop_p2`, `pointer_v1`, `SubsetScorerHead`, `hl_gauss` (51 bins) Dual Privileged Critic, `use_physics_skip=True` (`64d`), `use_aux_survival_head=True`, `use_p_win_head=True`, **`285-key state_dict`** (sorted-key SHA `13dca1c77550fbe0897a534cd088d556558a53e5f60b4adb5900ffffcd517475`).

| 체크포인트 / 릴리즈 | 역할 | 15-Deck `GOLD_BENCH_` | Unseen `GOLD_HOLDOUT_` | Red Gold-500 | White-100 | `clsE90` / `rf` | 비고 |
|:---|:---|---:|---:|---:|---:|:---:|:---|
| `model-v43-best-gold` (`v43_p3_psp_seg1`) | Red 전용 플래그십 (영구 보존) | — | — | **28.6%** | **91.0%** | `18` / `0` | `L0..L3 E90=[22,25,22,11]`, `clsR=0.6160`, `val_ece=0.2075` |
| `w5_b_ann_seg4` | 현행 작업 보호 부모 | 26.47% | — | **29.0%** | **91.0%** | `24` / `0` | Wave 5 Pareto-dominant, 15덱 자율 RL 기준 부모 |
| **`model-auto40h-w8-red28p-all15-27p`** (`w8_a_gae_seg3`) | **최초 자율 15덱 GitHub Release** | **26.67%** (400/1500) | **25.47%** (382/1500, Ante 5.52) | 27.6% | 89.0% | `25` / `0` | Mid-Stake (`Stake 6`) **56.00%** (168/300), 시드 과적합 0, Windows 11 라이브 자동 동기화 검증 완료 |
| Wave 9 Slot A `seg3` (`W9-Ext6-Baseline`) | 현행 15덱 최고치 | **27.00%** (405/1500) | — | 26.4% | **91.0%** | `25` / `0` | `Weak3: b_black 11%, b_plasma 11%, b_green 20%` (`min/med/max 11/26/48%`) |

- **Wave 8~9 15덱 포렌식 진단 (1,500판 전수 감사)**:
  - **전술(`SubsetScorer`) 준완성**: `blind_clear_miss_rate 1.63%~5.72%` (`b_black 1.63%`, `b_plasma 3.38%`, `b_red 4.04%`, `b_blue 5.72%`), `mean_score_ratio 0.91~0.945`.
  - **핵심 패배 원인 (매크로 출혈)**: `missed_oneshot_total = 7,001 / 18,747 (37.3%)` (`Discard 5,481`, `Sell 309`, `Subset 423`), **`HL1_FATAL = 677`** (Wave 9 `761`로 악화), `combat_sell_joker_count = 876`, `near_loss_rate 40.6%~47.7%`.
  - **약체 덱 구조적 원인**: `b_black`은 Ante 1~3 조기 사망 `72%` (`66/92`, `p50=2`), `b_plasma`는 Ante 4~7 사망 (`57/86`, The Needle/The Wall/The Eye) 및 비관적 Critic (`val_pwin_mean_pred 0.152` vs `target 0.273`, `val_ece_pwin = 0.1278`).
  - **정보경로 병목 A**: 정책 경로가 매크로/스킵 피처를 충분히 읽지 못함 (`pol_combat skip_l2_ratio = 0.1391~0.1398` vs `val_combat = 0.4649~0.4651`, `counterfactual_tv = 0.0074~0.0107`).
  - **정보경로 병목 B**: `Layer 3` 및 `query_readout` 표현 붕괴 (`layer_e90[3] = 9~11`, `query_readout_e90 = 9~10.73` vs `mean_pool_e90 = 33~39`, `b_plasma blind_shop_cos = 0.8701`).
- **확인된 막다른 길 (Forbidden List — 재시도 금지)**:
  - 단일 `b_red` S&P (`cd=1`), 단일 `b_red` moving-anchor L2-Init, `VICReg 0.005 + SP cd=2` (`p=0.0135` 하락), 약체 덱 과가중(`RedWeakCurric`, `b_black 6%`), `W4 seg3` 위 고정 `LR 3e-6` (`24.13%`), `Parent-KL 0.01` (`25.47%`), `DetachValTrunk` (`24.47%`), 노이즈 Critic 기반 전투 단기 PIMC (`--live-overlap-pimc` 기본 OFF).
- **알려진 기술 부채 (40h 자율 루프 종료 후 즉시 처리)**:
  - `native_collector.py:1493` `ValueError: pointer card target count 0 outside 1..=1` 엣지 케이스 수정 (`env.step_batch_pointer_full_zero_copy`).
  - `d6fa829` 기준 Windows `_native.pyd` GitHub Actions (`release-native.yml`) 빌드 및 배포.

### 9.2 70%+ 돌파를 위한 차세대 3대 핵심 축 (Post-AlphaGo 3 Pillars)
과거 `v30` 일회성 오프라인 증류 실패와 단기 전투 PIMC의 한계를 넘어, 현대 최정상 게임 AI의 3대 패러다임을 순수 RL 철학에 맞게 Balatro에 통합한다.

1. **Pillar 1 — KataGo 스타일: 순수 승패 보상 + 대규모 학습 전용 보조 타깃 (Auxiliary Targets) + 표현력 해방**
   - **원리**: 추론 휴리스틱과 임의 보상 쉐이핑 없이 순수 승패(+1/0) 보상만 유지하되, 학습 시에만 붙고 추론 시 오버헤드가 0인 다중 지평 보조 예측 헤드(Detached Training-Only Auxiliary Heads)로 신용 할당과 표현력을 극대화한다.
   - **확장 대상**: Wave 7 `aux_econ_head` (`boss_pass`, `economy_gain`, `score_lethal`, 285-key 불변, 15D `26.73%`)에서 확인된 순수 RL 이득을 확장해 아래 다중 타깃군을 구축한다.
     - 향후 1~3 Ante 생존 확률 및 보스 블라인드 통과/카운터플레이 확률
     - 향후 2~3라운드 골드 및 이자 임계치($25) 도달/경제 성장 예측
     - 현재 조커 빌드의 최종 승리 족보 분포 및 스케일링 잠재력 예측
     - 현재 핸드/덱 구성 기준 원샷 킬각 및 생존 위험도(HL1) 예측
   - **표현력 해방 후 스케일업**: 병목 A(`pol_combat skip_l2`)와 병목 B(`Layer 3 / query_readout` 붕괴)를 먼저 해소하고, `polE90 >= 30` 및 `clsR >= 0.70` 게이트 통과 시에만 백본 용량을 `4L d=256 -> 6L d=384~512`로 확장한다.

2. **Pillar 2 — ReBeL / Student of Games 스타일: 불완전 정보 신념 기반 매크로 가치 탐색 (Belief-Aware Macro Value Search)**
   - **원리**: 숨겨진 덱 순서를 미리 고정해 최적 수를 찾는 기존 PIMC의 "신탁 착시(Oracle Illusion / Strategy Fusion)"와 미보정 Critic 노이즈 문제를 근본적으로 폐기한다.
   - **선행 조건**: 15개 전 덱 `p_win` / Critic 보정 완료 (`val_ece_pwin < 0.03`, `b_plasma` 등 특정 덱 비관 편향 제거).
   - **구현 방향**: `0.39ms` 초고속 Rust 시뮬레이터(`jackdaw-core`) 위에서 공개 정보 기반 신념 상태(Belief State)와 독립 재샘플링을 유지한 채, 이미 95%+ 준완성된 전투 미세 카드 선택(`SubsetScorer`)이 아니라 상점 구매/판매/리롤, 부스터 팩, 스킵, 이자 보존, 조커 교체, 보스 카운터플레이 등 **1~3 Ante 지평의 고레버리지 매크로 분기점**에 집중하는 가치 기반 탐색 교사(Macro Search Teacher)를 구축한다.

3. **Pillar 3 — Searchless Chess (DeepMind 2024) / MuZero Reanalyze 스타일: 탐색 교사 자가 증류 (Self-Distillation) 플라이휠**
   - **원리**: `v30`의 일회성 정적 오프라인 증류와 달리, 최신 순수 정책망이 수집한 리플레이를 Rust Belief-Aware Macro Search 교사가 오프라인/백그라운드에서 계속 재분석(Reanalyze)해 개선된 매크로 정책 분포(`pi_search`)와 보정 가치 타깃(`v_search`)을 생성한다.
   - **플라이휠 구조**:
     1) 현행 순수 정책망이 자가 대전 리플레이를 수집한다.
     2) 백그라운드 Rust Belief-Aware Macro Search 교사가 핵심 매크로 분기점을 재분석해 `(pi_search, v_search)`를 산출한다.
     3) 순수 정책 Transformer가 `KL(pi_search || pi_theta)` + 가치 회귀 + KataGo 보조 타깃으로 반복 자가 증류 학습을 수행한다.
     4) 강해진 정책망이 다음 세대 탐색의 Prior/Value를 끌어올리는 자기 강화 루프를 반복한다.
   - **실전 효과**: Windows Steam Balatro 라이브 플레이는 **탐색 0회, 휴리스틱 0%, `~25ms` 초저지연**을 유지하면서도 다중 Ante 매크로 계획 능력을 그대로 구사한다.

### 9.3 차세대 4단계 실행 마일스톤 및 정량 Exit Gates (Phase A → Phase D)

| Phase | 핵심 작업 | 진입 조건 | 정량 Exit Gate |
|:---|:---|:---|:---|
| **Phase A (진행 중, 40h 자율 RL 루프, Wave 10~12+)** | Wave 10 병목 A/B 검증(`W10-MacroGateLR10` vs `W10-QueryReadoutCov005`), 유효 순수 RL 패치 조합(`macro_gate_lr_mult`, `query_readout_cov`, `aux_econ_head`, `gae_lambda_macro 0.99`), 루프 종료 후 `native_collector.py:1493` 수정 및 `d6fa829` Windows `_native.pyd` 배포 | 현재 진행 중 (`w5_b_ann_seg4` 기반, `285-key` 불변) | 15D `GOLD_BENCH_` **28.7%~32%+**, `rf=0`, 병목 A 또는 B 실측 개선 확인 |
| **Phase B (KataGo 다중 보조 타깃 확장 & 전 덱 Critic 보정)** | 다중 지평 학습 전용 보조 타깃 전면 도입, 순수 RL만으로 `HL1_FATAL` 및 `missed_oneshot` 출혈 축소, 15개 전 덱 `p_win` 보정 (`b_plasma` 비관 편향 해소) | Phase A 완료 및 병목 A/B 해소 패치 `main` 통합 | 15D `GOLD_BENCH_` **35%~45%**, `val_ece_pwin < 0.05`, `polE90 >= 30`, `b_black/b_plasma >= 25%` |
| **Phase C (백본 스케일업 `6L d=384~512`)** | 버전 관리된 v2 체크포인트 스키마 도입, `6L d=384~512` 용량 확장, MPS/멀티-GPU 처리량 검증 및 15개 전 덱/Mid-Stake 회귀 확인 | **`polE90 >= 30` AND `clsR >= 0.70`** 게이트 통과 필수 | 15D `GOLD_BENCH_` **45%~55%**, `val_ece_pwin < 0.03`, unseen `GOLD_HOLDOUT_` 격차 `<= 2%p` |
| **Phase D (Belief-Aware Macro Search 교사 + Searchless 자가 증류 플라이휠)** | `0.39ms` Rust 불완전 정보 매크로 탐색 교사 구축, MuZero Reanalyze 비동기 자가 증류 플라이휠 가동, 탐색 0회/휴리스틱 0% `~25ms` 실전 배포 | Phase C 완료 및 전 덱 `val_ece_pwin < 0.03` 확보 | unseen `GOLD_HOLDOUT_` (1,500+판) **55%~70%+**, Windows 라이브 Steam Balatro 프로 수준 검증 |

### 9.4 평가 및 릴리즈 운영 표준 (Wave 10+ 고정 규격)
- **평가 병렬화 표준**: 14-워커 flat `(checkpoint, deck)` CPU 평가 풀 (`OMP/MKL/OPENBLAS/VECLIB/NUMEXPR/RAYON_NUM_THREADS=2`, `--n-threads 2 --torch-threads 2`)로 15덱 평가 시간을 ~2배, Holdout 평가를 ~7배 단축한다.
- **필수 진단 텔레메트리**: 15개 전 덱 `Weak3/Top3/min-median-max`, `pol_combat/val_combat skip_l2_ratio`, `counterfactual_tv`, `query_readout_e90`, `layer_e90[0..3]`, `missed_oneshot`, `HL1_FATAL`, `clsE90` 건강 범위(`19~35`).
- **릴리즈 전 필수 게이트**: 15-Deck `GOLD_BENCH_` + unseen `GOLD_HOLDOUT_` (1,500판) + Mid-Stake (`Stake 6`, 300판) + CPU strict EMA 로드(`determinism diff 0.0`) + 개인 경로 grep 0건 + `model-v43-best-gold` 영구 보존.

## 10. Architecture & Audit Reports Index
- [ACADEMIC\_RIGOR\_AND\_DESIGN\_AUDIT.md](https://www.google.com/search?q=docs%2Farchitecture%2FACADEMIC_RIGOR_AND_DESIGN_AUDIT.md) — 학술 정합성 및 설계 감사
- [HARDWARE\_UTILIZATION\_PROFILE.md](https://www.google.com/search?q=docs%2Farchitecture%2FHARDWARE_UTILIZATION_PROFILE.md) — 하드웨어 활용률 프로파일 및 순수 시스템 최적화 후보
- [LATENCY\_SLA\_4TIER\_AUDIT.md](https://www.google.com/search?q=docs%2Farchitecture%2FLATENCY_SLA_4TIER_AUDIT.md) — 4계층 지연 SLA 감사 및 additive 스키마 설계 (Phase A·B 완료, `c8bbdf7`)
- [LIVE\_BRIDGE\_DECOUPLING\_AUDIT.md](https://www.google.com/search?q=docs%2Farchitecture%2FLIVE_BRIDGE_DECOUPLING_AUDIT.md) — 라이브 브릿지 디커플링 및 Standalone 배포 감사 (S2→S3→S4)
- [MATH\_AND\_LIBRARY\_AUDIT.md](https://www.google.com/search?q=docs%2Farchitecture%2FMATH_AND_LIBRARY_AUDIT.md) — 수식 정합성 및 라이브러리/동기화 감사
- [MODEL\_AND\_TRAINING\_DEEP\_DIVE.md](https://www.google.com/search?q=docs%2Farchitecture%2FMODEL_AND_TRAINING_DEEP_DIVE.md) — 모델·학습 파이프라인 심층 분석
- [RUST\_OPTIMIZATION\_AND\_INTEGRITY\_AUDIT.md](https://www.google.com/search?q=docs%2Farchitecture%2FRUST_OPTIMIZATION_AND_INTEGRITY_AUDIT.md) — Rust 0-ULP 최적화·무결성·Sim-to-Live 드리프트·F5 절단 감사
- [TELEMETRY\_INTEGRITY\_AUDIT.md](https://www.google.com/search?q=docs%2Farchitecture%2FTELEMETRY_INTEGRITY_AUDIT.md) — 텔레메트리 무결성 감사 및 `<1s` 검증기 스펙
