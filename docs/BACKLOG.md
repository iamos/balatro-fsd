# Balatro FSD Backlog Tracker

> **우선순위 원칙 (4-axis)**: `1) 관측·엔진 정확성 -> 2) 실험 반복 속도 -> 3) 추론 시간 레버리지 -> 4) 15 Decks x 8 Stakes 확장`

차기·장기 과제와 발견된 백로그를 추적한다. `MASTER_PLAN.md`는 현재 마일스톤·전략의 단일 소스로 유지하고, 비대화하지 않도록 이 문서에 상태를 기록한다.

## 규칙

- **상태 마커**: `[ ]` 대기 · `[~]` 진행 중 · `[x]` 완료 (+ commit hash)
- **빌드 유형**: `Python-only` (Rust 재빌드 불필요) · `Rust-rebuild` (`_native.abi3.so` 재빌드 및 bit-exact 검증 필요)
- **파일 영역**: `pipeline` · `live` · `train-review` · `test` · `core-infer`
- **선행 조건**: `after: ...` (선행 항목 완료 후 착수)
- **갱신 규칙**: main 머지 완료 시 해당 항목을 `[x]`로 바꾸고 커밋 해시를 기록한다.

## 차기 실행 큐 (우선순위 순)

1. **학습 기반 복구 (최우선)**:
   - `[x]` Readout Collapse 수정 (`feat/readout-collapse-fix` merged: `f4114fd`)
   - `[~]` 무결성 강화 (`fix/integrity-hardening`, `61d546f`, QA in flight — 2회 Read-Only 전수 감사 기반 Python-only 무결성 수정 5건)
   - `[ ]` `v40` 정량 진단 기반 `v41` 학습 기반 개선 (`MACRO_MISS` Discard-over-Lethal, Normal-Joker `cSell`, `p_win_calib_head` FDR base-rate bias, `near_loss`/`reroll_boss` — 상세는 Wave 3.8)
2. **Wave 2 / CI 오라클 마무리**: `chore/remove-legacy-plr-pingpong` (merged: `2e12695`), `compare_checkpoints` 공식 500판 승격 기준 감사 완료, `.github/workflows/ci.yml` `luajit-oracles` fast gate 배선 완료 (commit: `9551df1`), `actions/checkout@v6` SHA-256 CI fix (`099003d`; merge: `9dc2c59`), `verify_sim2sim_diff.py`
3. **Wave 3.9 라이브 패리티 마무리**: F1/F2/F3/F6/F8/F10 시뮬·인코더 폐쇄 완료; `player_view_adapter.py` P1 라이브 패리티 수정 완료 (`2c3df41`)
4. **Wave 4 확장**: 원클릭 배포·패키징, Tier 2 라이브 PIMC, 15 Decks x 8 Stakes (Win11 양방향 TCP/Lua 버스·HUD/Agent FSM·Steam 프로세스 정리 완료: `2e2257c`)

## Wave 1 — v39a 안정화 (Python-only)

- [x] [Python-only | pipeline] P0-1/P0-4/P1-1~P1-7 파이프라인 연결·프리셋·감사 수정 (merged: 9467bb2, feature: 23058fe)
- [x] [Python-only | live] P0-2/P0-3/P1-8 라이브 카드 타깃·physics_summary·10조커/4소모품·상점 3회 리롤 가드 (phases: 64fd1ed, 4d59f05, 2535c13, a8cd330, f621174; merge: cd1e48d)
- [x] [Python-only | live] screenwipe 전환 크래시 방어 (phase-3: 2535c13; merge: cd1e48d)
- [x] [Python-only | live] 런 종료 후 DISCONNECTED 방지 및 직전 deck+stake 안전 자동 반복 (auto-repeat last run, Pause/Auto OFF heartbeat 유지, manual new-run cancel, start failure bounded backoff) (phase-5: f621174; merge: cd1e48d)
- [x] [Python-only | train] v39a Seg 3..12 확장 학습 및 v38h_seg7 대비 compare_checkpoints --promotion-gate 평가 (Seg 3..8 완료: Seg 8 converged_stop, Seg 9..12 미실행; BEST Seg 4 `entity_token_v39a_seg4.pt`, Gold-500 39.2%, mean Ante 5.542, White-100 92.0%; promotion-gate: REJECT vs v38h_seg7; GitHub Release v39a-seg4 배포 완료 — tag: `v39a-seg4`, origin/main: `ad57684`) (after: Wave 1 파이프라인 머지 및 재스모크 PASS)

## Wave 2 — Python 정리·최적화 및 검증망 (Python-only, after: v39a)

- [x] [Python-only | train-review] Zero-Trust artifact loader 경계 fail-fast 검증 (B3-01~B3-15) (commit: 321ba04; merge: bab7868)
- [x] [Python-only | train-review] 안전 Dead Code #1~#5 (~850줄) 삭제 + Python 핫패스 P1/P2/P3/P7/P9 안전 최적화 (bit-identical 검증) (commit: 3d897f5; merge: d4f2dc7)
- [x] [Python-only | train-review] `chore/remove-legacy-plr-pingpong` 레거시 PLR(#6)·pingpong(#7) 대청소 (별도 워크트리, 테스트 동반 정리) (commit: 3a5c695; merge: 2e12695)
- [x] [Python-only | test] Public-State 1:1 커버리지 + Perturbation/Parity 자동 테스트 구축 (R1 스펙 기반, L1/L2/P/N/H; Wave3 대상 xfail 문서화) (commit: 41082de; merge: 39651d7)
- [x] [Python-only | live] 동적 스케일링 조커 산술 재정렬 + 일시적 UI 오류 재시도 (commit: 81a0d27; merge: 23b11f4)
- [x] [Python-only | live] 라이브 보스 임팩트 stake 스케일링 수정 (fix/live-boss-impact-stake-scaling; commit: bb66401; merge: 8c6a7cf)
- [x] [Python-only | live] 라이브 전 단계 blind view 복원 및 physics parity 수정 (fix/live-blind-view-and-physics-parity; commit: fb9b6ce; merge: 332b750)
- [x] [Python-only | review] ExIt action-agnostic 게이트 + 승리 런 Ante 2~5 상점 피벗 positive mining (R2 스펙 구현 완료; paired-CRN/split-half 16/16 action-agnostic gate default ON, `--positive-mining` Gen1 default OFF — v39c Phase 2에서 ON) (commit: 128cee9; merge: 7beb384)
- [x] [Python-only | train-review] `compare_checkpoints` 공식 500판 승격 기준 감사 완료 — 이미 정합 (`seed_registry.py:36,40-41` `UNSEEN_PROMOTION_MIN_GAMES=500`/`UNSEEN_20000..20499`, `promotion_stats.py:21` `PROMOTION_GATE_MIN_GAMES=500`, `promotion_gate.py:267-318` `sample_size_min_500`+paired McNemar+Wilson 95% CI, `compare_checkpoints.py:153,247-260` `--promotion-gate` 시 `<500` 및 비-`UNSEEN_` 차단; 비승격 빠른 진단 기본값은 `test_compare_checkpoints.py:207` 계약상 `--num-seeds 50`)
- [ ] [Python-only | test] Windows Steam Balatro 리플레이 로그 vs Rust 엔진 점수 Differential 테스트

## Wave 3 — v39b 차기 Rust 빌드 묶음 (Rust-rebuild, after: v39a)

- [x] [Rust-rebuild | core-infer] v39b 단일 Rust PGO 빌드 묶음 통합 스펙 (R3): B4-01~B4-07 FFI zero-trust + H3 physics_summary[50..63] + R1~R7 bit-exact 최적화 + 상점 3회 리롤 인위적 상한 해제(64 safety bound) + PGO/SHA (commits: 57580cc, 7024e64, 12c2daf; merge: 6fe2c2a; PGO native: `d390b959aa7b2b6f691924412038e4d77f0d3b65f6ec6feea9f20a9b5d054690`, 3,976,128 bytes; GitHub Release v39b 미배포 — user approval pending)
- [x] [Rust-rebuild | core-infer] B4-01 NativeClosedLoopRollout.write_obs 출력 버퍼 overlap/aliasing UB 검사 (최우선) (commit: 57580cc; merge: 6fe2c2a)
- [x] [Rust-rebuild | core-infer] B4-02 action index domain PyValueError (commit: 57580cc; merge: 6fe2c2a)
- [x] [Rust-rebuild | core-infer] B4-03 p_win finite/[0,1] 검증 (commit: 57580cc; merge: 6fe2c2a)
- [x] [Rust-rebuild | core-infer] B4-04 pool capacity 상한 검증 (commit: 57580cc; merge: 6fe2c2a)
- [x] [Rust-rebuild | core-infer] B4-05 budget_ms/stride checked 검증 (commit: 57580cc; merge: 6fe2c2a)
- [x] [Rust-rebuild | core-infer] B4-06 buf span checked-add (commit: 57580cc; merge: 6fe2c2a)
- [x] [Rust-rebuild | core-infer] B4-07 json_api schema/range 정책 (commit: 57580cc; merge: 6fe2c2a)
- [x] [Rust-rebuild | core-infer] H3 인코더 보강 (physics_summary reserved_50..63 14슬롯 + v1/v2 versioning + v1->v2 warm-start skip-head zero-out) (commits: 57580cc, 7024e64; merge: 6fe2c2a)
- [x] [Rust-rebuild | core-infer] R1~R7 bit-exact 안전 최적화 (PhysicsProbeCache::reset_from_base, encode_entity_tokens_into, DiscardScratch 재사용, scratch/free-slot/zero-alloc/borrowed slices 등) (commit: 57580cc; merge: 6fe2c2a)
- [x] [Rust-rebuild | core-infer + live] 상점 3회 리롤 인위적 상한 해제 (Rust 엔진·Windows 라이브 동시 해제, 공용 64 safety bound 유지) (commit: 12c2daf; merge: 6fe2c2a)
- [x] [Python-only | review] B1 SellJoker 전용 필터를 action-agnostic 통계/paired-rollout 게이트로 교체 (R2 스펙 기반, 0-heuristic 완전 복귀) (commit: 128cee9; merge: 7beb384)

## Wave 3.5 — 엔진 자립 & 진실 검증 (Phase 3, after: v39b)

- [x] [Full-stack | core-infer] `chore/vendor-jackdaw-balatro`: jackdaw-balatro 내부 vendor 이관(`vendor/jackdaw-balatro` 고정 커밋 스냅샷, upstream 바이트 불변) + 외부 sibling 경로 의존 0 + path dependency/governance 전환 (vendor import commit: `718dba5`; path/governance/scripts/tests commit: `d2e9ef8`; merge: a2f5610)
- [x] [Rust-rebuild | core-infer] PublicView `from_player_view` 공통 reseed/hydration API + FDR hidden-state 누수 봉합 + opt-in `RecentAnteRing = PublicSnapshotRing<3>` 프리미티브 (WT-E1; commits: `90b15c9`, `d21f507`, `42cfbf2`; merge: 2035d51; FDR restore 실패 fail-safe 폴백 포함)
- [x] [Full-stack | test] 동결 LuaJIT 오라클(150조커/28보스/2,260핸드) 검증 게이트 + CI 워크플로우 배선 완료: `scripts/verify_luajit_oracles.py --mode fast|full` + `crates/balatro-core/tests/luajit_oracles.rs` (commit: `d21f507`; merge: `2035d51`; pinned SHA-256 manifest 15종, fast ~2.1s/full ~55s) + `.github/workflows/ci.yml` `luajit-oracles` job 배선 (commit: `9551df1`; `ubuntu-latest` + Rust + Python 3.14 + `cargo fetch --locked`, 외부 `luajit` 바이너리 불필요) + `actions/checkout@v6` SHA-256 CI fix (`099003d`; merge: `9dc2c59`)
- [x] [Rust-rebuild | core-infer] Step 2-1 5-way 통합(cleanup/vendor/WT-E1/WT-A/WT-D) + 단일 PGO 빌드·전수 게이트: merges `2e12695`, `a2f5610`, `2035d51`, `4872044`, `332b750`; native SHA `07ead279094487c76a4714ff87f17aff59cc900acd65995dfbdcc894156a5279` (4,310,752 bytes); bit-exact 20/20, solver signoff PASS, R1/R2 PASS, H3/parity 83 tests OK, Python full suite 677 OK (skipped=1)
- [ ] [Full-stack | test] TOP 10 엣지 Sim-to-Sim/Real 차분 검증 스크립트 `verify_sim2sim_diff.py` (Phase 4 확정: full PlayerView snapshot 기반 자동 차분 검증) — 차기 실행 큐 2순위

## Wave 3.8 — v39c Teacher Signal Phase 2 (Python-only, after: v39b)

- [x] [Python-only | review] v39b Seg1..9 학습 완료: Seg9 `converged_stop`, BEST `entity_token_v39b_seg5.pt` (Gold-500 39.8%, mean Ante 5.610, White-100 94.0%); Unseen-500 `186/500 = 37.2%` vs `v39a_seg4` 38.0% (Δ-0.80pp), promotion-gate REJECT (dignity FAIL 3 / growth·aux WARN); GitHub Release v39b 미배포
- [x] [Python-only | review] v39c exit review window hardening + `RerollBoss` 포함 (feat/v39c-exit-hardening-reroll-boss; commit: `bc84723`; merge: 4872044)
- [x] [Full-stack | core-infer] v39c 사전 게이트 차단 P1 수정: GRVC sub-window validator 정합화 + positive_mining final cluster pruning (commit: `f0f1a1c`; merge: d6ab669; origin/main: 9a1813e)
- [x] [Python-only | review] v39c 사전 게이트 재검증 PASS: GRVC 1600/400 gap 0.019684, audit PASS (accepted 383/11,800, combat_panic_sell 30, noncombat induced 0.0%, guard override 0.0%); positive_mining 최종 0행(미달 4클러스터 8행 prune) — 현 audit PASS dataset으로 v39c 본 학습 진행
- [~] [Python-only | review] v39c Seg1..12 학습 detached 실행 중 (베이스라인 v39a_seg4, `EXIT_TRAIN_18000..19999`, 재사용 GRVC 1600/400 + audit PASS exit dataset, default pwin replay pending 512, dignity-aware BEST guard ON) + 완료 후 Unseen-500 비교 (Release 자동 업로드 금지; WT-Z 계약 테스트 스위트는 워크트리 QA PASS·v39c 종료 후 머지 대기)
- [ ] [Python-only | review] v39d: positive_mining 선정량/클러스터 커버리지 확장 (audit min visit 3 / seed support 3 유지; v39c는 clean audit PASS dataset·positive 0행으로 본 학습 진행, v39d는 별도 실험)
- [x] [Python-only | train-review] Readout Collapse 수정 (`feat/readout-collapse-fix`, merged: `f4114fd`)
- [~] [Python-only | train-review] 무결성 강화 (`fix/integrity-hardening`, commit: `61d546f`, QA in flight — 2회 Read-Only 전수 감사 기반 Python-only 무결성 수정 5건)
- [ ] [Python-only | train-review] **`v40` 정량 진단 기반 `v41` 학습 기반 개선** (Read-Only 감사 완료 — 차기 실행 큐 최우선):
  - **P0 — `MACRO_MISS` Discard-over-Lethal**: `macro_miss_share` `94.28%–95.63%` (`Discard` 단독 `76.1%–78.6%` of `mTot`; `seg6->seg9` 동안 `subset` 미스는 `5.7% -> 4.4%` 개선된 반면 `Discard`는 `30.09% -> 32.51% -> 34.51%` 악화). `hands_left == 1` lethal 1-shot 가능 상황에서도 Discard **`29.3%–30.9%`** 선택 (`hl1_fatal` = `403–515`, 0점 버림 낭비 `40.5%`). Subtask: `[x]` `missed_oneshot_audit` eval JSON에 `by_ante`/`by_hands_left`/`by_blind_type`/`macro_other_breakdown` 분해 추가 완료 (feature: `a95282d`; merge: `9fcebc9`; `eval_breakdowns.py` + `eval_token_transformer.py`); `[ ]` dominance invariance를 깨지 않는 `v41` macro/lethal credit assignment 실험.
  - **P0 — Normal-Joker Combat Selling (`cSell`)**: `47.6% -> 55.6% -> 56.6%` (`seg6->seg8->seg9`) 상승. Verdant Leaf 아님(`0–3`건, `<0.5%`), 빈곤 패닉 매각 아님(중앙값 `$15–$16`, `60%–66%`가 `hl > 1`): **`65.1%–68.9%`가 스티커 없는 일반 조커**(`eternal=0`). `seg6->seg8` Gold 하락(`27.0%->22.4%`)이 Ante 6+ `cSell` 급증, `joker_count_drop` 피크 `0.570`(패배 런 `32.2%`), `final_hand_effort_retained < 0.5` 급증(`9.30% -> 13.17%`)과 정렬됨. Subtask: `[x]` `inspect_postmortem.py` blind-entry 기준 비-Verdant Leaf 일반 조커 `combat_sell_attribution` + joint effort 요약 추가 완료 (feature: `a95282d`; merge: `9fcebc9`); `[ ]` `dignity_guard` 체크포인트 선택 차단 평가.
  - **P1 — `p_win_calib_head` FDR Base-Rate Bias**: `seg6` `val_ece_pwin=0.0872`는 캘리브레이션 붕괴가 **아님** — 전 9개 세그먼트에서 game-weighted `val_ece_pwin_g <= 0.0382`. Step-weighted `val_ece_pwin`은 `evalW%`(`seg5..9`)와 `r=+0.9540` 상관 (`fdr_mix_ratio=0.25`가 실패한 Ante 2–5 시드를 리플레이해 `fdrW% ~12.5%–16.0%`로 낮추며 base-rate lag + step-weighting 증폭 유발; Brier 상승의 ~87%를 `p(1-p)`가 설명). Subtask: `[x]` eval JSON에 `pwin_reliability_bins`/`mean_p_win` 추가 완료 (feature: `a95282d`; merge: `9fcebc9`); `[ ]` 게이팅 시 `val_ece_pwin_g` 우선 사용 및 FDR 리플레이 마스킹 실험.
  - **P2 — `near_loss` & Unused `reroll_boss`**: 패배의 `41.2%–43.2%`가 `score_ratio` `[0.8, 1.0)`에서 종료; 패배 런에서 `reroll_boss` 가능 시(`seg6/8` `15–18`건, `seg9` `7`건) **`60%–86%`** 미사용(사용률 `2.2%–3.8%`). Subtask: `[x]` `inspect_postmortem.py` `reroll_boss_audit` 요약 추가 완료 (feature: `a95282d`; merge: `9fcebc9`; `postmortem_v1` 미기록 시 `availability_unknown_runs` 명시); `[ ]` `GOLD_BENCH` 실측 감사 실행.

## Wave 3.9 — Engine↔Model Zero-Drop 감사 (Full-stack)

- [x] [Full-stack | core-infer] Zero-Drop P1 F1(Idol/Mail-In/Ancient/Castle face-up gate) 시뮬/추출기 수정 완료 (commit: `64543e8`)
- [x] [Full-stack | core-infer] Zero-Drop P1 F2/F3/F8(`v10_zero_drop`: joker public ability fields, pack joker functional stats, Orbital Tag `orbital_hand` + RerollBoss obs alignment) 시뮬·인코더 폐쇄 완료 (commits: `4698f02`, `260d46e`; merge: `ab963c5`)
- [x] [Full-stack | core-infer] Zero-Drop P2 F6/F10(`v11_zero_drop_p2`: round/usage 7 scalars + `last_tarot_planet` 34 one-hot, `GLOBAL=252`) 및 P2 allowlist closure 완료 (commit: `ee8711b`; merge: `2365704`)
- [x] [Python-only | live] P1 라이브 `player_view_adapter.py` zero-drop parity 수정: F2 26개 flat ability 필드(shop/pack 포함, face-down strictly zeroed), F8 `orbital_hand_small`/`big` (`tag_orbital` gate), F6 7개 round/usage 카운터, `game.shop_free` (Lua `G.GAME.shop_free` export + optional adapter read), defaults 갱신 (commit: `2c3df41`)
- [x] [Full-stack | test] WT-Z 계약 테스트 스위트 (`docs/ZERO_DROP_CONTRACT_NOTES.md`, commit: `2a189e7`)

## Wave 4 — 중장기 확장 (after: v39b)

- [x] [Full-stack | live] Win11 양방향 TCP/Lua 버스(`_G.BALATRO_FSD_BUS` SPSC ring, duplex TCP pump), deadlock-free HUD/Agent FSM, Steam 잔존 프로세스/데드 소켓 정리 통합 완료 (commits: `c0d3d4e`, `9d18690`, `6fbc23a`, `60e9503`; merge: `2e2257c`)
- [ ] [Python-only | live] Tier 2 라이브 PIMC 탐색 (4배속 애니메이션 이내 150~400ms 선택적 롤아웃, 상태 복원 정합성 검증 선행 — PublicView reseed + `RecentAnteRing<3>` 프리미티브 완료: 2035d51) — 차기 실행 큐 4순위
- [ ] [Full-stack | live] Phase 4 라이브 데이터 경로·통신 아키텍처(확정): BalatroBot v1.5.2 fork 금지·버전 pinned 유지(RPC/기본 UI 제어 위임); 공개 상태(PlayerView) 100%를 자체 초경량 Lua Companion Exporter로 Lua `G` 테이블에서 직접 export(Phase 4 설계 기준선); HTTP polling → persistent localhost TCP NDJSON(event-driven push; fallback: atomic JSON file)을 Phase 4 기본 후보로 채택; full PlayerView snapshot 기반 `verify_sim2sim_diff.py` 자동화
- [ ] [Python-only | live] 외부 사용자 원클릭 배포·패키징(확정): 전체 repo를 `%AppData%/Balatro/Mods/`에 clone 금지 — 임의 경로 clone + 원클릭 런처가 `mods/BalatroFSD*`만 자동 설치·버전 체크; GitHub Release에 `.pt` + prebuilt Windows `_native.pyd`(PyO3 abi3, `target-cpu=native` 금지, baseline x86-64) + `SHA256SUMS.txt` 동봉; release tag 기반 GitHub Actions(`windows-latest`) 자동 빌드; BalatroBot v1.5.2 호환을 위해 현재 pinned Steamodded(smods)+Lovely 버전 유지
- [x] [Python-only | review] 승리 런 Ante 2~5 상점 피벗 positive mining (Stage 2B 구현 완료: 128cee9; merge: 7beb384; 공식 ON 및 2세대 검증은 Wave 3.8 v39c)
- [x] [Full-stack] 15 Decks x 8 Stakes 사전 격차 감사 (Read-Only 감사 완료: `P0: 3 | P1: 5 | P2: 3`; 단일 덱 15종 실행, `v9/v11` deck one-hot + 6개 룰 스칼라, Plasma 스코어링, Erratic >4-rank discard 수식은 이미 배선됨)
  - [ ] [Python-only | eval/pipeline] `src/balatro_fsd/eval/checkpoint_compare.py:155`의 하드코딩 `b_red` 제거(`NativeEvalArena`에 `deck` 파라미터 노출) 및 `scripts/run_v38_pipeline.py:766` (`"--deck", "b_red"`) 하드코딩 제거
  - [x] [Python-only | live/strategy] `src/balatro_fsd/strategy/combat_physics.py` Sim-to-Live 잔존 버그 및 패리티 보완 완료: Foil/Holo/Polychrome 이중 적용 제거(`_split_joker_edition_stats`), Lucky 기대값(`j_oops` 대응), Retrigger 6종(`j_sock_and_buskin`/`j_hack`/`j_dusk`/`j_selzer`/`j_hanging_chad`/`j_mime`), Blueprint/Brainstorm 복사(사이클 가드·대상 에디션 미복사), Plasma 대소문자 정합 확인, `vocab.rs` 72키 일치 테스트 (feature: `a3b0cc2`; merge: `4ecd57a`; `test_combat_physics_parity` 18/18 OK, `test_sim2live_python_fix` OK)
  - [x] [Python-only + Rust-test | test] 기존 테스트 2건 정리 완료: `test_live_loop_pacing_transitions` `--max-steps 1->2` (`action_barrier` 재폴링 계약 정합화) + `closed_loop_pool::tests` 전역 `AtomicBool`/뮤텍스 제거 및 `#[cfg(test)]` 인스턴스 필드(`panic_next_step`/`panic_next_init`) 격리 (feature: `6e8f603`; merge: `3f598ee`; 13/13 OK, `closed_loop_pool` `--test-threads=8` 5/5 연속 OK, `clippy --tests -D warnings` exit 0)
  - [ ] [Rust-rebuild | core-infer] `crates/balatro-infer/src/hybrid_env/{single.rs,vec_pool.rs}`에 `stake_mixture`와 대칭인 `deck_mixture: Vec<(CenterId, f64)>` 추가 (+ Python `ppo_trainer`/`shared_ring`/`native_collector`/`cli_presets` 배선) — 단일 체크포인트 15-deck × 8-stake 학습 해제
  - [ ] [Rust-rebuild | core-infer] Painted `hand > 16` (`types.rs`/`combat.rs`/`discard_subsets.rs` `u16` subset bitmasks), Black+Neg `jokers > 10`, Magic/Perkeo `consumables > 4` (`pointer.rs`/`token_encoder.rs`/`card_targets.py` `GROUP_MAX_SLOTS`) overflow 텔레메트리/assert 추가
  - [ ] [Python-only | live] (선택) Erratic fallback deck summary (`balatrobot_adapter.py:3021-3043`) 및 라이브 `joker_limit`/`hand_size` sanity 테스트
- [ ] [Full-stack] 15 Decks x 8 Stakes 전체 확장 — 차기 실행 큐 4순위

## Wave 4.5 — Cyber Aquarium & Endless Ante 12+ Showcase (after: Wave 4)

- [ ] [Python-only | train] **Endless Ante 12+ 2-Tier Lexicographic Fine-Tuning**: pure Ante 8 baseline 체크포인트를 보존한 별도 쇼케이스 파인튜닝(`stop_on_win=False`, `max_ante=12~14`). 고배율 시너지 빌드(retriggers, Blueprint/Brainstorm, Red Seal Glass/Steel) 유도.
- [ ] [Full-stack | live] **HUD Spectator / Pivot Highlight Overlay**: 0ms Lua 인메모리 버스(`_G.BALATRO_FSD_BUS`) 위에서 고레버리지 순간만 강조(`+10%p P(Win)` pivot 배지, peak hand 추정치, diegetic Top-1 오버레이).
- [ ] [Python-only | live] **`--aquarium-mode`**: 15-deck 모델 준비 후 Endless Ante 12+ 자동 실행 및 다중 덱 로테이션 지원.

## V42 Readout Follow-Up (Conditional)

> Triggered only if the V42 Readout A/B pilot finishes with `policy_head_in_e90 < 20` or `blind_shop_cos >= 0.85` (implementation decision deferred until `task-770` `--compare` completes).

- [ ] [Python-only | train] `V42-R1`: **L0–L3 Multi-Layer Multi-Query PMA** (Layer-Fused Set Transformer Pooling):
  - **Background**: existing `use_post_readout_queries` is L3-only and inherits `L3 ffn_delta` collapse (`e90: 15->7`); fusing high-rank `L0–L2` (`e90=22–25`) with `L3` context addresses the root bottleneck.
  - **Recommended design (Layer-Fused PMA)**: apply per-layer `F.layer_norm` to `encoder.layers[0..3]` tokens, combine via learnable `layer-mix` weighted sum into a unified `L0..L3` token sequence, then run Cross-Attention with `K=4–8` learnable readout queries (strict padding/token masks; existing L3-only and `legacy` paths stay 0-ULP non-regressed).

## Next Rust Rebuild Cycle

- [ ] [Rust-rebuild | core-infer] Telemetry `generated` counter for card-generation paths: `consumables used > picks` and `j_blackboard picks > offers` are legitimate card-generation paths (not pick/offer accounting bugs); queue explicit `generated` counters in the next Rust rebuild cycle.
- [ ] [Ops | cleanup] Post-`task-848` orphaned idle `multiprocessing` worker (`1.85 GB` RSS) cleanup reminder before launching the next long training run.
  - **Integration with `V42-R3`**: design query groups / projections so Policy and Value can use separate query groups or decoupled projections when combined with `V42-R3`.
  - **Cost & compatibility target**: opt-in flag, V40/V41 checkpoint load compatibility preserved, added inference latency `+0.2–0.5 ms` (`Arena p95 <= 100 ms` SLA).
  - **Activation triggers**:
    1. `task-770` A/B shows `direct_pool_replace` falls short on `policy_head_in_e90` lift or `GOLD_BENCH` recovery, OR
    2. V42 multi-deck (Tier-1/Tier-2) training plateaus due to Mean+Max pooling signal dilution (start immediately as the next single-variable experiment).
- [ ] [Python-only | train] `V42-R2`: Selective Asymmetric Shrink-and-Perturb (`apply_warmstart_shrink_perturb` in `src/balatro_fsd/training/ppo_trainer.py`, extended with `include_prefixes`):
  - **Whitelist**: Attention (`Wq`, `Wk`, `Wv`, `Wo`), MLP/FFN weights, Policy/Value Readout & Head linear weights.
  - **Blacklist (explicitly excluded)**: LayerNorm (`weight`/`bias`), Positional Embedding, Token Embedding tables, `p_win_calib_head`.
  - **3-tier asymmetric λ** (weight retention ratio via `include_prefixes`):
    - L0–L2 backbone (`encoder.layers.0..2.`): preserve or minimal perturb (`λ = 0.95–1.0`, already healthy at `e90=22–25`).
    - L3 block (`encoder.layers.3.`, especially `ffn_delta` collapse) + Value Readout/Head: stronger perturb (`λ = 0.6–0.8`).
    - Policy Readout/Head: gentle perturb (`λ = 0.85–0.95`, optional `1.0` on warm-start).
  - **Mandatory safety guards (3)**:
    - `critic_warmup_updates >= 2–5` immediately after S&P (protect policy while Value recovers).
    - Partial Adam optimizer state reset for perturbed parameters (especially Value/L3).
    - EMA re-clone guard (prevent stale unperturbed disk EMA from overwriting S&P weights when `reset_online_state=False` and `init_from_ema=False`).
- [ ] [Python-only | train] `V42-R3`: Policy / Value Decoupled Readout (**next top-priority single-variable candidate**):
  - Reuse the already-computed `2048d` multi-layer pooled vector inside `_compute_v41_cls_readout` and split into separate `pol_readout_proj` (feeds `policy_logits`, `pointer_entity_query`, `play_scorer`/`disc_scorer`) and `val_readout_proj` (feeds `value_head*`, `p_win_calib_head`, `aux_survival_head`) — `+524.5K params`, `<0.05 ms` p95 impact.
  - **Synergy boundary with `V42-R2`**: decoupling creates a clean structural boundary so stronger S&P on Value (`λ = 0.6–0.8`) does not propagate backward interference into the Policy readout path.
  - Checkpoint compatibility: mirror `pol_readout_proj` / `val_readout_proj` in `checkpoint.py` allow-list and warm-start clone from `v41_cls_readout_proj`.

## Live Bridge / Standalone Decoupling (S2→S3→S4)

> Read-only 정적 감사: `docs/architecture/LIVE_BRIDGE_DECOUPLING_AUDIT.md`. 기존 RL 학습 문서의 `Step 0~4`와 혼동을 피하기 위해 제안 단계는 `S2`/`S3`/`S4`로 표기한다. 전 구간에서 `vendor/jackdaw-balatro`의 `jackdaw-core`/`jackdaw-data`와 PlayerView/public-reseed/`_native` 개발·학습·검증 의존성은 100% 보존한다. `0.38ms exporter overhead`는 저장소 증빙 미발견이므로 릴리스 전 신규 실측 게이트가 필요하다.

- [ ] [Full-stack | live] **Standalone 유저 배포 마일스톤 (판정 B: S2 Pure Lovely + S3 TCP Action Dispatcher 통합 → S4 추론 경량화/원클릭 런처)** — 설계 근거: [`docs/architecture/LIVE_BRIDGE_DECOUPLING_AUDIT.md`](architecture/LIVE_BRIDGE_DECOUPLING_AUDIT.md) (부록 A `LOVELY-SMODS-FEASIBILITY`; 구현은 V42 본 학습 진입 후 CPU 트랙에서 진행).
- [~] [Full-stack | live] **S2 — 패키지 경계·SMODS/Lovely 격리·dead-weight trim** (코드·테스트 완료, Windows installer/preflight 프로필 분리 잔여):
  - `[x]` `bridge/__init__.py` lazy import + `player_view_adapter.py`의 `balatrobot_adapter` top-level 의존 제거 (feature: `abe163c`; merge: `ee348ec`; `rl_policy.py:17-20` `SHOP_REROLL_CAP`/`apply_shop_reroll_guard` 공용 helper 추출은 후속 잔여).
  - `[x]` `rl_policy.py` `token_online` facade 제거 → `policy_math.py` 직접 import로 `metrics.py`/`rollout_buffer.py` 유입 제거 (feature: `abe163c`; merge: `ee348ec`; `$TORCH_PY` 런타임 테스트 PASS).
  - `[x]` 순수 Lovely용 `lovely.toml` 생성(`mods/BalatroFSD_Exporter/lovely.toml`, `mods/BalatroFSD_HUD/lovely.toml`), `SMODS.current_mod.path` 제거 + `love.filesystem` fallback, 중복 로드 가드(`_G._BALATRO_FSD_*_LOADED`), Exporter 7개 헬퍼 `local` 검증 고정, `BACKLOG-XFAIL-3` 승격, SMODS-free `lupa` 테스트 하네스 `_mod_dir` 정합화 (feature: `abe163c`, fix: `b5f6cc0`; merge: `ee348ec`; 145/145 OK); `[ ]` `install.ps1`/`preflight_win11.py` standalone 프로필 분리 및 실기 Steam Balatro 1.0.1 `main.lua` anchor 검증.
  - `[ ]` `LOVELY_LOADER_DLL` 추상화(`winmm.dll` vs `version.dll` 확인), 공식 릴리스 자동 다운로드(+zip/DLL 이중 SHA-256) 및 `-LovelyZipPath` 옵션, `libraryfolders.vdf` 신/구형 탐지 + 폴더 선택 prompt, 기존 DLL 무음 덮어쓰기 금지(`-ReplaceLovely` 백업), `.balatro_fsd_install_manifest.json` 기반 `uninstall.ps1`.
- [ ] [Full-stack | live] **S3 — 최소 Action Dispatcher 전환**(after: S2; **S2+S3 동시 완료 시 SMODS·BalatroBot 제거 가능**): Exporter read-only 상태 + 기존 loopback TCP(`47830`) 확장 versioned action command/ack/refusal envelope + `ActionBarrierFSM`(normal 0ms/blind 60–80ms/breaker) 유지, canonical action 16종 + `menu`/`start` 재시작 + 타겟팅 커버 (`BalatroFSD_ActionDispatcher.lua` ~700–1,000L, `action_dispatcher.py` ~250–350L, `run_balatrobot_agent.py` ~150–250L). `--action-backend balatrobot|lua` opt-in, dev/legacy는 `balatrobot` 유지; standalone에서만 BalatroBot 모드/서버/health/`viewed_back` shim 제거. 레거시 `mods/balatro_fsd_bridge`(6 action만 구현)는 대체재로 부족하므로 제외/폐기.
- [ ] [Python-only | live] **S4-short — torch 유지 경량화**: lazy/optional torch import, `--live-pimc` Python 체인 번들 제외(native overlap 유지 시 `_native.pyd` 필수), CPU-only torch 옵션, native tokenizer/physics JSON 채택 검토 및 실측 latency/refused/softlock/ActionBarrier 회귀 게이트.
- [ ] [Full-stack | live] **S4-long — ONNX/Rust 추론 전환**(after: S3, S4-short): 체크포인트별 B=1/seq49/subset256 fp32 정적 그래프 export(우선 deterministic argmax), pointer card 5-step autoregressive/bitwise/scatter/nonzero rewrite, fp32 parity·calibration·value/p_win 검증, preflight/bootstrap torch pin 조건부 제거 및 Windows 실기 release 검증.

## Next Rust Rebuild Cycle

> Deferred `Rust-rebuild` items grouped for the next single `_native.abi3.so` build, PGO, and 256×128 bit-exact verification cycle.

- [ ] [Rust-rebuild | core-infer] `crates/balatro-infer/src/hybrid_env/fdr.rs`: replace unbounded multiplicative PLR weight `(max(priority,0)+1)*(1+staleness)` with canonical additive mixture `(1 - ρ) * P_S + ρ * P_C` (or bounded staleness) per Jiang et al. (2021) so staleness cannot overwhelm priority.
- [ ] [Rust-rebuild | core-infer] `crates/balatro-infer/src/eval_arena/metrics.rs`: exclude Standard Pack playing card `c_base` from `offers`/`picks` via `is_card_telemetry_set` (`"Joker" | "Tarot" | "Planet" | "Spectral"`), closing the remaining `unclassified_keys=1` (`c_base used=0` already fixed on `5fb0fa2`).
- [ ] [Rust-rebuild | core-infer] `TimeLimit.truncated` pre-reset bootstrap capture (`single.rs:1885-1895` + `native_collector.py:543-548` — `P0-MathBug`: capture `V(s_final_truncated)` before auto-reset instead of bootstrapping `V(s_0_of_next_episode)`).
- [ ] [Rust-rebuild | core-infer] `reward.rs:103-112` `loss_terminal_score_penalty` `inf/inf -> NaN` guard (`is_finite()`).
- [ ] [Rust-rebuild | core-infer] `extract.rs` finite/range checks on `f64::round() as i64/i32/u32` casts + `single.rs:703` `sample_stake` 53-bit `f64` shift.
- [ ] [Rust-rebuild | core-infer] `eval_arena` `FxHashMap`/`FxHashSet` + `&str` check before `to_string()` (`metrics.rs:37,189-205`, `slot.rs:72-73`) & optional PyO3 input-action borrow.

## Python P2-LibOpt (Low Priority)

> Deferred low-priority library/sync micro-optimizations from `docs/architecture/MATH_AND_LIBRARY_AUDIT.md`.

- [ ] [Python-only | train] `Categorical(validate_args=False)` where logits/probs are already sanitized.
- [ ] [Python-only | train] CPU PMA `.item()` host sync avoidance.
- [ ] [Python-only | train] V41 block-util telemetry sync consolidation.
- [ ] [Python-only | train] Collector D2H `.astype(copy=True)` redundant copy reduction.
- [ ] [Python-only | train] Shared-memory staging copy consolidation.

## Hardware Utilization Optimization (Pure-System, No RL-Math Change)

> Source: [`docs/architecture/HARDWARE_UTILIZATION_PROFILE.md`](architecture/HARDWARE_UTILIZATION_PROFILE.md).

- [ ] [Python-only | train] `hardware.py:86-94`: M5 Ultra `--auto-hw` Rayon thread cap sweep (`20 -> 24–28`, expected `+5–12%` SPS, caps `~16%` when producer matches learner `8.84s`).
- [ ] [Python-only | train] `native_collector.py:868-915, 959-964, 1024-1052`: remove redundant per-step `np.ascontiguousarray` copies & fuse producer D2H syncs (`+2–6%` SPS).
- [ ] [Python-only | train] `ppo_trainer.py:6831, 7290-7299` / `shared_ring.py:125-141`: 1-cycle `--profile-collector` sub-timer breakdown + `write_state_dict_to_shared` copy trim + clean up orphaned idle `mp` worker (`1.85 GB` RSS).

## Telemetry Integrity Hardening

> Source: [`docs/architecture/TELEMETRY_INTEGRITY_AUDIT.md`](architecture/TELEMETRY_INTEGRITY_AUDIT.md).

- [x] [Python-only | train-review] Fix/diagnose `metrics_post.overall.kl_t1` `87.2M` stale-reference anomaly (`v41_pilot_seg2` cycle 900): `metrics_post`/non-async `metrics_pre`의 `evaluate_buffer`→`eval_pre_and_staleness(..., has_teacher=has_teacher_cycle, compute_staleness=False)` 교체로 차단 (feature: `06d73ca`; merge: `c0cbbc0`; `$TORCH_PY` 런타임 테스트 OK; `rollout_buffer.py`/`policy_math.py` 외부 호출자 하드닝은 후속 권장).
- [~] [Python-only | train-review] Emit `fresh_episodes` / `fresh_wins` / `fresh_win_rate_pct` alongside combined FDR-mixed win rate (`ppo_trainer.py:489-491` 구현 완료).
- [x] [Python-only | train-review] Wire `repr_health.v42_readout_branch_norms` (`eval_token_transformer.py:1222,1593`), serialize `value_loss_priv`/`value_loss_pub`, `ppo_update_s`, `async_ring_wait_ratio`, `critic_warmup_updates_done`, and fix `ppo.pwin_calib_ece` gate (`p_win_active or use_mc_pwin_adv`, FDR mask) (feature: `06d73ca`; merge: `c0cbbc0`; MPS memory JSON 직렬화는 후속 잔여).
- [ ] [Rust-rebuild | core-infer] Investigate `j_blackboard` `picks > offers` (7 White-100 evals) alongside `c_base` telemetry cleanup.
- [ ] [Python-only | test] Add lightweight `<1s` `telemetry_sanity_check` validator per `docs/architecture/TELEMETRY_INTEGRITY_AUDIT.md` §4.
