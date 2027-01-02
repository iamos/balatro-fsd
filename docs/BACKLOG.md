# Balatro FSD Backlog Tracker

> **우선순위 원칙 (4-axis)**: `1) 관측·엔진 정확성 -> 2) 실험 반복 속도 -> 3) 추론 시간 레버리지 -> 4) 15 Decks x 8 Stakes 확장`

차기·장기 과제와 발견된 백로그를 추적한다. `MASTER_PLAN.md`는 현재 마일스톤·전략의 단일 소스로 유지하고, 비대화하지 않도록 이 문서에 상태를 기록한다.

## 규칙

- **상태 마커**: `[ ]` 대기 · `[~]` 진행 중 · `[x]` 완료 (+ commit hash)
- **빌드 유형**: `Python-only` (Rust 재빌드 불필요) · `Rust-rebuild` (`_native.abi3.so` 재빌드 및 bit-exact 검증 필요)
- **파일 영역**: `pipeline` · `live` · `train-review` · `test` · `core-infer`
- **선행 조건**: `after: ...` (선행 항목 완료 후 착수)
- **갱신 규칙**: main 머지 완료 시 해당 항목을 `[x]`로 바꾸고 커밋 해시를 기록한다.

## 우선순위·중요도·영향도 마스터 로드맵 (2026-12-30 전수 감사 반영)

> 기준: `main` @ `affc762` (실측: `v41_main_seg6` Gold-500 `27.2%` / White-100 `91.0%` / `val_ece_pwin_g=0.0387`, `v42_highlr` s2 Gold-500 `29.0%`, `v42_r1_pma` s2 White-100 `92.0%` / `val_ece_pwin_g=0.0162`, Zero-shot Plasma `7.0%` / Green `17.0%`).
> 3-way read-only 감사(`Backlog & Audit Reconciler`, `Tech Debt & Test Hygiene Auditor`, `North-Star Strategy Researcher`) 결과를 반영하고 `main @ affc762` 병합 상태로 갱신했다.

| 순위 | 우선순위 | 중요도 | 영향도 | 난이도 | 빌드 유형 | 과제 | 선행 조건 |
|---:|:---:|:---:|---|:---:|:---:|---|---|
| **1** | **P0** | 5/5 | **`+5–10pp` Gold-500** 즉시 검증 (`val_ece_pwin_g` 이미 `0.016–0.039`) | S | `Python-only` | 교정된 Tier-2/3 탐색 해금·벤치마크 (`eval_shop_search.py` `p_win_prob` 배선 완료 `8f55d64`; GPU Gold-500 A/B 잔여) | 즉시 실행 가능 |
| **2** | **P0** | 5/5 | **`+4–8pp` Gold-500**, `hl1_fatal` 완화, `D1-3 < 24%` | M | `Python-only` | `MACRO_MISS` (`Discard` 78.5–83%) + 비-Verdant `cSell` 진단 감사(`combat_ent_mult`, `dignity_guard warn` 진단 전용; Spectral `0%`는 `78a6b3b`→`0966ff4` 과거 회계 아티팩트로 종결 완료) | 즉시 실행 가능 |
| **3** | **P0** | 5/5 | `polE90 >= 30`, `cls/pool >= 0.70`, `val_ece_pwin_g < 0.08`, `dorm% < 5%` → `6L+` 해금 | M | `Python-only` | V42 Readout Collapse 해소 + V43 근본 수정 머지 완료(`affc762`); 후속 검증은 `docs/RL_METHODOLOGY_PLAYBOOK.md` 참조 | `affc762` 완료 |
| **4** | **P0** | 5/5 | NaN / `-1e9` sentinel 및 `0 * NaN` 역전파 차단 | S | `Python-only` | **[완료 `61af3ed`]** `_safe_masked_teacher_kl` `policy_math.py` 단일화 | 완료 |
| **5** | **P0** | 4/5 | 실패 테스트 9건·계약 드리프트·CWD 오염 일괄 해소 | S | `Python-only` | **[완료 `ec739f4`]** 테스트/계약 위생 sweep (`XFAIL-2` 승격 포함) | 완료 |
| **6** | **P0** | 4/5 | `TimeLimit.truncated` GAE 부트스트랩 편향 제거 (`P0-MathBug`) | M | `Python-only` | **[완료 `f4c52de`+`affc762`]** `TerminalTokenObs` + `finalize_rollout_gae_arrays` end-to-end 연결 (`XFAIL-1` 승격) | 완료 |
| **7** | **P1** | 5/5 | Plasma(`7%`)/Green(`17%`) 포함 전 15덱 Gold `35–50%+` | L | `Python-only` | 15-Deck × 8-Stake Tier-1(5덱) → Tier-2(15덱) 다중 덱 PLR 커리큘럼 학습 (`deck_mixture`/additive PLR 배선 완료) | #3 (readout) |
| **8** | **P1** | 5/5 | SMODS 독립 완성 + Sim2Live 어댑터 드리프트 제거 | M | `Full-stack` | S2 마무리 및 어댑터 통합 (standalone 프로필·`LOVELY_LOADER_DLL`·anchor 검증 `66e18e3` + `bridge/rules.py`·`encode_live_frame_json` `0aa0997` 완료; `uninstall.ps1`·실기 Steam 확인 잔여) | 대부분 완료 |
| **9** | **P1** | 5/5 | 일반 유저 BalatroBot·SMODS 완전 제거 (Standalone 핵심) | L | `Full-stack` | **[완료 `16a384c`+`4da2cd8`]** S3 TCP Action Dispatcher (16액션 + `live_runner.py` 분리 + `XFAIL-4` 승격) | 완료 |
| **10** | **P1** | 4/5 | **`+3–6pp` Greedy Gold-500** (교정 탐색·상점 피벗 증류) | M | `Python-only` | ExIt Gen2 + `positive_mining` 재분석 (`EXIT_TRAIN_0..1999`, 교정 `p_win_calib_head` + 탐색 오버라이드) | #1 (탐색 검증) |
| **11** | **P1** | 4/5 | 무설정 Windows 배포·관전 UX 완성 | M | `Full-stack` | S4-short 경량 패키징 & CI 릴리스 (`windows-latest` baseline x86-64 `_native.pyd` + `.pt` + CPU-torch + `SHA256SUMS.txt` + 원클릭 런처) | #8, #9 (S2+S3) |
| **12** | **P1** | 4/5 | Tier 1~4 지연 분리 계측 완성 + Rust 미세 최적화 | M | `Rust-rebuild` | Rust 리빌드 묶음 (Latency Phase B `c8bbdf7` + `encode_live_frame_json` `0aa0997` 완료; optional PyO3 borrow / `discard_subsets.rs` `high_lut` 잔여) | 학습 유휴 시 |
| **13** | **P2** | 3/5 | 희소 overflow 완전 제거 (`0/164,200` eval, 학습 `<=0.00342%`) | M | `Rust-rebuild` | `v12` 관측 스펙(`docs/archive/plans/V42_V12_SPEC.md`) + F5 상점 overflow(`>8`) 및 Painted `hand > 16` u32/u64 비트마스크 | v42 라인 종료 후 |
| **14** | **P2** | 4/5 | 학습 SPS `+8–16%` + 용량 천장 확장 | M | `Python-only` | 하드웨어 SPS & `Python P2-LibOpt` (주요 항목 `04366a2` 완료; `--profile-collector` 실측 및 `6L × d=256+` A/B 잔여) | `6L`은 #3 충족 후 |
| **15** | **P2** | 3/5 | 저장소 위생·유지보수성 대폭 개선 | L | `Python-only` | 저장소/모놀리식 정리 (`git worktree` 87건 / 병합 브랜치 73건, 대형 파일 분할, `eval_token_transformer.py` 구 36-macro 분기 정리) | 단계적 수행 |
| **16** | **P2** | 3/5 | PyTorch 무의존 추론 + 장기 쇼케이스/실게임 검증 | L | `Full-stack` | S4-long ONNX/Rust fp32 전환 + Wave 4.5 Cyber Aquarium(Endless Ante 12+) + Windows Steam 리플레이 점수 Differential 테스트 | #9, #11 |

> **상세 참고**: 최근 병합 완료 20트랙 — Sim2Live `combat_physics.py`(`4ecd57a`), 테스트/경합(`3f598ee`), S2 Pure Lovely(`ee348ec` + `b5f6cc0`), Telemetry 무결성(`c0cbbc0`), Eval/Postmortem 진단(`9fcebc9`), Shop Search `p_win_prob`(`8f55d64`), Safe Teacher KL 단일화(`61af3ed`), 테스트 위생·`XFAIL-2` 승격(`ec739f4`), 공용 `bridge/rules.py`+`probabilities_normal`(`889e1af`), Cycle 1A `TimeLimit.truncated` `TerminalTokenObs`(`f4c52de`), Cycle 1B Latency Phase B `R1`–`R3`(`c8bbdf7`), `Python P2-LibOpt`+MPS mem JSON+`warmup_done`(`04366a2`), 공용 규칙 통합+`encode_live_frame_json`(`0aa0997`/`bbcaa53`), S2 Windows standalone 마무리(`66e18e3`/`aaa0603`), S3 TCP Action Dispatcher 16액션(`16a384c`/`1062c83`), `live_runner` 호환성 픽스(`4da2cd8`), V43 근본 수정+`truncated_values` end-to-end(`affc762`), CLI 정리·`v43` 프리셋(`8f615ff`/`3b13a3f`), V43 Wave-B 큐(`cb68e92`/`5447098`), PIMC 공정 leaf 가치평가(`73ebe3e`/`7f673f9`).
> 최신 `_native.abi3.so` SHA-256: `56782c677ea89d14d86d60d18cb544962e99c76d5322791b1da01e1f4c940f5a` (4,388,096 bytes; `bitexact_post_merge.json` vs `bitexact_cycle1.json` 20/20 SHA-256 exact match, `steering_exact=True`, `otool -L` clean).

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
- [x] [Full-stack | test] TOP 10 엣지 Sim-to-Sim/Real 차분 검증 스크립트 `verify_sim2sim_diff.py` (commits: `c59d52a`, `8b3561d`; `scripts/verify_sim2sim_diff.py`)

## Wave 3.8 — v39c Teacher Signal Phase 2 (Python-only, after: v39b)

- [x] [Python-only | review] v39b Seg1..9 학습 완료: Seg9 `converged_stop`, BEST `entity_token_v39b_seg5.pt` (Gold-500 39.8%, mean Ante 5.610, White-100 94.0%); Unseen-500 `186/500 = 37.2%` vs `v39a_seg4` 38.0% (Δ-0.80pp), promotion-gate REJECT (dignity FAIL 3 / growth·aux WARN); GitHub Release v39b 미배포
- [x] [Python-only | review] v39c exit review window hardening + `RerollBoss` 포함 (feat/v39c-exit-hardening-reroll-boss; commit: `bc84723`; merge: 4872044)
- [x] [Full-stack | core-infer] v39c 사전 게이트 차단 P1 수정: GRVC sub-window validator 정합화 + positive_mining final cluster pruning (commit: `f0f1a1c`; merge: d6ab669; origin/main: 9a1813e)
- [x] [Python-only | review] v39c 사전 게이트 재검증 PASS: GRVC 1600/400 gap 0.019684, audit PASS (accepted 383/11,800, combat_panic_sell 30, noncombat induced 0.0%, guard override 0.0%); positive_mining 최종 0행(미달 4클러스터 8행 prune) — 현 audit PASS dataset으로 v39c 본 학습 진행
- [x] [Python-only | review] v39c Seg1..12 학습 (아카이브 — 이후 V40/V41/V42 학습 라인으로 대체됨)
- [ ] [Python-only | review] v39d: positive_mining 선정량/클러스터 커버리지 확장 (audit min visit 3 / seed support 3 유지; v39c는 clean audit PASS dataset·positive 0행으로 본 학습 진행, v39d는 별도 실험)
- [x] [Python-only | train-review] Readout Collapse 수정 (`feat/readout-collapse-fix`, merged: `f4114fd`)
- [x] [Python-only | train-review] 무결성 강화 (`fix/integrity-hardening`, commit: `61d546f`, merge: `0958c61`; `tests/unit/test_integrity_hardening.py`)
- [ ] [Python-only | train-review] **`v40` 정량 진단 기반 `v41` 학습 기반 개선** (Read-Only 감사 완료 — 차기 실행 큐 최우선):
  - **P0 — `MACRO_MISS` Discard-over-Lethal**: `macro_miss_share` `94.28%–95.63%` (`Discard` 단독 `76.1%–78.6%` of `mTot`; `seg6->seg9` 동안 `subset` 미스는 `5.7% -> 4.4%` 개선된 반면 `Discard`는 `30.09% -> 32.51% -> 34.51%` 악화). `hands_left == 1` lethal 1-shot 가능 상황에서도 Discard **`29.3%–30.9%`** 선택 (`hl1_fatal` = `403–515`, 0점 버림 낭비 `40.5%`). Subtask: `[x]` `missed_oneshot_audit` eval JSON에 `by_ante`/`by_hands_left`/`by_blind_type`/`macro_other_breakdown` 분해 추가 완료 (feature: `a95282d`; merge: `9fcebc9`; `eval_breakdowns.py` + `eval_token_transformer.py`); `[ ]` dominance invariance를 깨지 않는 `v41` macro/lethal credit assignment 실험.
  - **P0 — Normal-Joker Combat Selling (`cSell`)**: `47.6% -> 55.6% -> 56.6%` (`seg6->seg8->seg9`) 상승. Verdant Leaf 아님(`0–3`건, `<0.5%`), 빈곤 패닉 매각 아님(중앙값 `$15–$16`, `60%–66%`가 `hl > 1`): **`65.1%–68.9%`가 스티커 없는 일반 조커**(`eternal=0`). `seg6->seg8` Gold 하락(`27.0%->22.4%`)이 Ante 6+ `cSell` 급증, `joker_count_drop` 피크 `0.570`(패배 런 `32.2%`), `final_hand_effort_retained < 0.5` 급증(`9.30% -> 13.17%`)과 정렬됨. Subtask: `[x]` `inspect_postmortem.py` blind-entry 기준 비-Verdant Leaf 일반 조커 `combat_sell_attribution` + joint effort 요약 추가 완료 (feature: `a95282d`; merge: `9fcebc9`); `[ ]` `dignity_guard warn`(진단 전용) 기반 비-Verdant 패닉 매각 추세 감사(순수 RL 승격 차단기 비사용).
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
  - [x] [Python-only | eval/pipeline] `src/balatro_fsd/eval/checkpoint_compare.py` (`deck` param -> `NativeEvalArena`) 및 `scripts/run_v38_pipeline.py` (`--deck`) 하드코딩 `b_red` 제거 완료 (commit: `c1140bb`)
  - [x] [Python-only | live/strategy] `src/balatro_fsd/strategy/combat_physics.py` Sim-to-Live 잔존 버그 및 패리티 보완 완료: Foil/Holo/Polychrome 이중 적용 제거(`_split_joker_edition_stats`), Lucky 기대값(`j_oops` 대응), Retrigger 6종(`j_sock_and_buskin`/`j_hack`/`j_dusk`/`j_selzer`/`j_hanging_chad`/`j_mime`), Blueprint/Brainstorm 복사(사이클 가드·대상 에디션 미복사), Plasma 대소문자 정합 확인, `vocab.rs` 72키 일치 테스트 (feature: `a3b0cc2`; merge: `4ecd57a`; `test_combat_physics_parity` 18/18 OK, `test_sim2live_python_fix` OK)
  - [x] [Python-only + Rust-test | test] 기존 테스트 2건 정리 완료: `test_live_loop_pacing_transitions` `--max-steps 1->2` (`action_barrier` 재폴링 계약 정합화) + `closed_loop_pool::tests` 전역 `AtomicBool`/뮤텍스 제거 및 `#[cfg(test)]` 인스턴스 필드(`panic_next_step`/`panic_next_init`) 격리 (feature: `6e8f603`; merge: `3f598ee`; 13/13 OK, `closed_loop_pool` `--test-threads=8` 5/5 연속 OK, `clippy --tests -D warnings` exit 0)
  - [x] [Rust-rebuild | core-infer] `crates/balatro-infer/src/hybrid_env/{single.rs,vec_pool.rs}`에 `stake_mixture`와 대칭인 `deck_mixture: Vec<(CenterId, f64)>` 추가 + Python(`ppo_trainer`/`shared_ring`/`native_collector`/`segment_runner`/`run_v32a_converge`/`run_v42`) 배선 완료 (Rust: `3c9dbd9`; Python: `723e3bb`, `2f15ca1`)
  - [~] [Rust-rebuild | core-infer] Painted `hand > 16`, Black+Neg `jokers > 10`, Magic/Perkeo `consumables > 4`, `shop > 8` overflow: F5 `token_truncation` 텔레메트리 배선 완료 (`3c9dbd9`); 실측 eval 164,200판 `shop=0` / 학습 78.64M스텝 `shop=22`(`<=0.00342%` 에피소드)로 하드 assert·슬롯 확장은 `v12` 스펙으로 보류
  - [ ] [Python-only | live] (선택) Erratic fallback deck summary (`balatrobot_adapter.py:3021-3043`) 및 라이브 `joker_limit`/`hand_size` sanity 테스트
- [ ] [Full-stack] 15 Decks x 8 Stakes 전체 확장 — 차기 실행 큐 4순위
- [ ] [Full-stack | live] **[P3 / Live POMDP | LIVE-POMDP-01]** **보스 진입 직전 스냅샷 + 슬롯별 득점 델타 기반 뒤집힌 조커/카드 추론 (Belief Tracking)** (2026-12-31 RED-PURPLE 라이브 감사):
  - **실측 시나리오**: Windows 11 RED-PURPLE 라이브 런(`20261231_083944-RED-PURPLE.jsonl`, Ante 8 Round 23 **Amber Acorn**)에서 진입 직전 보유 조커 5장(`Blue Joker`, `Green Joker`, `Burglar`, `Constellation`, `Card Sharp`)이 모두 `{"name": "Hidden Joker", "key": "hidden"}`로 마스킹됨 → ① `est_score`가 실제 득점(`~62k–82k`) 대비 `3,255–7,593`으로 급락, ② `--auto-joker-reorder`가 `×배수` 위치를 몰라 스왑 불가, ③ `hl=1, p_win=0.925` 승리 확정 구간에서 4연속 조커 매각(`step 465~468`) 발생.
  - **우선순위 근거**: Ante 8 파이널 보스 5종 중 1종(20%)에서만 발생해 Gold-500 전체 승률 영향은 `~1pp` 미만. 현재 핵심 병목(PPG/Plasticity/`MACRO_MISS`/15-Deck) 우선 처리 후 중장기 구현.
  - **2단계 구현 계획 (No-Cheating 원칙 준수)**:
    - **Phase A (경량)**: 보스 진입 직전 보유 조커 집합·스택·에디션/스티커·핸드 레벨 스냅샷을 메모리에 보관해, `hidden` 마스킹으로 인한 OOD 패닉 매각 및 점수 추정 붕괴 완화 (sim/live 관측 정합성 유지 조건).
    - **Phase B (완전 추론)**: `BalatroFSD_Exporter.lua`가 조커 ID를 노출하지 않고 **화면에 표시되는 슬롯별 득점 델타(`+칩`, `+배수`, `×배수`, 무발동)**만 전송 → 진입 직전 스냅샷 집합과 소거법(이분 매칭)으로 1~2핸드 내 슬롯별 정체를 복원 → `--auto-joker-reorder` 스왑 및 원래 토큰 슬롯 복원 (Amber Acorn 및 The House/The Wheel/The Fish 등 숨겨진 카드 보스 전반으로 확장).

## Wave 4.5 — Cyber Aquarium & Endless Ante 12+ Showcase (after: Wave 4)

- [ ] [Python-only | train] **Endless Ante 12+ 2-Tier Lexicographic Fine-Tuning**: pure Ante 8 baseline 체크포인트를 보존한 별도 쇼케이스 파인튜닝(`stop_on_win=False`, `max_ante=12~14`). 고배율 시너지 빌드(retriggers, Blueprint/Brainstorm, Red Seal Glass/Steel) 유도.
- [ ] [Full-stack | live] **HUD Spectator / Pivot Highlight Overlay**: 0ms Lua 인메모리 버스(`_G.BALATRO_FSD_BUS`) 위에서 고레버리지 순간만 강조(`+10%p P(Win)` pivot 배지, peak hand 추정치, diegetic Top-1 오버레이).
- [ ] [Python-only | live] **`--aquarium-mode`**: 15-deck 모델 준비 후 Endless Ante 12+ 자동 실행 및 다중 덱 로테이션 지원.

## V42 Readout Follow-Up (구현 완료 — `gate_free_2seg` 실전 검증 중)

- [x] [Python-only | train] `V42-R1`: **L0–L3 Multi-Layer Multi-Query PMA** (opt-in 구현 완료; commits: `66e2a99`, `597f23e`; merge: `846dfef`; `tests/unit/test_v42_layer_fused_pma.py`; `V42-R3` 연동 및 V40/V41 호환 설계 유지).
- [x] [Python-only | train] `V42-R2`: **Selective Asymmetric Shrink-and-Perturb** (opt-in 구현 완료; commits: `e3ba3b2`, `597f23e`; merge: `846dfef`; `tests/unit/test_v42_asymmetric_sp.py`; 3-tier λ + critic warmup/Adam reset/EMA re-clone 안전 가드 포함).
- [x] [Python-only | train] `V42-R3`: **Policy / Value Decoupled Readout** (opt-in 구현 완료; commits: `a848374`, `1d0523e`; merge: `101f120`; `token_model.py:1383,1417,1879`, `tests/unit/test_v42_readout_ab.py`).
- [~] [Python-only | train] **Gate-Free 실전 A/B 및 `V42-R1+R3+R2` 통합 검증**: `balance_gate`가 `sigmoid(-2.0)≈0.12`에 고정되어 `polE90=13`/`clsE90=9` 유지 → V41 정렬 목적함수 하 `gate_free_2seg` 실측 후 `AGENTS.md §8.3` 게이트 통과 시 `6L × d=256` 확장 착수.

## Live Bridge / Standalone Decoupling (S2→S3→S4)

> Read-only 정적 감사: `docs/architecture/LIVE_BRIDGE_DECOUPLING_AUDIT.md`. 기존 RL 학습 문서의 `Step 0~4`와 혼동을 피하기 위해 제안 단계는 `S2`/`S3`/`S4`로 표기한다. 전 구간에서 `vendor/jackdaw-balatro`의 `jackdaw-core`/`jackdaw-data`와 PlayerView/public-reseed/`_native` 개발·학습·검증 의존성은 100% 보존한다. `0.38ms exporter overhead`는 저장소 증빙 미발견이므로 릴리스 전 신규 실측 게이트가 필요하다.

- [ ] [Full-stack | live] **Standalone 유저 배포 마일스톤 (판정 B: S2 Pure Lovely + S3 TCP Action Dispatcher 통합 → S4 추론 경량화/원클릭 런처)** — 설계 근거: [`docs/architecture/LIVE_BRIDGE_DECOUPLING_AUDIT.md`](architecture/LIVE_BRIDGE_DECOUPLING_AUDIT.md) (부록 A `LOVELY-SMODS-FEASIBILITY`; 구현은 V42 본 학습 진입 후 CPU 트랙에서 진행).
- [~] [Full-stack | live] **S2 — 패키지 경계·SMODS/Lovely 격리·dead-weight trim** (코드·테스트·Windows standalone 프로필 완료, `uninstall.ps1`·실기 Steam 1.0.1 확인 잔여):
  - `[x]` `bridge/__init__.py` lazy import + `player_view_adapter.py`의 `balatrobot_adapter` top-level 의존 제거 + `rl_policy.py` `SHOP_REROLL_CAP`/`apply_shop_reroll_guard` 공용 `bridge/rules.py` 분리 완료 (features: `abe163c`, `4b70c1f`; merges: `ee348ec`, `889e1af`).
  - `[x]` `rl_policy.py` `token_online` facade 제거 → `policy_math.py` 직접 import로 `metrics.py`/`rollout_buffer.py` 유입 제거 (feature: `abe163c`; merge: `ee348ec`; `$TORCH_PY` 런타임 테스트 PASS).
  - `[x]` 순수 Lovely용 `lovely.toml` 생성(`mods/BalatroFSD_Exporter/lovely.toml`, `mods/BalatroFSD_HUD/lovely.toml`), `SMODS.current_mod.path` 제거 + `love.filesystem` fallback, 중복 로드 가드(`_G._BALATRO_FSD_*_LOADED`), Exporter 7개 헬퍼 `local` 검증 고정, `BACKLOG-XFAIL-3` 승격, SMODS-free `lupa` 테스트 하네스 `_mod_dir` 정합화 (feature: `abe163c`, fix: `b5f6cc0`; merge: `ee348ec`; 145/145 OK); `[x]` `install.ps1`/`preflight_win11.py` standalone 프로필 분리 및 오프라인 anchor 검증기(`scripts/win11/lovely_anchor.py`, `steam_1_0_1_anchors.json`) 병합 완료 (`aaa0603`, merge: `66e18e3`); `[ ]` 실기 Steam Balatro 1.0.1 `main.lua` 확인 잔여.
  - `[x]` `LOVELY_LOADER_DLL` 추상화(`winmm.dll`/`version.dll`), `-LovelyZipPath`, `libraryfolders.vdf` 신/구형 탐지, `-ReplaceLovely` 백업, `.balatro_fsd_install_manifest.json` 생성 완료 (`aaa0603`, merge: `66e18e3`); `[ ]` `scripts/win11/uninstall.ps1` 및 폴더 선택 interactive prompt 잔여.
- [x] [Full-stack | live] **S3 — 최소 Action Dispatcher 전환** (feature: `1062c83`, fix: `4da2cd8`; merge: `16a384c`; `mods/BalatroFSD_ActionDispatcher/BalatroFSD_ActionDispatcher.lua` 16액션 + `src/balatro_fsd/bridge/action_dispatcher.py` + `live_runner.py` 분리 + `--action-backend balatrobot|lua` + `BACKLOG-XFAIL-4` 승격 완료).
- [ ] [Python-only | live] **S4-short — torch 유지 경량화**: lazy/optional torch import, `--live-pimc` Python 체인 번들 제외(native overlap 유지 시 `_native.pyd` 필수), CPU-only torch 옵션, native tokenizer/physics JSON 채택 검토 및 실측 latency/refused/softlock/ActionBarrier 회귀 게이트.
- [ ] [Full-stack | live] **S4-long — ONNX/Rust 추론 전환**(after: S3, S4-short): 체크포인트별 B=1/seq49/subset256 fp32 정적 그래프 export(우선 deterministic argmax), pointer card 5-step autoregressive/bitwise/scatter/nonzero rewrite, fp32 parity·calibration·value/p_win 검증, preflight/bootstrap torch pin 조건부 제거 및 Windows 실기 release 검증.

## Next Rust Rebuild Cycle

> 기완료 항목은 `[x]`로 대조 갱신했으며, 미완료 항목과 Latency 4-Tier Phase B 등 신규 발굴 항목을 차기 단일 `_native.abi3.so` 빌드/PGO/256×128 bit-exact 사이클로 묶는다.

- [x] [Rust-rebuild | core-infer] Telemetry `generated` counter (`card_generated`) 및 `j_blackboard picks > offers` 처리 완료 (commit: `0966ff4`; merge: `ab7daa0`; `eval_arena/{metrics.rs:110, arena.rs:1458,1467,1477}`)
- [x] [Rust-rebuild | core-infer] `fdr.rs` canonical additive PLR `(1 - ρ) * P_S + ρ * P_C` 교체 완료 (commit: `e1fd4ad`; merge: `b2b72e0`; `fdr.rs:27-28,245-337`)
- [x] [Rust-rebuild | core-infer] `eval_arena/metrics.rs` `c_base` 제외 (`is_card_telemetry_set`) 완료 (commits: `e1fd4ad`, `0834f0c`; merges: `b2b72e0`, `4906fe2`)
- [x] [Full-stack | core-infer] `TimeLimit.truncated` pre-reset bootstrap capture: Rust `TerminalTokenObs` 캡처 + `buf.rs` `info["terminal_token_obs"]` + Python `native_collector.py` fp32 `V(s_final_truncated)` 부트스트랩 + `BACKLOG-XFAIL-1` 승격 + `ppo_trainer.py` `finalize_rollout_gae_arrays` `truncated_values` end-to-end 연결 완료 (feature: `773ab88`; merges: `f4c52de`, `affc762`; `order5_integrity_contracts` & `test_timelimit_truncated_bootstrap` PASS; 비절단 0-ULP 불변).
- [x] [Rust-rebuild | core-infer] `reward.rs:104-119` `loss_terminal_score_penalty` `is_finite()` 가드 완료 (commit: `e1fd4ad`; merge: `b2b72e0`)
- [x] [Rust-rebuild | core-infer] `extract.rs` finite/range casts + `single.rs:711` `unit_from_u64` 53-bit `f64` shift 수정 완료 (commit: `e1fd4ad`; merge: `b2b72e0`)
- [x] [Rust-rebuild | core-infer] `eval_arena` `FxHashMap`/`FxHashSet` + `&str` check 완료 (commits: `e1fd4ad`, `0966ff4`; merges: `b2b72e0`, `ab7daa0`)
- [x] [Rust-rebuild | core-infer] **Latency 4-Tier Phase B (`R1`–`R3`)** 완료 (feature: `4d82a0e`; merge: `c8bbdf7`; `R1` `eval_arena` `encode_ms`/`step_physics_ms`/`mean_batch_latency_ms`, `R2` `anytime_pimc` `world_init_ms`/`eval_ms`/`early_stop_check_ms`, `R3` `closed_loop_pool` `init_ms`/`step_ms` + PyO3 노출; `bitexact_cycle1.json` 20/20 exact)
- [ ] [Rust-rebuild | core-infer] 소규모 Rust 감사 정리: optional PyO3 input-action borrow, `crates/balatro-infer/src/discard_subsets.rs:281-300` `if n > 8` `high_lut` (`live_order.rs:633` `.unwrap_or(cur)`는 이미 panic-safe로 유지)
- [ ] [Rust-rebuild | core-infer] `v12` 관측 스펙(`docs/archive/plans/V42_V12_SPEC.md`) + F5 상점 `>8` 바우처/부스터 예약·확장 + Painted `hand > 16` u32/u64 subset bitmask (v42 라인 종료 후 착수)
- [ ] [Rust-rebuild | core-infer] **[P3 / v12 Observation Schema | OBS-V12-01]** **조커별 한계 점수 기여도 (Per-Joker Marginal Contribution) 사전 계산 피처** (2026-12-31 RED-PURPLE 라이브 감사):
  - **설계 경계 (중복·불일치 금지)**: 정상(앞면) 상태에서 "직전 핸드의 과거 득점 로그"를 그대로 모델 입력에 추가하는 것은 기존 `physics_summary`와 중복되며 sim2live 불일치 위험이 크므로 **도입하지 않음**.
  - **구현 계획**: 차기 `v12` 관측 스키마 설계 시, Rust 시뮬레이터와 라이브 공통으로 **"각 보유 조커를 제외했을 때 현재 기대 점수가 얼마나 감소하는지(한계 기여도)"**를 사전 계산해 조커 토큰 피처에 포함하는 방안을 A/B 검토 (상점 매매·조커 교체 판단력 강화 목적).

## Python P2-LibOpt (Low Priority)

> Deferred low-priority library/sync micro-optimizations from `docs/architecture/MATH_AND_LIBRARY_AUDIT.md`.

- [x] [Python-only | train] `Categorical(validate_args=False)` where logits/probs are already sanitized (feature: `f52c5b1`; merge: `04366a2`).
- [x] [Python-only | train] CPU PMA `.item()` host sync avoidance (`_compute_post_readout_queries` unified zero-`.item()` path; feature: `f52c5b1`; merge: `04366a2`).
- [x] [Python-only | train] V41 block-util telemetry sync consolidation (single `torch.stack(...).cpu().tolist()` D2H; feature: `f52c5b1`; merge: `04366a2`) + `_compute_v41_cls_readout` fp32 autocast 보호.
- [ ] [Python-only | train] Collector D2H `.astype(copy=True)` redundant copy reduction.
- [x] [Python-only | train] Shared-memory staging copy consolidation (`write_state_dict_to_shared` direct `shm.buf` copy; feature: `f52c5b1`; merge: `04366a2`).

## Hardware Utilization Optimization (Pure-System, No RL-Math Change)

> Source: [`docs/architecture/HARDWARE_UTILIZATION_PROFILE.md`](architecture/HARDWARE_UTILIZATION_PROFILE.md).

- [x] [Python-only | train] `hardware.py:87-102`: M5 Ultra `--auto-hw` Rayon thread cap `20 -> 24` + `BFSD_APPLE_MAX_THREADS` override 반영 완료 (commit: `77ecefe`; merge: `0c25a76`; `24–28` 실측 sweep 선택).
- [~] [Python-only | train] `native_collector.py`: 포인터/마스크 버퍼 사전 할당 완료 (`8746186`, merge: `758ddfb`); `priv_buf`/`phys_summary_buf` `np.ascontiguousarray` 및 D2H 융합 잔여.
- [~] [Python-only | train] `ppo_trainer.py` / `shared_ring.py`: `write_state_dict_to_shared` 복사 축소 + MPS memory JSON 직렬화 + `critic_warmup_updates_done` 보존 완료 (`f52c5b1`, merge: `04366a2`); 1-cycle `--profile-collector` sub-timer breakdown 잔여.
- [~] [Python-only | pipeline] **경량 리소스 모니터** (사이클별 CPU/RSS/SWAP/MPS 메모리 로깅 + RAM 85%/SWAP +2GB 자동 가드 + 세그먼트 경계 고아 `spawn_main` 정리 및 캐시 회수) — 상태: In-Progress (`feat/resource-monitor`), 선행 조건: 40h 자율 루프 종료 후 `main` 머지

## Telemetry Integrity Hardening

> Source: [`docs/architecture/TELEMETRY_INTEGRITY_AUDIT.md`](architecture/TELEMETRY_INTEGRITY_AUDIT.md).

- [x] [Python-only | train-review] Fix/diagnose `metrics_post.overall.kl_t1` `87.2M` stale-reference anomaly (`v41_pilot_seg2` cycle 900): `metrics_post`/non-async `metrics_pre`의 `evaluate_buffer`→`eval_pre_and_staleness(..., has_teacher=has_teacher_cycle, compute_staleness=False)` 교체로 차단 (feature: `06d73ca`; merge: `c0cbbc0`; `$TORCH_PY` 런타임 테스트 OK).
- [x] [Python-only | train-review] Emit `fresh_episodes` / `fresh_wins` / `fresh_win_rate_pct` alongside combined FDR-mixed win rate (commit: `77ecefe`; merge: `0c25a76`; `ppo_trainer.py:474-491,537,560`).
- [x] [Python-only | train-review] Wire `repr_health.v42_readout_branch_norms` (`eval_token_transformer.py:1222,1593`), serialize `value_loss_priv`/`value_loss_pub`, `ppo_update_s`, `async_ring_wait_ratio`, `critic_warmup_updates_done`, and fix `ppo.pwin_calib_ece` gate (`p_win_active or use_mc_pwin_adv`, FDR mask) (feature: `06d73ca`; merge: `c0cbbc0`).
- [x] [Rust-rebuild | core-infer] Investigate `j_blackboard` `picks > offers` (7 White-100 evals) alongside `c_base` telemetry cleanup (`0966ff4`, merge: `ab7daa0`).
- [x] [Python-only | test] Add lightweight `<1s` `telemetry_sanity_check` validator (`77ecefe`, `c09dc2c`; merges: `0c25a76`, `45a507f`; `src/balatro_fsd/diagnostics/telemetry_sanity.py:341`).
- [ ] [Full-stack | live] **[P2 / Live Diagnostics | LIVE-DIAG-01]** **`SIM2LIVE_SCORE_DRIFT` 원인 자동 특정용 슬롯별 득점 분해 로깅** (2026-12-31 RED-PURPLE 라이브 감사):
  - **실측 시나리오**: 동일 런(`20261231_083944-RED-PURPLE.jsonl`)에서 `SIM2LIVE_SCORE_DRIFT` 경고 2건(`step 241`: 실제 `1,413` vs `est_score 471` = `3.00×`, `step 299`: 실제 `11,514` vs `est_score 2,424` = `4.75×`)이 발생했으나, 총점만 기록되어 어떤 조커·카드 계산이 Rust 시뮬레이터와 어긋났는지 즉시 특정할 수 없었음.
  - **구현 계획**: `LIVE-POMDP-01` Phase B의 슬롯별 득점 델타(`+칩`/`+배수`/`×배수`)를 `SIM2LIVE_SCORE_DRIFT` 발생 시 진단 컨텍스트에 함께 기록하고, Rust 시뮬레이터의 조커별 예상 기여치와 1:1 대조해 불일치 유발 조커/규칙을 자동 특정.

## 기술부채 & 테스트 위생 (2026-12-30 감사)

- [x] **[P0 | Python-only]** `_safe_masked_teacher_kl` 단일화 완료 (`policy_math.py` `safe_masked_teacher_kl`, `rollout_buffer.evaluate_buffer(..., has_teacher=...)`, `ppo_trainer.py` 위임; feature: `806b14d`; merge: `61af3ed`).
- [x] **[P0 | Python-only]** `rl_policy` `mock.patch` `AttributeError` 4건 수정 완료 (feature: `3b3f0d3`; merge: `ec739f4`).
- [x] **[P1 | Python-only]** `BACKLOG-XFAIL-2` regex 드리프트 해소 및 승격 완료 (`(?:BTreeMap|FxHashMap)`; feature: `3b3f0d3`; merge: `ec739f4`).
- [x] **[P1 | Python-only]** `fsd_hud_launch.log` CWD 누출 2곳 수정 완료 (`test_live1_hud_disconnected_fix.py` + `test_win11_live_perf_fixes.py`; feature: `3b3f0d3`; merge: `ec739f4`; `NO_HUD_LOG=OK`).
- [x] **[P1 | Python-only]** `test_win11_pacing_overlap_integration.py` + Win11 HTTP 하네스 4건 수정 완료 (feature: `3b3f0d3`; merge: `ec739f4`; 121/121 OK).
- [x] **[P1 | Python-only]** `probabilities_normal` 양쪽 어댑터 전달 완료 (`player_view_adapter.py`, `balatrobot_adapter.py` → `combat_physics.py`; feature: `4b70c1f`; merge: `889e1af`).
- [x] **[P1 | Python-only]** `rl_policy.py` `SHOP_REROLL_CAP`/`apply_shop_reroll_guard` + 공용 규칙 `bridge/rules.py` 추출 및 `encode_live_frame_json` 전환 완료 (features: `4b70c1f`, `bbcaa53`; merges: `889e1af`, `0aa0997`).
- [~] **[P1 | Python-only]** `eval_shop_search.py` `--critic-source p_win_prob` 배선 완료 (feature: `c2fbba7`; merge: `8f55d64`); `[ ]` GPU Gold-500 실측 A/B (`eval_shop_search.py` + `eval_closed_loop_search.py --leaf-value-source p_win`) 잔여.
- [~] **[P2 | Ops]** `git worktree prune` 완료(81개 등록 worktree는 활성 경로 존재로 보존); 워크트리 정리 후 병합 완료 로컬 브랜치 삭제 잔여.
- [x] **[P0 | Read-Only]** Spectral `0%` 사용 원인 감사 완료: 과거 텔레메트리 회계 아티팩트이며 `main`(`78a6b3b`→`0966ff4`)에 이미 수정됨(V42 eval 18종 Spectral 전부 `used == picks`).
- [x] **[P1 | Python-only]** (`feat/cli-cleanup-and-arg-fixes` — `main` 반영 완료: `8f615ff`, `3b13a3f`) CLI 정리 및 P0/P1/P2 args 버그 수정: dead 플래그 6종 제거(`--init-checkpoint`, `--value-mean-override`, `--value-std-override`, `--pipelined-rollout`, `run_v31c_converge.py --resume`/`--plan-only`), `v43-{auto,mps,cuda,cpu}` Pure-RL 단일 프리셋 신설, `segment_runner` 중복 플래그 제거·partial resume 1회성 플래그 스트립, startup S&P/reinit/support-reprojection `ema_state_dict` 재동기화, non-async `deck_mixture`/`fdr_weighted_selection` 전달, `progress.json` 명시 CLI override, `train_token_ppo` `default=None` 체크포인트 보존, `--init-from-ema` `BooleanOptionalAction`, falsy `or` `0.0` 보호, `v43` differential LR prefix 추가, `run_v42.py` dead `v41_cls`/`kl_anchor` 생략 및 `--compare-only` 분리.
- [ ] **[P2 | Refactor]** 모놀리식 상위 파일 점진 분할 (`postgame_review.py` 11,235L, `ppo_trainer.py` 9,234L, `run_balatrobot_agent.py` 9,189L, `BalatroFSD_HUD.lua` 5,784L, `BalatroFSD_Exporter.lua` 5,264L, `balatrobot_adapter.py` 5,222L) + `eval_token_transformer.py` 레거시 36-macro 분기 정리 + `try/except: pass` 157건 점진 감사.
