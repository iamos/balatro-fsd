# Balatro FSD Backlog Tracker

> **우선순위 원칙 (4-axis)**: `1) 관측·엔진 정확성 -> 2) 실험 반복 속도 -> 3) 추론 시간 레버리지 -> 4) 15 Decks x 8 Stakes 확장`

차기·장기 과제와 발견된 백로그를 추적한다. `MASTER_PLAN.md`는 현재 마일스톤·전략의 단일 소스로 유지하고, 비대화하지 않도록 이 문서에 상태를 기록한다.

## 규칙

- **상태 마커**: `[ ]` 대기 · `[~]` 진행 중 · `[x]` 완료 (+ commit hash)
- **빌드 유형**: `Python-only` (Rust 재빌드 불필요) · `Rust-rebuild` (`_native.abi3.so` 재빌드 및 bit-exact 검증 필요)
- **파일 영역**: `pipeline` · `live` · `train-review` · `test` · `core-infer`
- **선행 조건**: `after: ...` (선행 항목 완료 후 착수)
- **갱신 규칙**: main 머지 완료 시 해당 항목을 `[x]`로 바꾸고 커밋 해시를 기록한다.

## Wave 1 — v39a 안정화 (Python-only)

- [x] [Python-only | pipeline] P0-1/P0-4/P1-1~P1-7 파이프라인 연결·프리셋·감사 수정 (merged: 9467bb2, feature: 23058fe)
- [x] [Python-only | live] P0-2/P0-3/P1-8 라이브 카드 타깃·physics_summary·10조커/4소모품·상점 3회 리롤 가드 (phases: 64fd1ed, 4d59f05, 2535c13, a8cd330, f621174; merge: cd1e48d)
- [x] [Python-only | live] screenwipe 전환 크래시 방어 (phase-3: 2535c13; merge: cd1e48d)
- [x] [Python-only | live] 런 종료 후 DISCONNECTED 방지 및 직전 deck+stake 안전 자동 반복 (auto-repeat last run, Pause/Auto OFF heartbeat 유지, manual new-run cancel, start failure bounded backoff) (phase-5: f621174; merge: cd1e48d)
- [x] [Python-only | train] v39a Seg 3..12 확장 학습 및 v38h_seg7 대비 compare_checkpoints --promotion-gate 평가 (Seg 3..8 완료: Seg 8 converged_stop, Seg 9..12 미실행; BEST Seg 4 `entity_token_v39a_seg4.pt`, Gold-500 39.2%, mean Ante 5.542, White-100 92.0%; promotion-gate: REJECT vs v38h_seg7; GitHub Release 미배포 — manual decision pending) (after: Wave 1 파이프라인 머지 및 재스모크 PASS)

## Wave 2 — Python 정리·최적화 및 검증망 (Python-only, after: v39a)

- [x] [Python-only | train-review] Zero-Trust artifact loader 경계 fail-fast 검증 (B3-01~B3-15) (commit: 321ba04; merge: bab7868)
- [x] [Python-only | train-review] 안전 Dead Code #1~#5 (~850줄) 삭제 + Python 핫패스 P1/P2/P3/P7/P9 안전 최적화 (bit-identical 검증) (commit: 3d897f5; merge: d4f2dc7)
- [ ] [Python-only | train-review] 레거시 PLR(#6)·pingpong(#7) 대청소 (별도 워크트리, 테스트 동반 정리)
- [x] [Python-only | test] Public-State 1:1 커버리지 + Perturbation/Parity 자동 테스트 구축 (R1 스펙 기반, L1/L2/P/N/H; Wave3 대상 xfail 문서화) (commit: 41082de; merge: 39651d7)
- [x] [Python-only | live] 동적 스케일링 조커 산술 재정렬 + 일시적 UI 오류 재시도 (commit: 81a0d27; merge: 23b11f4)
- [ ] [Python-only | review] ExIt action-agnostic 게이트 + 승리 런 Ante 2~5 상점 피벗 positive mining (R2 스펙 기반)
- [ ] [Python-only | test] Windows Steam Balatro 리플레이 로그 vs Rust 엔진 점수 Differential 테스트

## Wave 3 — v39b 차기 Rust 빌드 묶음 (Rust-rebuild, after: v39a)

- [ ] [Rust-rebuild | core-infer] v39b 단일 Rust PGO 빌드 묶음 통합 스펙 (R3): B4-01~B4-07 FFI zero-trust + H3 physics_summary[50..63] + R1~R6 bit-exact 최적화 + 상점 3회 리롤 인위적 상한 해제 + PGO/SHA/릴리스 노트
- [ ] [Rust-rebuild | core-infer] B4-01 NativeClosedLoopRollout.write_obs 출력 버퍼 overlap/aliasing UB 검사 (최우선)
- [ ] [Rust-rebuild | core-infer] B4-02 action index domain PyValueError
- [ ] [Rust-rebuild | core-infer] B4-03 p_win finite/[0,1] 검증
- [ ] [Rust-rebuild | core-infer] B4-04 pool capacity 상한 검증
- [ ] [Rust-rebuild | core-infer] B4-05 budget_ms/stride checked 검증
- [ ] [Rust-rebuild | core-infer] B4-06 buf span checked-add
- [ ] [Rust-rebuild | core-infer] B4-07 json_api schema/range 정책
- [ ] [Rust-rebuild | core-infer] H3 인코더 보강 (physics_summary reserved_50..63에 rental_upkeep_total, perishable_expiring_1 추가)
- [ ] [Rust-rebuild | core-infer] R1~R6 bit-exact 안전 최적화 (PhysicsProbeCache::reset_from_base, encode_entity_tokens_into, DiscardScratch 재사용 등)
- [ ] [Rust-rebuild | core-infer + live] 상점 3회 리롤 인위적 상한 해제 (Rust 엔진·Windows 라이브 동시 해제, 무한루프 방어용 상한만 유지)
- [ ] [Python-only | review] B1 SellJoker 전용 필터를 action-agnostic 통계/paired-rollout 게이트로 교체 (R2 스펙 기반, 0-heuristic 완전 복귀)

## Wave 4 — 중장기 확장 (after: v39b)

- [ ] [Python-only | live] Tier 2 라이브 PIMC 탐색 (애매한 분기점 300~800ms 선택적 롤아웃, 상태 복원 정합성 검증 선행)
- [ ] [Python-only | review] 승리 런 Ante 2~5 상점 피벗 positive mining 검토
- [ ] [Full-stack] 15 Decks x 8 Stakes 사전 격차 감사: Plasma/Painted/Black/Checkered 특수 규칙 및 b_red 하드코딩 점검 (after: v39a Red Deck Gold 40%+ 방향성 확인 후 감사만 착수, 구현은 방법론 고정 후)
- [ ] [Full-stack] 15 Decks x 8 Stakes 전체 확장
