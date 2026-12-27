# Balatro FSD Backlog Tracker

차기·장기 과제와 발견된 백로그를 추적한다. `MASTER_PLAN.md`는 현재 마일스톤·전략의 단일 소스로 유지하고, 비대화하지 않도록 이 문서에 상태를 기록한다.

## 규칙

- **상태 마커**: `[ ]` 대기 · `[~]` 진행 중 · `[x]` 완료 (+ commit hash)
- **빌드 유형**: `Python-only` (Rust 재빌드 불필요) · `Rust-rebuild` (`_native.abi3.so` 재빌드 및 bit-exact 검증 필요)
- **파일 영역**: `pipeline` · `live` · `train-review` · `test` · `core-infer`
- **선행 조건**: `after: ...` (선행 항목 완료 후 착수)
- **갱신 규칙**: main 머지 완료 시 해당 항목을 `[x]`로 바꾸고 커밋 해시를 기록한다.

## Wave 1 — v39a 안정화 (Python-only)

- [~] [Python-only | pipeline] P0-1/P0-4/P1-1~P1-7 파이프라인 연결·프리셋·감사 수정 (branch: fix/v39-pipeline-wiring-p0)
- [~] [Python-only | live] P0-2/P0-3/P1-8 라이브 카드 타깃·physics_summary·10조커/4소모품·상점 3회 리롤 가드 (branch: fix/live-pointer-card-targets)
- [ ] [Python-only | live] screenwipe 전환 크래시 방어 (after: crash analysis)
- [ ] [Python-only | train] v39a Seg 3..12 확장 학습 및 v38h_seg7 대비 compare_checkpoints --promotion-gate 평가 (after: Wave 1 파이프라인 머지 및 재스모크 PASS)

## Wave 2 — Python 정리·최적화 및 검증망 (Python-only, after: v39a)

- [ ] [Python-only | train-review] 안전 Dead Code #1~#5 (~850줄) 삭제 + P1/P2/P3/P7/P9 핫패스 안전 최적화 (bit-identical 검증)
- [ ] [Python-only | train-review] 레거시 PLR(#6)·pingpong(#7) 대청소 (별도 워크트리, 테스트 동반 정리)
- [ ] [Python-only | test] 공개 상태 1:1 매핑표 + Perturbation/Parity 자동 테스트 구축
- [ ] [Python-only | test] Windows Steam Balatro 리플레이 로그 vs Rust 엔진 점수 Differential 테스트

## Wave 3 — v39b 차기 Rust 빌드 묶음 (Rust-rebuild, after: v39a)

- [ ] [Rust-rebuild | core-infer] H3 인코더 보강 (physics_summary reserved_50..63에 rental_upkeep_total, perishable_expiring_1 추가)
- [ ] [Rust-rebuild | core-infer] R1~R6 bit-exact 안전 최적화 (PhysicsProbeCache::reset_from_base, encode_entity_tokens_into, DiscardScratch 재사용 등)
- [ ] [Rust-rebuild | core-infer + live] 상점 3회 리롤 인위적 상한 해제 (Rust 엔진·Windows 라이브 동시 해제, 무한루프 방어용 상한만 유지)
- [ ] [Python-only | review] B1 SellJoker 전용 필터를 action-agnostic 통계/paired-rollout 게이트로 교체 (0-heuristic 완전 복귀)

## Wave 4 — 중장기 확장 (after: v39b)

- [ ] [Python-only | live] Tier 2 라이브 PIMC 탐색 (애매한 분기점 300~800ms 선택적 롤아웃, 상태 복원 정합성 검증 선행)
- [ ] [Python-only | review] 승리 런 Ante 2~5 상점 피벗 positive mining 검토
- [ ] [Full-stack] 15 Decks x 8 Stakes 전체 확장
