# Rust Optimization, Parity, Integrity & Live UX Audit

- **기준 커밋**: `main` @ `4906fe2`
- **네이티브 바이너리 SHA-256**: `810d6f44490c60d16c97210998a438bf58ba5e7e9a5ee612799b0751828bb313` (`src/balatro_fsd/_native.abi3.so`)
- **감사 모드**: 100% Read-Only 정적 감사 (소스 코드 수정·빌드·학습·MPS 사용·git push 0건)
- **선행 문서(중복 제외)**: `docs/architecture/HARDWARE_UTILIZATION_PROFILE.md`, `docs/architecture/MATH_AND_LIBRARY_AUDIT.md`, `AGENTS.md` §7.1 기각 목록 준수
- **심각도 태그**: `[P0-Integrity]` · `[P1-Perf]` · `[P1-Parity]` · `[P2-Refactor]` · `[OK]`

---

## 0. 총괄 요약

| 영역 | 주요 발견 | 건수 요약 |
|---|---|---|
| **중복 연산 · 힙 할당 · 학습 처리량** (`SUB-RUST-PERF-ALLOC`) | `extra_to_json`(`BTreeMap`/`String`) 매 스텝 생성, `current_run_seed.clone()` 32,768회/cyc, `EntityTokens` 9.78KB 2중 복사 & `ActionMask` 9 `Vec` 재할당, `action_helpers.rs` `BTreeMap`/`Vec<bool>` 중복 계산, `steal_chunk=1` + 128B false sharing, `native_collector.py` 임시 배열 | `[P1-Perf]` 11 / `[P2-Refactor]` 4 / `[OK]` 5 |
| **무결성 · Sim-to-Live 드리프트 · F5 절단** (`SUB-RUST-PARITY-INTEGRITY`) | **`Baseball Card` (`j_baseball`) 3.375× 드리프트 원인은 `vendor/`가 아닌 `src/`(`combat_physics.py`, `player_view_adapter.py`, `balatrobot_adapter.py`)에 있음**. `j_smeared_joker` 키 오타 발견. `crates/` 비테스트 경로 `unwrap()`/`panic!()` **0건**. F5 텔레메트리는 배선 완료, 상점 슬롯 8 cap 시 `vouchers`/`boosters` 관측·마스크 동시 탈락 잔존 | `[P0-Integrity]` 0 / `[P1-Parity]` 6 / `[P2-Refactor]` 3 / `[OK]` 12 |
| **라이브 초저지연 · Overlap PIMC · 테스트 명세** (`SUB-RUST-LIVE-UX-SPEC`) | `AnytimePimcSession` 호출마다 `Py->Value` + 2× `Value::clone` + 2–3× 재직렬화 + 1× 재파싱 + GIL 점유 + `_rayon_threads` 미사용. `json_api.rs` 중복 파싱 및 `physics_summary_json` subset/probe 누락. `live_order.rs` 매 핸드 `Game::new_run`. `#[should_panic]`/`#[ignore]` 테스트 명세 완비 | `[P0-Integrity]` 2 / `[P1-Perf]` 7 / `[P1-Parity]` 2 / `[P2-Refactor]` 1 / `[OK]` 2 |

> **중복 제외 확인**: `HARDWARE_UTILIZATION_PROFILE.md`(Rayon `20->24~28`, `priv_buf`/`phys_summary_buf` `np.ascontiguousarray`, `--profile-collector`, `shared_ring.py` staging copy) 및 `MATH_AND_LIBRARY_AUDIT.md`(`TimeLimit.truncated` GAE 결함, `reward.rs` `inf/inf -> NaN`, `extract.rs` unchecked cast, `sample_stake` rounding, `metrics.rs` SipHash) 항목은 재기재하지 않고 신규 심화 근거와 테스트 명세 위주로 통합했다.

---

## 1. 중복 연산 · 메모리 할당 · 학습 처리량 병목 (`SUB-RUST-PERF-ALLOC`)

### 1.1 전체 발견 목록

| Severity | 위치 (`file:line`) | 분류 | 구체적 근거 | 해결 방향 | Bit-Exact |
|---|---|---|---|---|---|
| `[P1-Perf]` | `crates/balatro-core/src/extract.rs:309-328, 330-351, 366-434, 713`; `crates/balatro-core/src/token_encoder.rs:580-597` | 힙 할당 (`BTreeMap`/`String`) | `extract_joker_ability_fields`가 매 스텝 **모든 조커·상점·바우처·부스터·팩 카드**에 `extra_to_json(&a.extra)`를 호출(`serde_json::Map` + 힙 `String`). 저장소 전체 유일 소비자 `token_encoder.rs:597`은 숫자 합계만 취하고 JSON 트리를 즉시 폐기 | JSON/fixture용 `extra: Option<Value>` 유지 + RL/Eval 전용 `#[serde(skip)] extra_summary_pair: Option<(f64, f64)>`(또는 `extract_snapshot_for_rl_into`)로 `jackdaw_core::card::Extra` 직접 합산 | **0-ULP** |
| `[P1-Perf]` | `crates/balatro-infer/src/hybrid_env/vec_pool.rs:1784` | 힙 할당 (`String::clone`) | `step_env_guarded`가 ~0% 패닉 복구 경로를 위해 **매 스텝 무조건** `env.current_run_seed.clone()` 실행(256×128 = 32,768회/cyc) | `HybridEnvCore`에 재사용 `prev_run_seed: String` 슬롯을 두고 `clear()+push_str()` (warmup 이후 alloc 0) | **0-ULP** |
| `[P1-Perf]` | `crates/balatro-infer/src/hybrid_env/single.rs:589, 939, 1457`; `crates/balatro-core/src/extract.rs:1078, 1084, 1093` | 힙 할당 (9 `Vec`/step) | `step_action_tail`이 `extract_action_mask_and_pointer_mask(g)`로 매 스텝 새 `ActionMask`/`PointerMask`를 할당한 뒤 `:1860-1861`에 덮어씀 (`EvalSlot`은 이미 `_into` 사용). `extract.rs`는 `targets.clone()` 반복 | `:1727` `can_reroll_boss` 불리언을 먼저 읽고 `extract_action_mask_and_pointer_mask_into(g, &mut self.mask, &mut self.pointer_mask)` 사용 | **0-ULP** |
| `[P1-Perf]` | `crates/balatro-infer/src/hybrid_env/single.rs:966, 1492, 1854`; `crates/balatro-infer/src/hybrid_env/vec_pool.rs:2146`; `crates/balatro-core/src/token_encoder.rs:305-315` | 스택/2중 복사 (9.78KB×2) | `EntityTokens`(~9.78KB)를 매 스텝 스택에 새로 0 초기화 후 `self.token` 이동, 다시 `write_token_row`로 NumPy 행에 2중 복사 | `encode_entity_tokens_into(..., &mut self.token)` 적용 + `StepPointerFull`에서 활성 prefix만 0 초기화 / caller 행 버퍼 직접 기록 검토 | **0-ULP** |
| `[P1-Perf]` | `crates/balatro-infer/src/action_helpers.rs:34, 182-183, 277-278, 440, 459, 483-484, 498` | 힙 할당 + 중복 계산 | 매 `SelectingHand`마다 `suit_counts`(4종)/`rank_counts`(13종)용 `BTreeMap`과 `find_straight_draw_mask`용 `Vec<bool>`을 생성하고, `smart_discard_indices` 폴백에서 **재계산** + `play_indices.clone()` | 스택 배열 `[usize; 4]`/`[usize; 13]`/`[bool; 16]` 교체, 1패스 계산 공유, `as_slice()` 차용. **주의**: `BTreeMap` 사전순(`Clubs < Diamonds < Hearts < Spades`) tie-break 엄수 | **0-ULP** |
| `[P1-Perf]` | `crates/balatro-core/src/extract.rs:760-820, 845, 859-865` | 중복 스캔 + 힙 할당 | (a) `AreaId::PLAYING` 순회 후 `gs.areas.deck()` 재순회, (b) `tag_orbital` 유무와 무관하게 `ante.to_string()` 할당, (c) `used_vouchers.sorted_keys()` 임시 `Vec` 할당 | (a) 단일 루프 내 `if area == AreaId::Deck` 병합, (b) `has_orbital_tag` 가드 + 스택 포맷, (c) 임시 `Vec` 없는 iterator 채우기 | **0-ULP** |
| `[P1-Perf]` | `crates/balatro-infer/src/eval_arena/arena.rs:1014, 1038, 1138-1155, 1169` | 매 배치 스레드 생성 | `NativeEvalArenaCore::step_batch_*`가 매 배치마다 `std::thread::scope`로 OS 스레드 재스폰 + 1~3개 `Vec` 재할당 | 재사용 슬롯 버퍼 + 영속 워커 풀(또는 Rayon) 전환 | **0-ULP** |
| `[P1-Perf]` | `crates/balatro-infer/src/hybrid_env/vec_pool.rs:406, 2210` | Work-stealing 단위 | `steal_chunk = 1` 고정 → `256` envs / `20~28` 스레드에서 매 스텝 `next_idx` 128B 캐시라인 바운스 256회 | 2단계 stealing (`chunk=4` 후 tail `chunk=1`) 및 `{1, 2, 4}` 스윕 | **0-ULP** |
| `[P1-Perf]` | `crates/balatro-infer/src/hybrid_env/vec_pool.rs:146-153, 181, 2037, 2074, 2134` | 128B False Sharing | `upstream_panic_resets_atomic`이 `done_mu`/`done_cv`와 인접, `outcomes_buf: Vec<StepOutcome>` 원소 크기가 128B 배수가 아니어 인접 스레드가 동시 기록 시 캐시라인 충돌 | `steal_chunk >= 2~4`로 연속 인덱스 할당 + 필요 시 128B 정렬/스레드 로컬 outcome 병합 | **0-ULP** |
| `[P1-Perf]` | `src/balatro_fsd/training/native_collector.py:1088, 1163, 1224-1227, 1260-1263` | Python/NumPy 임시 할당 | 매 스텝 `astype(uint8)` 2회, 불필요 `np.ascontiguousarray(card_masks_np)`, `astype+ascontiguousarray` 2중, 213KB `ent_bool` 임시 할당, `np.isin(..., np.array(...))` 매 스텝 재생성 | 사전 할당 버퍼 재사용(`out=`), 불필요 `ascontiguousarray` 제거, `pointer_type_counts` O(1) 합산으로 `np.isin` 제거 | **0-ULP** |
| `[P1-Perf]` | `crates/balatro-py/src/eval_arena.rs:343, 456, 493, 584, 637, 699, 826` | GIL 점유 | `write_token_batch_into`, `write_physics_summary_into`, `write_combat_subsets_into` 등이 `py.detach` 없이 GIL 점유 실행 | 슬라이스 검증 직후 순수 Rust 연산을 `py.detach(|| ...)`로 감쌈 | **0-ULP** |
| `[P2-Refactor]` | `crates/balatro-infer/src/eval_arena/slot.rs:329-330, 372, 1234` | Eval 힙 할당 | `extract_snapshot(game)` 재할당 및 `!check_swaps` 분기 `SolverScratch::default()`, `arena.rs:905-912` 슬롯별 `Mutex` 락 | `extract_snapshot_into` 및 슬롯 scratch 재사용 | **0-ULP** |
| `[P2-Refactor]` | `crates/balatro-infer/src/discard_subsets.rs:280-281` | 미세 LUT 중복 | `n <= 8` 핸드에서도 `high_lut`(256엔트리) 상시 생성 | `if n > 8` 조건부 생성 | **0-ULP** |
| `[P2-Refactor]` | `crates/balatro-core/src/token_encoder.rs:594, 1226-1275, 1329` | 문자열 선형 스캔 | `V11_TAROT_KEYS`/`V11_PLANET_KEYS`(34), `V9_DECK_KEYS`(15), `POKER_HAND_NAMES` 선형 비교 및 `[f64; 177]` 값 반환 | `t_rust_step` 내 비중 >3% 시 `match`/`phf` 전환 | **0-ULP** |
| `[P2-Refactor]` | `src/balatro_fsd/training/rollout_buffer.py:522-527, 557-568` | Fancy-index scatter | 10개 토큰 그룹별 스트라이드 복사 및 `float16` 임시 버퍼 | `--profile-collector` 실측 후 layout 개선 검토 | **0-ULP** |
| `[OK]` | `crates/balatro-py/src/vec_env.rs:370-480` | Zero-copy 핫패스 | `step_batch_pointer_full_zero_copy`가 `.to_vec()` 없이 `PyBuffer` 직접 차용 + `py.detach` 수행 | 유지 | N/A |
| `[OK]` | `crates/balatro-infer/src/hybrid_env/vec_pool.rs:109, 146, 149, 2151-2180` | 캐시 패딩 & tail skip | `CachePaddedAtomicUsize`(`#[repr(align(128))]`), `prev_subset_ptrs` 기반 불필요 tail zeroing 생략 | 유지 | N/A |
| `[OK]` | `crates/balatro-infer/src/discard_subsets.rs:323-331, 419-500` | Scratch & `HalfAgg` | 정상상태 `Vec` 할당 제거 | 유지 | N/A |
| `[OK]` | `crates/balatro-infer/src/hybrid_env/single.rs:1455, 1474-1485, 1859` | 스냅샷 swap & 보스 캐시 | `extract_snapshot_into` + `std::mem::swap` + `boss_impact_cache_key` | 유지 | N/A |
| `[OK]` | `crates/balatro-infer/src/hybrid_env/single.rs:1335-1370`; `vec_pool.rs:2106-2124` | 미사용 연산 생략 | `pointer_v1` 경로에서 `obs_v4` 인코딩 및 미사용 `CombatCandidates` 완전 생략 | 유지 | N/A |

### 1.2 순수 성능 최적화 Top 5 (Producer `10.54s → <= 8.5s`, `4,000+ SPS` 목표)

1. **`extra_to_json` (`BTreeMap`/`String`) 제거 — RL/Eval 직접 합산** (`extract.rs:309-434, 713`, `token_encoder.rs:580-597`): 예상 `~300–900ms/cyc` (`+100~350 SPS`), Low 리스크.
2. **`self.token` (9.78KB) & `self.mask`/`self.pointer_mask` (9 `Vec`) in-place 재사용** (`single.rs:939, 966, 1457, 1492, 1854`, `vec_pool.rs:2146`): 예상 `~250–600ms/cyc` (`+80~220 SPS`), Low 리스크.
3. **`action_helpers.rs` 스택 배열/1패스 계산 + `prev_run_seed` 재사용 + `extract.rs` 단일 덱 스캔/`orbital_choices` 가드** (`action_helpers.rs:34, 277-278, 483-484`, `vec_pool.rs:1784`, `extract.rs:760-865`): 예상 `~200–550ms/cyc` (`+60~200 SPS`), Low 리스크 (사전순 tie-break 주의).
4. **2단계 `steal_chunk` (`4 -> 1`) 스윕 + 128B false sharing 완화** (`vec_pool.rs:153, 181, 406, 2037, 2074, 2134, 2210`): 예상 `~150–400ms/cyc` (`hardware.py` Rayon `24~28` 조합 시 상승), Very Low 리스크.
5. **`native_collector.py` 매 스텝 NumPy 임시 할당 제거** (`native_collector.py:1088, 1163, 1224-1227, 1260-1263`): 예상 `~80–250ms/cyc` (`+25~90 SPS`), Very Low 리스크.

*(사전 계측 필수: `--profile-collector` 1-cyc 실행으로 `t_rust_step` vs `t_h2d_pack` vs `t_gpu_fwd` 실측 분해 후 적용)*

---

## 2. 무결성 · Sim-to-Live 드리프트 · F5 절단 (`SUB-RUST-PARITY-INTEGRITY`)

### 2.1 `Baseball Card` (`j_baseball`) `SIM2LIVE_SCORE_DRIFT` 근본 원인 추적

**결론: 원인은 `vendor/jackdaw-balatro/`나 `crates/balatro-solver/`가 아니라 100% Python 라이브 폴백·어댑터(`src/`)에 있다.**

- `[OK]` **Upstream `vendor/jackdaw-balatro/` (read-only)**:
  - `vendor/jackdaw-balatro/crates/jackdaw-data/src/generated.rs:3228-3257`: `j_baseball` (`rarity: Some(3)`, `blueprint_compat: true`, `extra: 1.5`).
  - `vendor/jackdaw-balatro/crates/jackdaw-core/src/joker/batch_c.rs:473-482`: `Kind::OtherJoker`에서 `other != id && g.card(other).center().rarity == Some(2)` 검사 후 `xmult_mod(1.5)` (debuffed Uncommon 포함, 원본 Lua `state_events.lua:858-945`/`card.lua:3396-3408` 일치).
  - `vendor/jackdaw-balatro/crates/jackdaw-core/src/scoring.rs:517-575`: Foil/Holo → `JokerMain` → `OtherJoker`(Blueprint/Brainstorm 복사 가능) → Polychrome 순서 정확 일치.
- `[OK]` **Rust 학습/평가 솔버 (`crates/balatro-solver/src/combat.rs:93, 518-545`)**: `step_in_place(&Action::PlayHand)`로 `jackdaw_core::Game::evaluate_play()`를 직접 호출하므로 Rust 시뮬레이션 점수는 정확함.
- `[P1-Parity]` **라이브 드리프트 직접 원인 (`src/balatro_fsd/strategy/combat_physics.py:445-493`, `src/balatro_fsd/bridge/player_view_adapter.py:809-890`)**:
  - `rl_policy.py:886`이 Python `evaluate_hand_subset`을 호출하나 rarity 테이블과 `OtherJoker` 패스가 **전무**.
  - `player_view_adapter.py`의 `_joker_functional_stats`도 스칼라 `extra = 1.5`를 읽지 못해 `x_mult_val = 1.0` 유지.
  - 결과적으로 Uncommon 3장 보유 시 라이브 예측 `1.0×` vs 실제 `1.5³ = 3.375×` → `SCORE_DRIFT_RATIO = 3.0` (`src/balatro_fsd/live/anomaly_logger.py:59, 73, 1853-1960`) 초과로 `CODE_SIM2LIVE_SCORE_DRIFT` 발동.
- `[P1-Parity]` **오도하는 고정 힌트 (`src/balatro_fsd/bridge/balatrobot_adapter.py:472, 1952-1961`)**: `j_baseball`에 Uncommon 수와 무관하게 고정 `1.5×` 힌트를 부여 (0장 시 과대, ≥2장 시 과소).
- `[P2-Refactor]` **`crates/balatro-core/src/extract.rs:205-265`**: 동일하게 스칼라 `extra` 미추출로 `j_baseball.x_mult_val = 1.0` (Rust `evaluate_subset` 채점에는 영향 없음).

### 2.2 고점 도파민 콤보 & 특수 덱 패리티 매트릭스 (vs Balatro Lua IEEE 754 `f64`)

| 메커니즘 | `vendor/jackdaw-balatro/` | `crates/` | `src/` (`combat_physics.py` / `player_view_adapter.py`) | 상태 / 근거 |
|---|---|---|---|---|
| IEEE 754 `f64` 연산 | `lua.rs:53-98` (SSE NaN 비트 정합) | 직접 호출 | Python `float` | `[OK]` |
| `j_baseball` | `batch_c.rs:473-482`, `scoring.rs:554-570` | `combat.rs:93, 518-545` | **누락** | `[P1-Parity]` |
| `j_sock_and_buskin` / `j_hack` / `j_dusk` / `j_selzer` / `j_hanging_chad` / `j_mime` | `batch_a.rs:45-54`, `batch_c.rs:416-467` | 직접 호출 | **전부 누락** | `[P1-Parity]` `combat_physics.py:415-493` |
| Red Seal / Glass (`×2`) / Steel (`×1.5`) | `scoring.rs:344-346, 429-462` | 직접 호출 | 반영 완료 | `[OK]` `combat_physics.py:421-442` |
| Lucky (`+20` mult / `$20`) | `card.rs:1028-1039, 1076-1096` | 직접 호출 | **누락** | `[P1-Parity]` `combat_physics.py:424-430` |
| Blueprint / Brainstorm 복사 | `joker/mod.rs:301-323` (cycle guard 포함) | `combat.rs:91-92` | Burglar 외 **누락** | `[P1-Parity]` `combat_physics.py:445-493, 955-957` |
| **Smeared Joker 키 오타** | `"j_smeared"` (`generated.rs:3888`) | `J_SMEARED` | **`"j_smeared_joker"` 오타** | `[P1-Parity]` `combat_physics.py:386` |
| Spectrals (`ectoplasm`/`hex`/`ankh`/`cryptid`/`deja_vu`/`immolate`/`soul`) | `run.rs:38-55, 116-123, 155-186`; `hand.rs:60-66, 111-135, 245-261` | 직접 호출 | 상태 수신 전용 | `[OK]` (`run.rs:48, 167`는 `legal.rs` 보호 의존) |
| Plasma (`b_plasma`) / Green (`b_green`) / Erratic / Black | `tags.rs:342-349`, `scoring.rs:580-585, 658`, `run.rs:355-469` | `boss.rs:137`, `discard.rs:223` | `player_view_adapter.py:1498, 1599-1605` **정확 `b_*`만 비교** | `[P1-Parity]` |

### 2.3 `token_encoder.rs` F5 Silent Truncation & 상점 Overflow

- `[OK]` **텔레메트리 배선 완료**: `token_encoder.rs:853-876, 1314`에서 `tokens.truncation[group] += 1` 기록 후 `single.rs:218, 1511, 1916` → `vec_pool.rs:169, 533-535` → `vec_env.rs:1127-1128` → `native_collector.py:1504, 1537` → `ppo_trainer.py:6663, 7549-7573` (`repr_health.py:838-951`) 및 `eval_arena`/`json_api.rs:217`까지 전 구간 연결됨.
- `[P1-Parity]` **관측 + 액션 마스크 이중 손실 잔존**:
  - `GROUP_MAX_SLOTS = [16, 10, 4, 8, 5, 1, 1, 1, 1, 1]` (`token_encoder.rs:49`, `pointer.rs:59-67`).
  - 상점 채움 순서 `shop_items -> shop_vouchers -> shop_boosters` (`token_encoder.rs:1441-1449`, `token_encoder.py:1502-1507`).
  - 합계 `> 8` 시 `slot >= 8`의 **바우처·부스터 및 `physics.shop_delta_*` 힌트 탈락** (`token_encoder.rs:1425`), 동시에 `pointer.rs:242-298` / `action_map.rs:483, 553, 561`에서 **선택 자체 불가**.
  - **권장**: `v11`은 bit-exact 보존을 위해 동결하고, `v12` 단일 리빌드에서 바우처/부스터 전용 슬롯 예약(또는 `SHOP_MAX_SLOTS 8->10` warm-start 패딩)과 함께 `shop_items`가 바우처/부스터를 밀어내지 않도록 우선순위를 재설계.

### 2.4 코드 무결성 점검

- `[OK]` `crates/balatro-{py,core,infer,solver}/src/` 비테스트 경로 `panic!`/`unwrap()`/`todo!`/`unimplemented!` **0건** (4건 모두 `#[cfg(test)]`). Mutex poison 복구 및 `buf.rs:85-130` 안전 검증 양호.
- `[P2-Refactor]` `crates/balatro-infer/src/live_order.rs:604-606`: `.or(Some(cur)).expect(...)` → `.unwrap_or(cur)` 정리 가능.
- `[P2-Refactor]` `crates/` ↔ `src/` 간 중복 규칙 테이블(`j_baseball`, `j_smeared`, `b_plasma`/`b_green`): `combat_physics.py`/`balatrobot_adapter.py`의 모든 조커 키가 `crates/balatro-core/src/vocab.rs`에 실재하는지 검증하는 패리티 테스트 도입 권장.

---

## 3. 라이브 초저지연 · Overlap PIMC · 실행 가능한 Rust 테스트 명세 (`SUB-RUST-LIVE-UX-SPEC`)

### 3.1 라이브 추론 지연 분해 & 병목 (목표 `p95 <= 15~20ms`)

| Severity | 구간 | 위치 (`file:line`) | 현재 오버헤드 | GIL | 개선 방향 |
|---|---|---|---|---|---|
| `[P1-Perf]` | `AnytimePimcSession` Py→Rust dict 변환 | `crates/balatro-py/src/anytime_pimc.rs:175-232, 274-279` | continuation 청크 호출마다 전체 dict→`Value` 재귀 변환 | **점유** | `prepare()` 핸들로 사전 파싱 분리 |
| `[P1-Perf]` | `AnytimePimcSession` 2× clone + 2–3× 직렬화 + 1× 재파싱 | `crates/balatro-infer/src/anytime_pimc.rs:367, 508-537, 670-692, 968`; `closed_loop_pool.rs:159-160` | cache hit 포함 매 호출마다 2× deep `Value::clone` + `to_string` + `from_str` + `to_vec` | 해제 | `PublicSnapshot::from_view(view)` 직접 전달, 문자열 왕복 제거 |
| `[P1-Perf]` | `AnytimePimcSession` 단일 스레드 실행 | `crates/balatro-infer/src/anytime_pimc.rs:319-336, 399-460` | `_rayon_threads` 검증만 하고 **미사용(폐기)** | 해제 | 청크 내 결정론적 Rayon fan-out |
| `[P1-Perf]` | `json_api.rs` 중복 파싱 & GIL 점유 | `crates/balatro-py/src/json_api.rs:135-287`; `rl_policy.py:122`; `joker_reorder.py:82` | 결정당 `json.dumps` 2회 + `serde_json::from_str` 2~5회 | **점유** | 단일 `encode_live_frame_json` + `py.detach` |
| `[P1-Perf]` | `LivePimcController` 2중 직렬화/파싱 | `src/balatro_fsd/strategy/live_pimc.py:130-149, 549-560`; `crates/balatro-py/src/closed_loop_pool.rs:334-368` | `public_view_digest` + `_search` 2회 `json.dumps`, `create_snapshot_task` 내 GIL 점유 | **점유** | `py.detach` + 단일 파싱 |
| `[P1-Perf]` | `live_order.rs` 매 핸드 `Game::new_run` | `crates/balatro-infer/src/live_order.rs:245-251, 514-516` | 매 전투 프레임 템플릿 `Game` + `SolverScratch` + `PlaySubsets` 재할당 | **점유** | thread-local/재사용 템플릿 `Game` & scratch + `py.detach` |
| `[P1-Parity]` | `physics_summary_json` subset/probe 누락 | `crates/balatro-py/src/json_api.rs:248-255` | `PlaySubsets::default()` / `ProbePhysicsDetail::default()` 전달 | **점유** | 통합 `encode_live_frame_json`에서 실제 계산값 주입 |
| `[P1-Perf]` | 라이브 추론 경로 Python 인코딩 | `src/balatro_fsd/strategy/rl_policy.py:865-916` | Python 루프로 subset/probe/token 인코딩 수행 | GIL | Rust 통합 인코더로 이관 |
| `[OK]` | `EntityTokens` 스택 레이아웃 / `_into` / `buf.rs` 검증 | `token_encoder.rs:305-316, 1299-1315`; `buf.rs:21-116` | zero-alloc `_into` 및 안전성 검증 완비 | - | 유지 |

### 3.2 차기 단일 Rust 리빌드 실행 가능 테스트 명세

현재 `crates/` 내 `#[should_panic]`는 0건, `#[ignore]`는 1건(`public_reseed_bench.rs:98`). 아래 명세를 그대로 추가한다.

| 구분 | 대상 테스트 파일 | `fn` 이름 | 관련 `file:line` | 핵심 단언 / 계약 | Severity |
|---|---|---|---|---|---|
| `#[should_panic]` | `crates/balatro-infer/src/hybrid_env/tests.rs` | `timelimit_truncated_must_preserve_pre_reset_obs_for_bootstrap` | `single.rs:1885-1905`; `native_collector.py:543-548` | `max_steps=0`, `compute_obs_v4=false`, `auto_reset=true`에서 `out.truncated && !out.done`일 때 `out.terminal_obs.is_some()` 단언 (현재 실패 → pre-reset 토큰/V 캡처 구현 후 해제) | `[P0-Integrity]` |
| `#[should_panic]` | `crates/balatro-infer/src/eval_arena/tests.rs` | `eval_arena_card_used_bounded_by_picks_plus_generated` | `metrics.rs:108-112, 205-214`; `slot.rs:1178-1182`; `arena.rs:1441-1485` | 직접 생성 사용 소모품(`picks=0`) 후 `used <= picks + generated` 단언 (현재 `card_generated` 부재로 실패) | `[P0-Integrity]` |
| `#[should_panic]` | `crates/balatro-infer/src/eval_arena/tests.rs` | `eval_arena_joker_picks_bounded_by_offers_plus_generated` | `metrics.rs:108-110, 195-207`; `arena.rs:1441-1465` | Judgement/Soul 경로 `picks <= offers + generated` 단언 | `[P1-Parity]` |
| `#[test]` / `#[should_panic]` | `crates/balatro-infer/src/live_order.rs` (`mod tests`) | `baseball_card_sim_to_live_uncommon_xmult_parity` | `vocab.rs:22`; `live_order.rs:58-98, 245-310, 716-733` | `j_baseball` + Uncommon 2~3장(`2.25×` / `3.375×`)에서 `solve_combat_with_subsets_opt` vs `joker_reorder_from_snapshot` 점수 오차 `< 1e-6` | `[P1-Parity]` |
| `#[ignore = "BACKLOG: ..."]` | `crates/balatro-core/tests/public_reseed_bench.rs` | `hot_loop_encode_alloc_ceiling` | `extract.rs:542-567`; `token_encoder.rs:1299-1315` | warmup 500 + 2,000회 호출 시 `encode_entity_tokens_into` 정상상태 alloc `== 0`, `extract_snapshot_into` 상한 검증 | `[P1-Perf]` |
| `#[ignore = "BACKLOG: ..."]` | `crates/balatro-py/tests/zero_copy_contract.rs` | `pyo3_zero_copy_buffer_contract` | `buf.rs:21-116`; `closed_loop_pool.rs:90-137`; `vec_env.rs:180, 310-313` | NumPy `ctypes.data` 포인터 불변, 겹침/비연속/dtype 오류 시 `PyValueError` fail-fast 검증 | `[P2-Refactor]` |
| `#[ignore = "BACKLOG: ..."]` | `crates/balatro-core/tests/live_encode_bench.rs` | `live_encode_pipeline_p95_latency_budget` | `json_api.rs:192-287`; `live_order.rs:505-565`; `anytime_pimc.rs:355-485` | 단일 프레임 파싱+인코딩+보스 임팩트+재정렬 `p95 <= 5.0ms`, PIMC continuation chunk `p95 <= 15.0ms` | `[P1-Perf]` |

---

## 4. 승인 즉시 착수 가능한 차기 단일 Rust 리팩터링·PGO 리빌드 실행 계획표

> **선행 조건**: MPS 파일럿 종료 후 별도 워크트리에서 **단일 Rust PGO 리빌드 사이클**로 묶어 `verify_bit_exact_256x128.py` (20/20 SHA-256), `verify_solver_signoff.py` (`STATIC_GATE=PASS`), `cargo test --workspace` (기본 OFF & `--features legacy-heuristic`), `otool -L` clean 게이트를 1회 통과한다. (`AGENTS.md` §7.1 기각 항목 미포함, `panic = "unwind"` 및 `vendor/jackdaw-balatro/` 불변 엄수.)

| 순서 | 작업 항목 | 수정 파일 | 예상 SPS / 지연 / 정확도 이득 | bit-exact 영향 여부 | 리스크 |
|---:|---|---|---|---|---|
| **0** | 1-cycle `--profile-collector` 계측(코드 변경 0) + `#[should_panic]`/`#[ignore]` 테스트 골격 추가 | `crates/balatro-infer/src/{hybrid_env/tests.rs, eval_arena/tests.rs, live_order.rs}`, `crates/balatro-core/tests/{public_reseed_bench.rs, live_encode_bench.rs}` | `t_rust_step` vs `t_h2d_pack` vs `t_gpu_fwd` 실측 확정 + 과학적 계약 명목화 | 없음 (0-ULP) | 매우 낮음 |
| **1** | **Python 즉시 패치 (Rust 리빌드 불필요)**: `combat_physics.py` `j_smeared` 오타 수정·`j_baseball` rarity/`OtherJoker` 반영, `balatrobot_adapter.py` 고정 `1.5×` 제거, `player_view_adapter.py` 덱 이름 정규화, `native_collector.py` 임시 배열 제거 | `src/balatro_fsd/strategy/combat_physics.py`, `src/balatro_fsd/bridge/{balatrobot_adapter.py, player_view_adapter.py}`, `src/balatro_fsd/training/native_collector.py` | **`Baseball Card` 3.375× 드리프트 즉시 해소**, Smeared 복구, producer `~80–250ms/cyc` 단축 (`+25~90 SPS`) | 없음 (Rust 미수정) | 낮음 |
| **2** | **Hot-Loop 할당 제거 묶음**: `extra_to_json` RL 경로 우회 + `self.token`/`self.mask`/`self.pointer_mask` `_into` 재사용 + `prev_run_seed` 재사용 + `action_helpers.rs` 스택 배열/1패스 + `extract.rs` 단일 덱 스캔/`orbital_choices` 가드 | `crates/balatro-core/src/{extract.rs, token_encoder.rs}`, `crates/balatro-infer/src/{hybrid_env/single.rs, hybrid_env/vec_pool.rs, action_helpers.rs}` | **Producer `~750–2,050ms/cyc` 단축 (`+240~770 SPS`)** — 10.54s → ~8.5~9.8s | **0-ULP 보존** (20/20 SHA-256 필수 검증; `BTreeMap` 사전순 tie-break 엄수) | 낮음 |
| **3** | **Rayon / Work-Stealing & GIL 정리**: `steal_chunk` 2단계(`4->1`) 스윕 + 128B false sharing 완화 + `eval_arena.rs` `py.detach` + `eval_arena/arena.rs` 영속 버퍼/풀 + `live_order.rs` 재사용 템플릿 & `.unwrap_or(cur)` | `crates/balatro-infer/src/{hybrid_env/vec_pool.rs, eval_arena/arena.rs, eval_arena/slot.rs, live_order.rs}`, `crates/balatro-py/src/eval_arena.rs` | **`~150–400ms/cyc` 추가 단축** (`hardware.py` Rayon `24~28` 병행 시 **4,000+ SPS / ≤8.5s** 도달), 라이브 재정렬 alloc 제거 | **0-ULP 보존** (20/20 SHA-256) | 매우 낮음 |
| **4** | **라이브 초저지연 통합 API & Overlap PIMC**: `AnytimePimcSession::prepare()`(2× clone/2–3× 재직렬화 제거) + 결정론적 Rayon 청크 병렬화 + `encode_live_frame_json` (`py.detach`, `physics_summary` subset/probe 반영) | `crates/balatro-infer/src/{anytime_pimc.rs, closed_loop_pool.rs}`, `crates/balatro-py/src/{anytime_pimc.rs, closed_loop_pool.rs, json_api.rs, lib.rs}` | 라이브 JSON 파싱 2~5회 → **1회**, Overlap PIMC 청크/폴백 **`p95 <= 15~20ms` 달성 여력 확보** | 없음 (신규 additive API, 기존 `HybridVecEnv` 미접촉) | 낮음~중간 |
| **5** | **무결성·텔레메트리 계약 해소**: (a) `TimeLimit.truncated` pre-reset obs/tokens 캡처, (b) `eval_arena` `card_generated` 카운터 분리(`used <= picks + generated`), (c) `reward.rs` `is_finite()` 가드, (d) `metrics.rs` `FxHashMap` | `crates/balatro-infer/src/{hybrid_env/single.rs, hybrid_env/reward.rs, eval_arena/metrics.rs, eval_arena/slot.rs, eval_arena/arena.rs}` | truncated bootstrap 오염 차단, 카드 보존 항등식 성립, `inf/inf -> NaN` 차단 | (b)(c)(d) 0-ULP / (a) truncated 경로 변경 시 baseline 재고정 확인 | 중간 |
| **6** | **단일 PGO 리빌드 & 전수 검증** (+ 후속 `v12` F5 상점 슬롯 8→10 / 바우처·부스터 예약 별도 검토) | 빌드/검증만 (`_native.abi3.so` 갱신) | 20/20 bit-exact + `STATIC_GATE=PASS` + `cargo test` 양쪽 feature + `otool -L` + `live_encode_pipeline_p95_latency_budget` 실측 | 기준선 확정 | 낮음 |
