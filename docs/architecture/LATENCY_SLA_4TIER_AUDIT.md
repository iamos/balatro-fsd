# 4-Tier Latency SLA Audit & Additive Schema Design (`LATENCY-4TIER-AUDIT`)

- **기준 커밋**: `main` @ `4906fe2` (`merge: V42 card-set telemetry allowlist fix`; 이후 `846dfef`는 V42 Python 아키텍처 주춧돌 병합)
- **감사 모드**: 100% Read-Only 정적 감사 및 설계 (소스 코드 수정·빌드·학습·MPS 사용·git push 0건)
- **보안/경로 규칙**: 저장소 상대 경로만 사용 (개인 절대 경로·호스트명·IP 없음)
- **공식 4계층 지연 예산 기준**:
  - **Tier 1 — 상태 읽기 / 브리지 RPC (`Exporter -> Python`)**: 목표 `p95 <= 2~5ms`
  - **Tier 2 — 단일 스텝 순수 추론 (`_native` 인코딩 + `TokenTransformer` forward + 마스킹, non-search)**:
    - 하드 안전 게이트: `p95 <= 100ms` (기존 고정 SLA 불변)
    - 라이브 체감 목표: `p95 <= 15~20ms`
  - **Tier 3 — `Overlap PIMC` 탐색 (Tier 2와 엄격히 분리)**:
    - background `compute`와 사용자 노출 `unhidden stall` 분리 측정
    - 목표: 노출 stall `p95 <= 20~30ms`, deadline 초과 시 즉시 폴백률 추적, `refused == 0`
  - **Tier 4 — 체감 카지노 템포 (`Action-Barrier & Boundary`, `dispatch -> ack -> next ready`)**:
    - 일반 전투·상점·팩 액션 debounce `0ms`
    - `SelectBlind`/`SkipBlind` 경계 `60ms / cap 80ms`

---

## 1. 계층별 현재 계측 코드 전수 매핑

상태 표기: `[완전 계측]` / `[부분 계측]` / `[혼합 왜곡]` / `[누락]`

| Tier | 세부 구간 / 지표 | 상태 | 근거 (`file:line`) | 실제 JSON / JSONL 필드명 | 타이머 시작 → 종료 경계 | 비고 |
|---|---|---|---|---|---|---|
| **Tier 1** | Lua exporter `serialize` + `encode_json` + TCP `send` | `[누락]` | `mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:4750-4760, 4915-4938, 5039-5080` | 없음 (`diag`는 `timestamp`, `fps`, `lua_kb`만 보유) | 타이머 없음 (`now_seconds()`는 throttle/heartbeat용) | `export_ms`/`send_ms` 계측 미구현 |
| **Tier 1** | Python `companion_stream` 수신·UTF-8 디코드·JSON 파싱 | `[누락]` | `src/balatro_fsd/bridge/companion_stream.py:137-245, 795-805` | 없음 (`_last_frame_monotonic`만 존재) | 타이머 없음 | TCP 대기 vs 파싱 vs 큐 대기 분리 불가 |
| **Tier 1** | `LiveStateSource.fetch()` (exporter resync/translate/RPC fallback) | `[혼합 왜곡]` | `scripts/run_balatrobot_agent.py:5370-5485`; `src/balatro_fsd/bridge/live_state_source.py:890-940, 1003-1055, 1360-1495` | `gamestate_rpc_ms` (`:5327, 5485, 8258`), `rpc_ms` (`:8257`) | `t_gs0 = time.perf_counter()` → `fetch()` + `_pace_auto_state_poll()` + `_repair_fake_exporter_game_over()` | polling sleep, `IN_FLIGHT_RETRY_SLEEP_S=0.01s`, resync, `PlayerViewAdapter.translate()`가 혼입 |
| **Tier 1** | Exporter → Python 단방향 lag (`exporter_ts -> recv_ts`) | `[누락]` | `BalatroFSD_Exporter.lua:4867-4875`; `companion_stream.py:800` | 없음 | 없음 | wire에 monotonic seq/timestamp 미포함 |
| **Tier 2** | 라이브 순수 추론 (`probe`+`subset`+`encode`+`model`+`mask`) | `[부분 계측]` | `src/balatro_fsd/strategy/rl_policy.py:849-891, 936-1023, 1069-1086, 1256-1270` | `ActionDecision.latency_ms`, `last_timing_info.{probe_ms, subset_ms, model_ms}`, JSONL `probe_ms`, `subset_ms`, `model_ms` (`run_balatrobot_agent.py:8254-8256`) | `_decide_impl` 내부 구간별 `perf_counter()` | `encode_hybrid_obs_and_mask`, `encode_entity_tokens`, `_boss_impact_for_snapshot`, `_collect_pimc_candidates` 개별 키 없음; GPU `.synchronize()` 없음 |
| **Tier 2** | 라이브 `infer_ms` 래퍼 | `[혼합 왜곡]` | `scripts/run_balatrobot_agent.py:6777-7144` | `infer_ms`, `inference_ms` (`:5326, 7144, 8260`) | `t_inf0` → probe + (`overlap_scheduler`/`live_pimc`/`policy.decide`) + `amber_acorn_tracker` | **Tier 2와 Tier 3(`live_pimc`/`overlap_scheduler`) 합산**; `SLOW_INFER_THRESHOLD_MS=500.0` (`anomaly_logger.py:57`) |
| **Tier 2** | 오프라인 Arena `eval_token_transformer.py` | `[혼합 왜곡]` | `scripts/eval_token_transformer.py:521-578, 1412-1643`; `crates/balatro-infer/src/eval_arena/arena.rs:1011-1012, 1134-1135, 1220-1225, 1569-1572` | `latency_p50_ms`, `latency_p95_ms`, `latency_p99_ms`, `latency_mean_ms` (`mean_decision_latency_ms`), `sla.latency_p95_ms` | `t_dec` → forward + NaN/Inf + sample + GPU→CPU + Python subset 루프 + `oneshot`/`val_cal`/`repr`/`dye`/postmortem | **`k≈38~57` 배치 전체 wall time**을 단일 결정 지연처럼 기록, `_native` 인코딩은 바깥, 진단 콜렉터는 안쪽 |
| **Tier 2** | 승격/비교 SLA 게이트 | `[혼합 왜곡]` | `src/balatro_fsd/eval/promotion_stats.py:23, 466-468`; `promotion_gate.py:588-633`; `checkpoint_compare.py:396-428`; `two_stage_window.py:496-526` | `SAFETY_LATENCY_P95_SLA_MS=100.0`, `latency_p95_ms`, `sla.{name, budget_ms, observed_ms, passed}` | Arena 요약 `latency_p95_ms` 소비 | 단일 스칼라 `<=100.0`만 검증 |
| **Tier 2/3** | `eval_shop_search.py` / `eval_closed_loop_search.py` | `[부분 계측]` | `scripts/eval_shop_search.py:1554-1559`; `scripts/eval_closed_loop_search.py:1144, 1378-1410, 1629, 1843-1853` | `search_latency_p50/p95/max_ms`, `search_budget_ms` | `eval_closed_loop_search.py`만 검색 전용 분리 | `eval_shop_search.py`는 검색 전용 키 누락 |
| **Tier 3** | Rust `AnytimePimcSession` compute | `[부분 계측]` | `crates/balatro-infer/src/anytime_pimc.rs:84-85, 295-296, 468-485` | Rust struct `elapsed_ms`, `call_elapsed_ms` | `Instant::now()` → chunk 루프 종료 | Rust는 계산하나 **`overlap_scheduler.py:1515-1565` `_collect_result()`가 미추출·폐기** |
| **Tier 3** | `OverlapPimcScheduler` overlap vs stall vs fallback | `[부분 계측]` | `src/balatro_fsd/live/overlap_scheduler.py:865-918, 1660-1700, 1730-1985`; `scripts/run_balatrobot_agent.py:1759-1820, 4068-4080, 6915-7025` | `anim_overlap_ms`, `dwell_pad_ms`, `overlap_pimc_status`, `overlap_pimc_fallback_reason`, `overlap_pimc_join_wait_ms` | `join_wait_ms`: `anim_idle` 진입 → wait/join 완료 | `compute_total_ms` 누락, `p50/p95/p99`·`fallback_rate` 집계 없음, `pending_elapsed_ms`는 timeout 시에만 기록(`:6993`) |
| **Tier 3** | 동기 `LivePimcController` (`live_pimc.py`) | `[혼합 왜곡]` | `src/balatro_fsd/strategy/live_pimc.py:345-455`; `scripts/run_balatrobot_agent.py:7100-7115` | `pimc_ms`, `pimc_status`, `pimc_candidates`, `pimc_worlds` | baseline forward + 후보 추출 + digest + JSON 직렬화 + pool 실행 | Tier 2 + 직렬화 + Tier 3 합산 (`result.latency_ms = elapsed_ms` 덮어쓰기 `:451`) |
| **Tier 4** | 액션 RPC (`action_rpc_ms`) | `[부분 계측]` | `scripts/run_balatrobot_agent.py:7840-8166` | `action_rpc_ms`, `rpc_ms`, `ui_retry_wait_ms` | `begin_dispatch()` → `exec_commands` 종료 | `dispatch->ack`와 `ui_retry` 대기/2-command 미분리 |
| **Tier 4** | Action-Barrier hold/debounce | `[누락]` | `src/balatro_fsd/bridge/action_barrier.py:49-52, 703-755, 780-810, 902-960, 1005-1025`; `run_balatrobot_agent.py:7404-7490` | 구조화 JSONL 없음 (문자열 로그 `elapsed_ms=...`만 존재) | `pre_dispatch_debounce_remaining_s()` | `pre_dispatch_hold_ms`, `debounce_sleep_ms`, `commit_ms`, `settle_ms` 미저장 |
| **Tier 4** | 전체 턴 템포 (`dispatch -> ack -> next ready`) | `[누락]` | `scripts/run_balatrobot_agent.py:5368, 8261-8263`; `action_barrier.py:815-850, 1090-1145` | `step_total_ms` (단일 루프 반복만) | `t_step0 -> _append_jsonl` (`mark_dispatched()` 직전) | normal vs `SelectBlind`/`SkipBlind` 경계 분리 없음 |
| **공통** | `telemetry_sanity.py` 지연 검증 | `[누락]` | `src/balatro_fsd/diagnostics/telemetry_sanity.py:1-167` | 없음 | finite 및 `[0,1]` 비율 검사만 | ms 음수/이상치/`p50<=p95<=p99` 검증 없음 |
| **공통** | `live_log_rotator.py` 스키마 | `[부분 계측]` | `src/balatro_fsd/bridge/live_log_rotator.py:560-605` | 4개 ms 키 정규화 + `record.update(remaining)` | - | `latency_tiers` additive dict는 코드 변경 없이 pass-through 가능 |

---

## 2. 혼합 · 오염 · 사각지대 진단

### 2.1 핵심 혼합 왜곡 & 사각지대 Top 3
1. **Arena `latency_p95_ms` 배치/진단 혼입 (`eval_token_transformer.py:1412-1643`, `arena.rs:1569-1572`)**: `k≈38~57`개 슬롯 전체 배치 시간에 오프라인 진단(`repr`/`dye`/`oneshot`/`val_cal`/postmortem)까지 포함되어 있으나 Rust 출력 키 이름은 `mean_decision_latency_ms`로 되어 있고, 정작 `_native` 인코딩(`:1330-1411`)과 GPU `.synchronize()`는 바깥에 빠져 있습니다.
2. **라이브 `gamestate_rpc_ms` / `infer_ms` / `action_rpc_ms` 합산 오염 (`run_balatrobot_agent.py:5370-5485, 6777-7144, 7840-8166`)**: polling sleep·resync·`live_pimc`·`overlap_scheduler`·`ui_retry`가 단일 스칼라에 섞여 있어 Tier 1/2/3/4 병목을 분리할 수 없습니다.
3. **Overlap PIMC `compute` 폐기 & Action-Barrier 구조화 필드 부재 (`overlap_scheduler.py:1515-1565`, `action_barrier.py:703-1025`)**: Rust `AnytimePimcResult.elapsed_ms`가 Python `_collect_result()`에서 버려지고, `pre_dispatch_hold_ms`/`debounce_sleep_ms`/`commit_ms`/`settle_ms` 및 `normal` vs `blind_boundary` 구분이 JSONL에 전혀 없습니다.

### 2.2 미계측 공백 8종
1. Lua Exporter `serialize`/`encode_json`/`send` 시간 (`BalatroFSD_Exporter.lua`)
2. Wire 단방향 지연 (`exporter_ts -> recv_ts`)
3. JSON 직렬화/파싱 (`companion_stream.py:150, 191`, `live_state_source.py:1035`, `live_pimc.py:124-142, 513`, `run_balatrobot_agent.py:1618`)
4. Python GIL / `_session_lock.acquire()` 대기 (`overlap_scheduler.py:1375`)
5. 소켓/폴링/sleep 대기 (`_pace_auto_state_poll()`, `IN_FLIGHT_RETRY_SLEEP_S=0.01s`)
6. Action-Barrier 생명주기 대기 (`hold`/`debounce`/`commit`/`settle`, normal vs blind 경계)
7. 오프라인 `_native` 인코딩 & H2D (`eval_token_transformer.py:1330-1411`)
8. 명시적 GPU `.synchronize()` (`eval_token_transformer.py`, `rl_policy.py`, `live_pimc.py` 전 구간 0건)

### 2.3 저장소 내 실제 실측치 (Read-Only)

#### A. 오프라인 Arena Eval JSON (`k ≈ 38~57` 배치 wall time — Tier 2 `k=1` 아님!)

| 아티팩트 경로 | `games` | `batch_decisions` | `batch_mean_size` | `elapsed_s` | `p50_ms` | `p95_ms` | `p99_ms` | `mean_ms` | `sla.passed` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `artifacts/v42_gate_lr_pilot/balance_gate_highlr/eval_entity_token_v42_balance_gate_highlr_seg1_gold500.json` | 500 | 1483 | 56.35 | 76.97 | 30.2566 | 31.7215 | 34.3753 | 27.4209 | `True` |
| `artifacts/v42_gate_lr_pilot/balance_gate_highlr/eval_entity_token_v42_balance_gate_highlr_seg1_white100.json` | 100 | 332 | 43.31 | 13.66 | 24.3219 | 33.4175 | 35.3882 | 22.0577 | `True` |
| `artifacts/v42_r3_pilot/balance_gate_decoupled/eval_entity_token_v42_balance_gate_decoupled_seg2_gold500.json` | 500 | 1435 | 57.27 | 74.02 | 29.9962 | 31.0011 | 33.9088 | 27.4550 | `True` |
| `artifacts/v42_r3_pilot/balance_gate_decoupled/eval_entity_token_v42_balance_gate_decoupled_seg2_white100.json` | 100 | 385 | 37.99 | 14.61 | 19.8510 | 32.6636 | 35.3109 | 19.8293 | `True` |
| `artifacts/v42_readout_ab/balance_gate/eval_entity_token_v42_balance_gate_seg2_gold500.json` | 500 | 1513 | 56.08 | 76.11 | 29.9305 | 30.9636 | 33.8200 | 26.8691 | `True` |
| `artifacts/v42_readout_ab/direct_pool_replace/eval_entity_token_v42_direct_pool_replace_seg2_gold500.json` | 500 | 1440 | 54.05 | 70.37 | 29.9223 | 31.2040 | 33.8053 | 26.1111 | `True` |
| `artifacts/eval_entity_token_v38h_seg12_gold500.json` | 500 | 1307 | 56.84 | 54.54 | 27.9016 | 28.9408 | 31.6462 | 25.3115 | `None` |
| `artifacts/eval_entity_token_v38h_seg12_white100.json` | 100 | 291 | 42.68 | 10.17 | 22.3340 | 31.4760 | 32.9718 | 20.2557 | `None` |

#### B. 라이브 JSONL 샘플 (`artifacts/live_logs/*.jsonl`, 20개 파일, 27 rows — 스모크/PIMC OFF 다수)

| 필드 | `n` | `min` (ms) | `median` (ms) | `max` (ms) | 비고 |
|---|---:|---:|---:|---:|---|
| `gamestate_rpc_ms` | 27 | 0.35 | 1.31 | 129.77 | Max에 poll/resync/fallback 혼입 가능 |
| `infer_ms` | 27 | 0.05 | 0.10 | 8.84 | mock/fast-path 표본 |
| `action_rpc_ms` | 26 | 0.00 | 0.97 | 429.50 | Max에 RPC/UI retry 대기 포함 |
| `step_total_ms` | 27 | 1.59 | 5.71 | 433.23 | commit/settle 미포함 |
| `pimc_ms` / `anim_overlap_ms` / `dwell_pad_ms` | 27 | 0.00 | 0.00 | 0.50 / 0.00 / 0.00 | PIMC 비활성 표본 |

---

## 3. 표준 Additive 4-Tier 스키마 & 경량 검증기 설계

기존 `latency_p95_ms`, `sla.passed` (`<= 100.0ms`), `infer_ms`, `gamestate_rpc_ms`, `action_rpc_ms`, `step_total_ms`는 **1바이트도 변경/제거하지 않는다**.

```json
{
  "latency_tiers": {
    "schema_version": "1.0.0",
    "unit": "ms",
    "mode": "live | arena_batch | arena_single",
    "batch_size_mean": 1.0,
    "t1_rpc_p50_ms": 1.2,
    "t1_rpc_p95_ms": 3.4,
    "t1_rpc_p99_ms": 4.9,
    "t1_rpc_n": 120,
    "t1_rpc_breakdown_p95_ms": {
      "lua_export_ms": null,
      "recv_wait_ms": null,
      "json_parse_ms": null,
      "adapter_translate_ms": null,
      "poll_sleep_excluded_ms": null
    },
    "t2_policy_p50_ms": 6.8,
    "t2_policy_p95_ms": 13.5,
    "t2_policy_p99_ms": 17.2,
    "t2_policy_n": 120,
    "t2_policy_synced": false,
    "t2_policy_breakdown_p95_ms": {
      "native_encode_ms": null,
      "h2d_ms": null,
      "model_forward_ms": null,
      "mask_decode_ms": null,
      "diag_overhead_excluded_ms": null
    },
    "t3_pimc_compute_p50_ms": 110.0,
    "t3_pimc_compute_p95_ms": 240.0,
    "t3_pimc_compute_p99_ms": 310.0,
    "t3_pimc_compute_n": 40,
    "t3_pimc_stall_p50_ms": 0.0,
    "t3_pimc_stall_p95_ms": 18.4,
    "t3_pimc_stall_p99_ms": 27.1,
    "t3_pimc_stall_n": 40,
    "t3_pimc_fallback_count": 1,
    "t3_pimc_fallback_rate": 0.025,
    "t3_pimc_deadline_exceeded_count": 1,
    "t3_pimc_lock_wait_p95_ms": 0.2,
    "t3_pimc_dwell_pad_p95_ms": 0.0,
    "t4_action_tempo_normal_p50_ms": 4.2,
    "t4_action_tempo_normal_p95_ms": 11.8,
    "t4_action_tempo_normal_p99_ms": 19.0,
    "t4_action_tempo_normal_n": 100,
    "t4_blind_boundary_p50_ms": 62.0,
    "t4_blind_boundary_p95_ms": 74.5,
    "t4_blind_boundary_p99_ms": 79.8,
    "t4_blind_boundary_n": 20,
    "t4_barrier_breakdown_p95_ms": {
      "pre_dispatch_hold_ms": null,
      "debounce_sleep_ms": null,
      "rpc_ack_ms": null,
      "commit_to_settle_ms": null,
      "ui_retry_wait_ms": null
    },
    "budget_checks_warn_only": {
      "t1_rpc_p95_ms": {"limit_ms": 5.0, "status": "PASS | WARN | SKIP"},
      "t2_policy_p95_ms": {"limit_ms": 20.0, "hard_limit_ms": 100.0, "status": "PASS | WARN | SKIP"},
      "t3_pimc_stall_p95_ms": {"limit_ms": 30.0, "status": "PASS | WARN | SKIP"},
      "t4_blind_boundary_p95_ms": {"limit_ms": 80.0, "status": "PASS | WARN | SKIP"}
    }
  }
}
```

- **Hard Gate 불변**: `sla.passed` / `promotion_gate.py`는 기존 `latency_p95_ms <= 100.0`, `softlocks==0`, `refused_actions==0`, `max_logit_diff==0.0`, `nan/inf==0`만 차단 판정.
- **Warn-Only 검증기 (`telemetry_sanity.py`)**:
  - `*_ms` finite & `>= 0.0`, 분위수 단조성 `p50 <= p95 <= p99`, `*_n` 일관성, `t3_pimc_fallback_rate ∈ [0, 1]`.
  - `t1 > 5ms`, `t2 (non-batch) > 20ms`, `t3 stall > 30ms`, `t4 blind_boundary > 80ms`는 모두 `WARN`만 출력(미계측 `null`은 `SKIP`).
- **하위 호환**: `live_log_rotator.py:590`이 이미 `record.update(remaining)`로 unknown 필드를 pass-through.

---

## 4. 최소 수정 구현 로드맵

### Phase A — Python / Lua 전용 즉시 계측 패치 (Rust 리빌드 불필요, 총 ~480 LOC)

| 우선순위 | 대상 파일 | 변경 요약 (Additive) | 예상 LOC | 단위 테스트 |
|---|---|---|---:|---|
| **P0** | `src/balatro_fsd/diagnostics/telemetry_sanity.py` | `_check_latency_tiers()` (finite/`>=0`, 단조성, `fallback_rate`, warn-only 예산 체크) | ~65 | `tests/unit/test_telemetry_sanity_latency_tiers.py` |
| **P1** | `src/balatro_fsd/live/overlap_scheduler.py` | `_collect_result()`에서 `elapsed_ms`/`call_elapsed_ms` 추출, `_session_lock` 대기 및 `unhidden_stall_ms`/`pending_elapsed_ms` 분리 | ~55 | 기존 `overlap_scheduler` 테스트 확장 |
| **P2** | `src/balatro_fsd/bridge/action_barrier.py` | `commit_ms`, `settle_ms`, `total_tempo_ms`, `is_blind_boundary`, `pre_dispatch_hold` 구조화 노출 | ~50 | 기존 `action_barrier` 테스트 확장 |
| **P3** | `src/balatro_fsd/strategy/rl_policy.py` | `last_timing_info`에 `encode_ms`, `mask_ms`, `boss_impact_ms`, `candidate_extract_ms` 추가 | ~35 | `rl_policy` timing keys 테스트 |
| **P4** | `src/balatro_fsd/bridge/companion_stream.py`, `live_state_source.py` | `last_recv_timing` (`recv_wait_ms`, `json_parse_ms`, `translate_ms`, `resync_ms`, `source`) 노출 | ~55 | mock 타이밍 테스트 |
| **P5** | `scripts/run_balatrobot_agent.py` | per-step JSONL additive `t1_*`/`t2_*`/`t3_*`/`t4_*` + 세션/주기적 `latency_tiers` 롤업 | ~90 | agent telemetry 테스트 |
| **P6** | `scripts/eval_token_transformer.py` | 오프라인 진단(`repr`/`dye`/`oneshot`/`pm_fh`)을 `t_dec`에서 분리, `_native` encode/H2D/forward/mask 별도 계측 (`mode="arena_batch"`) | ~70 | mock arena SLA 호환 테스트 |
| **P7** | `mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua` | `fsd_meta`에 optional `export_ms`, `send_ms`, `export_ts_s` 추가 | ~30 | Lua parity 테스트 |
| **P8** | `src/balatro_fsd/eval/promotion_gate.py` | `latency_tiers` 존재 시 warn-only 보고 라인만 추가 (`sla.passed` 불변) | ~30 | `promotion_gate` 하위 호환 테스트 |

### Phase B — Rust 리빌드 필요 항목 (차기 단일 Rust·PGO 빌드 사이클 통합)

| 우선순위 | 대상 파일 | 변경 요약 | 예상 LOC | 검증 게이트 |
|---|---|---|---:|---|
| **R1** | `crates/balatro-infer/src/eval_arena/{arena.rs, metrics.rs}` | `encode_ms`/`step_physics_ms` 버킷 및 `mean_batch_latency_ms` 명확화 별칭(`mean_decision_latency_ms` 유지) | ~60 | `verify_bit_exact_256x128.py`, `cargo test`, `otool -L` |
| **R2** | `crates/balatro-infer/src/anytime_pimc.rs` | (선택) `world_init_ms`, `eval_ms`, `early_stop_check_ms` breakdown 추가 | ~35 | `cargo test --workspace` |
| **R3** | `crates/balatro-infer/src/closed_loop_pool.rs` | (선택) 동기 Tier 3 `init_ms` vs `step_ms` 세분화 | ~40 | `bench_closed_loop_pool.py` + `verify_bit_exact_256x128.py` |
