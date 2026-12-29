# HUD Process FSM Design (As-Is 분석 및 HUD v3/v4 To-Be)

> 범위: `Balatro + BalatroFSD_Exporter`, `Python Agent`, `BalatroFSD_HUD`, `BalatroBot JSON-RPC` 4개 실행 경계.
> 원칙: **As-Is**는 현재 workspace 코드의 `path:line`만 근거로 기술하고, **To-Be**는 별도로 표시한다. 공개 상태 전용(Public-State-Only) 계약과 기존 `fsd_hud_state.json` / `fsd_hud_control.json`의 하위 호환성을 유지한다.

---

## 1. As-Is 현재 상태 (코드 증거)

### 1.1 4계층 상태 목록

#### 1.1.1 Exporter (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua`)

- **출력 phase 집합**: `PHASE_BY_STATE`는 `blind_select`, `selecting_hand`, `round_eval`, `shop`, `pack_opening`, `game_over`만 매핑한다 (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1427-1447`).
- **기본 active phase**: `DEFAULT_ACTIVE_PHASE = "selecting_hand"` (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1449-1450`).
- **terminal 상태**: `GAME_OVER` / `GAME_WON`만 terminal로 인정한다 (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1452-1455`, `:1473-1485`).
- **transient/unrecognized 상태**: `current_phase()`는 `HAND_PLAYED`, `DRAW_TO_HAND`, `NEW_ROUND`, `PLAY_TAROT`, `MENU`, `UNKNOWN` 및 매핑 없는 상태를 **마지막 non-terminal phase**(없으면 `selecting_hand`)로 해석한다 (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1487-1527`).
- **phase 캐시**: `(g.STATES 테이블 참조, g.STATE)`가 같으면 `_phase_cache_phase`를 재사용한다 (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1495-1501`, `:1522-1526`).
- **readiness 상태**: `phase_ready`, `anim_idle`, `state_complete`, `controller_locked`, queue 길이/대기 수, hand/pack/shop 개수, `round_eval_ready`를 계산한다 (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1640-1752`). `fsd_meta.terminal_state = (phase == "game_over")` (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:2933-2955`).
- **win 검증**: `G.GAME.won`만으로 승리하지 않고, run 활성 중 latch 또는 Ante 9+ Endless 진입으로 `verified_win`을 확정한다 (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1604-1631`). payload에 `win_verified`를 포함한다 (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:3129-3130`).
- **PlayerView 공개 필드**: `serialize_player_view()`가 `phase`, `run`, `game`, `current_round`, `hand`, `jokers`, `consumables`, `shop`, `pack`, `deck`, `last_score`, `last_play`, `fsd_meta`를 만든다 (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:3096-3131`). PlayerView 카드/핸드 구성에 선택(highlight) 필드는 포함되지 않는다: `build_card()`는 `id`, `face_down`, `key`, `front`, `suit`, `rank`, `edition`, `seal`, `debuff`, `cost`, `sell_cost`, `stickers`, `ability`, `shape`, `sellable`, `shaking`, `forced`만 기록한다 (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:767-826`).

#### 1.1.2 Bridge / Adapter (`src/balatro_fsd/bridge/`)

- **RPC phase 정규화**: `PHASE_ALIASES`가 raw state / 소문자 phase를 canonical phase로 매핑한다 (`src/balatro_fsd/bridge/balatrobot_adapter.py:108-129`).
  - `TERMINAL_RAW_STATES = {"GAME_OVER", "GAME_WON"}` (`src/balatro_fsd/bridge/balatrobot_adapter.py:131`).
  - `NON_TERMINAL_RAW_STATES = {"MENU", "UNKNOWN"}` (`src/balatro_fsd/bridge/balatrobot_adapter.py:132`).
  - `ACTIVE_RUN_PHASES = {"blind_select", "selecting_hand", "round_eval", "shop", "pack_opening"}` (`src/balatro_fsd/bridge/balatrobot_adapter.py:133-135`).
- **StateTranslator**: `translate()`가 `_phase` → `_snapshot` → `_action_mask` 순으로 변환한다 (`src/balatro_fsd/bridge/balatrobot_adapter.py:2143-2151`). `_phase()`는 `gamestate.state`/`phase`가 없으면 `"game_over"`를 반환하고, 알 수 없는 raw state는 `StateTranslationError`를 발생시킨다 (`src/balatro_fsd/bridge/balatrobot_adapter.py:2161-2172`).
- **PlayerViewAdapter**: `PLAYER_VIEW_PHASES`는 `PhaseKind` 값(`blind_select`, `selecting_hand`, `round_eval`, `shop`, `pack_opening`, `game_over`)이다 (`src/balatro_fsd/bridge/protocol.py:17-23`; `src/balatro_fsd/bridge/player_view_adapter.py:347-353`).
  - `game_over`에서 `run.won`은 `win_verified`가 true일 때만 `snapshot.won=True`로 승격된다 (`src/balatro_fsd/bridge/player_view_adapter.py:1283-1288`).
  - `fsd_meta`는 화이트리스트 키만 통과시킨다 (`src/balatro_fsd/bridge/player_view_adapter.py:169-221`).
- **Exporter 상태 소스 선택**: `LiveStateSource`는 `balatrobot` 또는 `exporter`를 선택하고, exporter 실패/불일치 시 RPC fallback 여부를 제어한다 (`src/balatro_fsd/bridge/live_state_source.py:35-37`, `:359-416`, `:613-662`).
  - exporter `phase=game_over`인데 비-terminal 증거(`hands_left > 0`, `fsd_meta.terminal_state == false`, raw state가 terminal이 아님)가 있으면 `selecting_hand`로 보정한다 (`src/balatro_fsd/bridge/live_state_source.py:188-219`, `:225-227`, `:493-498`).
  - `exporter_view_to_gamestate()`는 `game_over`에서 `win_verified is True`일 때만 `GAME_WON`, 아니면 `GAME_OVER`를 만든다 (`src/balatro_fsd/bridge/live_state_source.py:325-356`).
  - RPC freshness/fallback: exporter key와 RPC gamestate key를 비교해 stale이면 RPC fallback 또는 `LiveStateUnavailableError`를 낸다 (`src/balatro_fsd/bridge/live_state_source.py:266-322`, `:554-662`).
- **RPC 예외/거절 계층**: `BalatroBotTransportError`, `BalatroBotProtocolError`, `BalatroBotRPCError`, `StateTranslationError`, `ActionTranslationError`, `IllegalActionError`, `UnsupportedActionError`가 정의되어 있다 (`src/balatro_fsd/bridge/balatrobot_adapter.py:1022-1078`). transient UI 오류만 `ui_not_ready`로 분류하고(`:1972-2064`), `classify_rpc_error()`가 `transport`/`protocol`/`ui_not_ready`/`permanent_*`를 반환한다 (`:2067-2085`).
- **Action 상태 게이트**: `_RPC_STATE_GATES`가 action별 허용 phase를 제한하고 (`src/balatro_fsd/bridge/balatrobot_adapter.py:4256-4274`), `_validate_phase()`가 위반 시 `IllegalActionError`를 낸다 (`:4730-4741`). `translate()`는 명령을 반환하기 전에 mask/phase 검증을 완료한다 (`:4745-4763`). 안전 fallback은 현재 snapshot/mask만으로 결정론적 action을 고른다 (`:4982-5037`).

#### 1.1.3 Python Agent (`scripts/run_balatrobot_agent.py`)

에이전트에는 명시적 enum 상태 머신이 없고, 다음 **암묵적 상태/루프**가 결합되어 동작한다.

| 암묵 상태 | 진입/유지 조건 | 탈출/다음 | 근거 |
| --- | --- | --- | --- |
| `STARTUP / WAIT_SERVER` | `--wait-for-server`이면 `health` 폴링, 아니면 1회 health 확인 후 checkpoint 로드 | 성공 시 메인 루프 진입, 실패 시 종료 코드 1 | `scripts/run_balatrobot_agent.py:2690-2722` |
| `PAUSED` | `--start-paused` 또는 HUD control `paused=true`; 메인 루프 안 `while paused` | `paused=false`이면 루프 탈출 | `scripts/run_balatrobot_agent.py:2850`, `:3882-3887`, `:3070-3084` |
| `WAITING_FOR_RUN` | raw state가 `MENU`/`UNKNOWN`/`SPLASH`이거나 auto-restart off / terminal 후 수동 대기 | 활성 run 감지 또는 auto-restart 전환 성공 | `scripts/run_balatrobot_agent.py:116`, `:4018-4234`, `:4758-4799` |
| `AUTO_RESTART_TRANSITION` | `TransitionState.try_begin_transition()` 후 `menu()` → stable `MENU` poll → `start()` | 성공 시 다음 스텝, 실패 시 backoff/재시도 | `scripts/run_balatrobot_agent.py:1747-1790`, `:1811-1913`, `:3200-3510` |
| `ROUND_EVAL_WAIT` | `phase=round_eval`인데 `round_eval_ready` false 또는 settle 0.8s 미경과 / cash-out 중복 | 준비/시간 경과 후 action 추론 | `scripts/run_balatrobot_agent.py:4498-4600` |
| `PACK_WAIT` | `phase=pack_opening`인데 pack card 0장 | 카드 materialize 또는 timeout 후 action 거부 | `scripts/run_balatrobot_agent.py:4321-4449` |
| `INFERRING` | 활성 phase에서 policy/controller 추론 | 결정 후 RPC 실행 또는 overlap pending | `scripts/run_balatrobot_agent.py:4974-5340` |
| `OVERLAP_PENDING` | overlap scheduler `status`가 `pending`/`idle` | 다음 루프에서 state 재수집 | `scripts/run_balatrobot_agent.py:5341-5363` |
| `EXECUTING` | `select_safe_plan()` 결과를 RPC command로 실행; UI retry/refusal 처리 | 성공 시 다음 루프, refusal 시 backoff 후 재시도 | `scripts/run_balatrobot_agent.py:5407-6152` |
| `ACTION_TRANSPORT_RECOVERY` | action RPC transport failure | 3회 × 0.5s `gamestate` 복구 시도; 실패 시 disconnect/exit | `scripts/run_balatrobot_agent.py:6156-6306` |
| `DISCONNECTED` | gamestate/live state 실패, RPC transport/protocol failure, final cleanup | watchdog 종료 또는 재시도; `DISCONNECTED` 상태 기록 | `scripts/run_balatrobot_agent.py:3906-3985`, `:6280-6296`, `:6382-6385` |
| `WATCHDOG_CLOSED` | RPC + exporter 양쪽 10s 미도달 | `_GameClosedExit`로 종료 코드 0 | `scripts/run_balatrobot_agent.py:112-114`, `:254-318`, `:6307-6312` |
| `SINGLE_INSTANCE_BLOCKED` | lock 파일이 살아있는 PID 소유이면 acquire 실패 | 즉시 종료 코드 0 | `scripts/run_balatrobot_agent.py:1578-1744`, `:2647-2661` |

- **DWELL에 해당하는 에이전트 상태 없음**: agent에는 `dwell` 상태 변수/전이 노드가 없다. `dwell_pad_ms`는 overlap scheduler 텔레메트리로만 존재하며 (`scripts/run_balatrobot_agent.py:1143-1161`, `:1354-1406`), HUD state payload(`:2957-3015`)에 `dwell_active`/`dwell_pad_ms`를 기록하지 않는다. HUD는 `pacing == "normal"`이면 DWELL 배지로 추론한다 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:566-573`, `:608-613`).
- **HUD 상태 payload의 누락 필드**: `_emit_hud()`는 `status`, `step`, `p_win`, action/target/candidate/meta/restart/inference 등은 기록하지만 `hands_left`, `discards_left`, `hand_cards`, `hand_signature`, `state_key`, `action_state_key`, `received_at`, `action_updated_at`, `dwell_active`, `dwell_pad_ms`, `busy`, `thinking`, `confirm_*`를 기록하지 않는다 (`scripts/run_balatrobot_agent.py:2954-3015`). HUD UX v2는 이 필드들을 optional로 파싱한다 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:2131-2177`).
- **heartbeat thread / busy**: `_hud_heartbeat_loop()`가 0.5s 간격으로 `hud_latest_payload`를 다시 쓰며, `hud_busy_status`가 있으면 `PAUSED`/`DISCONNECTED`/`LAUNCHING...`이 아닌 경우 status를 `busy` 값으로 덮어쓴다 (`scripts/run_balatrobot_agent.py:92`, `:3041-3068`). `hud_busy_status = "ANIMATING"`은 action RPC 직전에만 설정되고 실행 루프 종료 시 해제된다 (`:5715`, `:5903`).
- **HUD control 동기화**: `_sync_hud_control()`는 control 캐시(`mtime_ns, size`)를 읽어 `paused`를 즉시 반영하고, token(`seq` 또는 `updated_at`)이 바뀐 경우에만 `auto_restart`를 반영하며, `pacing`은 매번 반영한다 (`scripts/run_balatrobot_agent.py:3070-3084`, `:997-1023`).
- **실행 authority 미검증**: 에이전트는 모든 추론 호출에서 `mode=OperationMode.FSD`를 하드코딩하고 (`scripts/run_balatrobot_agent.py:5020`, `:5039`, `:5185`, `:5205`, `:5215`, `:5241`), `decision.should_execute`를 검사하지 않는다. `should_execute`는 overlap 결정 복사에서만 등장한다 (`:1344`). `select_safe_plan()`은 `decision.action`과 `proposals`를 그대로 후보로 넣는다 (`:2410-2470`).
- **`decide()` 호출 조건**: active phase에서 non-run(`MENU`/`UNKNOWN`/`SPLASH`), `round_eval` 대기, pack card 0장 대기, terminal 처리를 모두 통과한 경우에만 추론 블록에 진입한다 (`scripts/run_balatrobot_agent.py:4018-4234`, `:4321-4449`, `:4498-4664`, `:4666-4893`). 그 안에서 `overlap_active_step`이면 `decide_with_pimc_candidates()` 또는 fallback `decide()`, `live_pimc_controller`가 있으면 controller `decide()`, 아니면 `policy.decide()`를 호출한다 (`:4988-5245`). 세 경로 모두 `mode=OperationMode.FSD`를 전달한다.
- **중복 추론 방지의 현재 범위**: overlap PIMC가 활성이고 `fsd_meta`가 있을 때만 `overlap_payload_cache`가 `fsd_meta.state_fingerprint`+`phase` 키로 이전 forward 결과를 재사용한다 (`scripts/run_balatrobot_agent.py:4993-5073`). 일반 경로는 같은 `_gamestate_fingerprint`라도 매 루프 `policy.decide()`를 호출한다 (`:5237-5245`; `:4974-4980`은 rejected action 캐시 초기화만 수행). `decide_with_pimc_candidates()`는 단일 forward로 baseline+candidate를 함께 반환한다 (`src/balatro_fsd/strategy/rl_policy.py:809-829`, `:934-1021`).

#### 1.1.4 HUD (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua`)

- **상태 배지 6종**: `PLAYING`, `THINKING`, `DWELL`, `PAUSED`, `WAITING`, `DISCONNECTED` 색상 정의 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:519-526`).
- **타이머/주기**: `POLL_INTERVAL_S = 0.20`, `STATE_RELOAD_INTERVAL_S = 1.0`, `STALE_TIMEOUT_S = 10.0`, `HEARTBEAT_FRESH_S = 16.0`, `LOCK_FRESH_S = 30.0`, `CARD_HIGHLIGHT_S = 1.5`, `ACTION_STALE_S = 2.5`, update TTL 180/900s (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:22-36`).
- **파일/제어 경로**: `fsd_hud_state.json`, `fsd_hud_control.json`, `fsd_hud_config.json`, `fsd_agent.lock`, `fsd_update_status.json` (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:14-33`). `file_path()`는 `SMODS.current_mod.path` 또는 `%APPDATA%\Balatro\Mods\BalatroFSD_HUD\`를 사용한다 (`:128-161`).
- **현재 UI 표시**: HUD는 패널을 `love.draw` 훅에서 항상 `draw_hud()`로 그린다 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:3091-3097`, `:2649-2926`). 카드 오버레이/선택 강조 레이어는 없고, action 성공 후 `trigger_diegetic_feedback()`가 1.5s 동안 카드 `juice_up`/`card_eval_status_text`를 호출하는 일회성 피드백만 있다 (`:1982-2023`).
- **G.OVERLAY_MENU / overlay hide 상태 없음**: `draw_hud()`와 훅 어디에도 `G.OVERLAY_MENU` 검사나 overlay 숨김 상태가 없다 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:2649-2926`, `:3072-3134`).

### 1.2 `G.STATES.*` ↔ Exporter ↔ Adapter ↔ Agent/HUD 전체 매핑

Balatro `G.STATES` canonical 목록은 vendored BalatroBot probe fixture에 20개 상태로 열거되어 있다: `SELECTING_HAND`, `HAND_PLAYED`, `DRAW_TO_HAND`, `GAME_OVER`, `SHOP`, `PLAY_TAROT`, `BLIND_SELECT`, `ROUND_EVAL`, `TAROT_PACK`, `PLANET_PACK`, `MENU`, `TUTORIAL`, `SPLASH`, `SANDBOX`, `SPECTRAL_PACK`, `DEMO_CTA`, `STANDARD_PACK`, `BUFFOON_PACK`, `NEW_ROUND`, `SMODS_BOOSTER_OPENED` (`vendor/jackdaw-balatro/scripts/luajit205_probe.py:56-61`). 아래 표는 exporter `PHASE_BY_STATE`/`current_phase` (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1427-1447`, `:1452-1527`), adapter `PHASE_ALIASES` (`src/balatro_fsd/bridge/balatrobot_adapter.py:108-129`), agent 루프 (`scripts/run_balatrobot_agent.py:4018-4263`), HUD live snapshot (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:477-495`)을 대조한 것이다. HUD 배지 자체는 phase가 아니라 agent status/pacing/busy에서 결정된다 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:566-631`).

| `G.STATES.*` / raw | Exporter `current_phase` | Adapter: RPC `_phase` / PlayerView | Agent 처리 | HUD `read_live_game_snapshot()` | 분류 및 근거 |
| --- | --- | --- | --- | --- | --- |
| `SELECTING_HAND` | `selecting_hand` | `selecting_hand` (`PHASE_ALIASES`; PlayerView phase) | active run; `selecting_hand` 분기 | `selecting_hand` | active (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1429`, `:1507-1520`; `src/balatro_fsd/bridge/balatrobot_adapter.py:110`; `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:481`) |
| `BLIND_SELECT` | `blind_select` | `blind_select` | active run | `blind_select` | active (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1428`; `src/balatro_fsd/bridge/balatrobot_adapter.py:109`; `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:480`) |
| `ROUND_EVAL` | `round_eval` | `round_eval` | active run + cash-out readiness/settle gate | `round_eval` | active (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1430`, `:1578-1601`; `src/balatro_fsd/bridge/balatrobot_adapter.py:111`; `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:482`) |
| `SHOP` | `shop` | `shop` | active run | `shop` | active (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1431`; `src/balatro_fsd/bridge/balatrobot_adapter.py:112`; `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:483`) |
| `SMODS_BOOSTER_OPENED` | `pack_opening` | `pack_opening` | active run; pack card materialization 대기 | `pack_opening` | active (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1432`, `:1403-1420`; `src/balatro_fsd/bridge/balatrobot_adapter.py:113`; `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:484`) |
| `TAROT_PACK` | `pack_opening` | `pack_opening` | active run | `nil` (HUD 매핑 없음) | active; HUD live phase 미인식 (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1435`; `src/balatro_fsd/bridge/balatrobot_adapter.py:116`; `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:479-487`) |
| `PLANET_PACK` | `pack_opening` | `pack_opening` | active run | `nil` | active (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1436`; `src/balatro_fsd/bridge/balatrobot_adapter.py:117`) |
| `SPECTRAL_PACK` | `pack_opening` | `pack_opening` | active run | `nil` | active (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1437`; `src/balatro_fsd/bridge/balatrobot_adapter.py:118`) |
| `STANDARD_PACK` | `pack_opening` | `pack_opening` | active run | `nil` | active (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1438`; `src/balatro_fsd/bridge/balatrobot_adapter.py:119`) |
| `BUFFOON_PACK` | `pack_opening` | `pack_opening` | active run | `nil` | active (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1439`; `src/balatro_fsd/bridge/balatrobot_adapter.py:120`) |
| `NEW_ROUND` | 마지막 active phase 또는 `selecting_hand` | RPC 미지원 → `StateTranslationError` | exporter는 fallback phase, RPC는 fail-safe wait | `nil` | transient (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1487-1517`; `src/balatro_fsd/bridge/balatrobot_adapter.py:2161-2172`; `scripts/run_balatrobot_agent.py:4235-4263`; `tests/unit/test_win11_false_gameover_hud_fix.py:228-237`) |
| `HAND_PLAYED` | 마지막 active phase 또는 `selecting_hand` | RPC 미지원 → `StateTranslationError` | 동일 | `nil` | transient (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1487-1517`; `tests/unit/test_win11_false_gameover_hud_fix.py:230-237`) |
| `DRAW_TO_HAND` | 마지막 active phase 또는 `selecting_hand` | RPC 미지원 → `StateTranslationError` | 동일 | `nil` | transient (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1487-1517`) |
| `PLAY_TAROT` | 마지막 active phase 또는 `selecting_hand` | RPC 미지원 → `StateTranslationError` | 동일 | `nil` | transient (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1487-1517`; `tests/unit/test_win11_false_gameover_hud_fix.py:234`) |
| `MENU` | 마지막 active phase 또는 `selecting_hand` (menu phase를 출력하지 않음) | Adapter alias 없음; Agent는 raw `MENU`를 non-run으로 먼저 처리 | RPC 소스면 WAITING; exporter 소스면 active phase로 보일 수 있음 | `nil` | non-run/transient (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1487-1517`; `scripts/run_balatrobot_agent.py:4018-4020`; `src/balatro_fsd/bridge/balatrobot_adapter.py:108-129`) |
| `SPLASH` | 마지막 active phase 또는 `selecting_hand` | Adapter alias 없음; Agent는 raw `SPLASH`를 non-run으로 처리 | RPC 소스면 WAITING | `nil` | non-run (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1487-1517`; `scripts/run_balatrobot_agent.py:4018-4020`) |
| `TUTORIAL` | 매핑 없음 → 마지막 active/기본 `selecting_hand` | Adapter alias 없음 → `StateTranslationError` | RPC는 fail-safe wait | `nil` | unrecognized/transient (`vendor/jackdaw-balatro/scripts/luajit205_probe.py:59`; `mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1507-1517`; `src/balatro_fsd/bridge/balatrobot_adapter.py:2161-2172`) |
| `SANDBOX` | 매핑 없음 → 마지막 active/기본 `selecting_hand` | Adapter alias 없음 → `StateTranslationError` | RPC는 fail-safe wait | `nil` | unrecognized/transient (`vendor/jackdaw-balatro/scripts/luajit205_probe.py:59`) |
| `DEMO_CTA` | 매핑 없음 → 마지막 active/기본 `selecting_hand` | Adapter alias 없음 → `StateTranslationError` | RPC는 fail-safe wait | `nil` | unrecognized/transient (`vendor/jackdaw-balatro/scripts/luajit205_probe.py:59`) |
| `GAME_OVER` | `game_over` (terminal) | `game_over`; `GAME_OVER`는 verified_win 없으면 loss | terminal outcome; auto-restart/pause/cooldown 규칙 | `game_over` → active phase 아님 | terminal (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1440`, `:1504-1505`; `src/balatro_fsd/bridge/balatrobot_adapter.py:121`, `:270-300`; `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:486`, `:534-541`) |
| `GAME_WON` (alias/legacy) | `game_over` (terminal) | `game_over`; exporter→GAME_WON은 win_verified 필요 | terminal win; `win_verified` latch | `nil` (HUD live snapshot에 없음) | terminal/alias (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1441`, `:1452-1455`; `src/balatro_fsd/bridge/live_state_source.py:64`, `:340-356`; `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:479-487`) |
| alias `BOOSTER_OPENED`, `PACK_OPENING` | `pack_opening` | RPC alias `pack_opening` (`PACK_OPENING` 포함) | active run | `BOOSTER_OPENED`만 매핑, `PACK_OPENING`은 미매핑 | alias (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1433-1434`; `src/balatro_fsd/bridge/balatrobot_adapter.py:114-115`; `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:484-485`) |
| lowercase `blind_select`/`selecting_hand`/`round_eval`/`shop`/`pack_opening` | 동일 phase | RPC alias 동일 (`PHASE_ALIASES` lowercase) | active run | 동일 | alias (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1442-1447`; `src/balatro_fsd/bridge/balatrobot_adapter.py:123-127`) |
| `UNKNOWN` / 미지정 raw | 상태명과 무관하게 마지막 active/기본값 | RPC `UNKNOWN`은 Agent non-run 처리, 그 외 미지원은 `StateTranslationError` | RPC `UNKNOWN`: WAITING; `state` 누락 시 `_phase`가 `game_over` 반환 후 `terminal_outcome` 없음이면 비-terminal game_over 대기 | `nil` | unknown (`src/balatro_fsd/bridge/balatrobot_adapter.py:131-132`, `:2161-2172`; `scripts/run_balatrobot_agent.py:4018-4020`, `:4647-4664`) |

**중요한 As-Is 발견 — exporter는 MENU를 표현하지 않는다**: `current_phase()`는 `MENU`/`SPLASH`/`UNKNOWN`을 `PHASE_BY_STATE`에서 찾지 못하면 `E._last_non_terminal_phase or DEFAULT_ACTIVE_PHASE`로 보내므로 (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1507-1517`), exporter가 처음 시작된 MENU에서도 `phase="selecting_hand"`를 emit할 수 있다 (`:1449-1450`). exporter 경로의 agent는 `exporter_view_to_gamestate()`가 이를 `SELECTING_HAND` raw로 바꾸므로 (`src/balatro_fsd/bridge/live_state_source.py:340-356`) `non_run_states` (`scripts/run_balatrobot_agent.py:4018-4020`)를 타지 못하고 `WAITING_FOR_RUN` 대신 active phase로 진입할 수 있다.

### 1.3 Transient / Terminal 판정 조건 (명시)

#### Exporter

1. **terminal**: `resolve_state_name(g)`로 `g.STATES`의 이름을 찾고, `GAME_OVER`/`GAME_WON`인 경우 `g.STATE == g.STATES[upper]`(문자열 state면 `g.STATE:upper() == upper`)일 때만 terminal이다 (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1452-1485`). 이때만 `phase="game_over"`, `fsd_meta.terminal_state=true` (`:1504-1505`, `:2954`).
2. **transient/unknown**: terminal이 아니고 `PHASE_BY_STATE`에 없으면 마지막 non-terminal phase 또는 `selecting_hand`를 반환한다 (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1487-1517`). `HAND_PLAYED`/`DRAW_TO_HAND`/`NEW_ROUND`/`PLAY_TAROT`/`MENU`/`UNKNOWN`이 회귀 테스트 대상이다 (`tests/unit/test_win11_false_gameover_hud_fix.py:228-257`).
3. **verified win**: `G.GAME.won=true`라도 Ante 8 boss loss에서 켜질 수 있으므로, run 중 latch 또는 Ante 9+ Endless일 때만 `_verified_win=true`; `win_verified`로 export된다 (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1604-1631`, `:3129`).

#### Adapter / LiveStateSource

1. `TERMINAL_RAW_STATES={"GAME_OVER","GAME_WON"}` (`src/balatro_fsd/bridge/balatrobot_adapter.py:131`).
2. `_snapshot_rejects_terminal()`는 raw state가 terminal이어도 snapshot phase가 `game_over`가 아니거나, minimal exporter snapshot의 `GAME_OVER`에 `hands_left > 0`이면 terminal을 거부한다 (`src/balatro_fsd/bridge/balatrobot_adapter.py:221-256`). `is_terminal_gamestate()`/`terminal_outcome_for_gamestate()`가 이 결과를 반영한다 (`:259-300`).
3. `LiveStateSource`는 exporter view에 대해 `export_game_over_is_nonterminal()`을 다시 검사하고 (`src/balatro_fsd/bridge/live_state_source.py:188-219`, `:493-498`), stale exporter를 RPC와 freshness 비교해 fallback/예외 처리한다 (`:266-322`, `:554-662`).
4. Agent는 `terminal_outcome_for_gamestate(gamestate, snapshot, verified_win=verified_win_latched)`로 terminal을 판정하고 (`scripts/run_balatrobot_agent.py:4484-4496`), post-start cooldown 중 terminal을 억제하며 (`:4601-4646`), `phase=game_over`인데 `terminal_outcome is None`이면 `non_terminal_game_over_phase`로 대기한다 (`:4647-4664`).

#### HUD

1. **disconnect**: `parsed.updated_at <= 0` 또는 wall-clock 경과가 `HUD.STALE_TIMEOUT_S=10.0s` 초과이면 status를 `DISCONNECTED`로 바꾼다 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:2097-2105`).
2. **action stale**: 2.5s(`HUD.ACTION_STALE_S`) 이상 fresh state/action이 없으면 `evaluate_action_rows()`가 `clear=true, reason="stale"`를 반환해 `Now:`/`Top:`을 지운다 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:788-809`; constant `:32`).
3. **state mismatch**: live `G`와 마지막 action target의 `ante/round/phase/hands_left/discards_left/hand composition` 또는 `action_state_key/state_key`가 다르면 clear한다 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:372-419`, `:766-787`). 단, 현재 agent payload에 `hands_left`/`hand_signature`/`state_key`가 없으므로 실제로는 `ante`/`round`/`phase`만 비교된다 (`scripts/run_balatrobot_agent.py:2954-3015`).
4. **status clear 우선순위**: `DISCONNECTED` → `paused` → `LAUNCHING...` → `WAITING`/`MENU`/`MANUAL_WAIT` → `AUTO:OFF` → `IDLE`(Auto off 또는 active run 아님) → mismatch → stale 순으로 clear/guidance가 결정된다 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:686-816`).
5. **파일 부재/파손 시 동작**: `parsed`가 table이 아니면 마지막 유효 HUD state를 유지하고 early return한다(`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:2087-2092`). 이 경우 `parsed` 기반 10s stale 재평가가 실행되지 않으므로, 파일이 아예 없으면 이전 배지가 유지될 수 있다.

### 1.4 HUD 배지 전이 조건 (현재 구현)

`resolve_status_badge()`는 raw status/control/live/auto 상태를 조합해 배지를 결정한다 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:575-631`). `active_badge_key()`는 `busy`면 `THINKING`, dwell flag가 있으면 `DWELL`, `pacing=="normal"`이면 `DWELL`, 그 외 `PLAYING`을 반환한다 (`:566-573`).

| 배지 | 현재 전이/유지 조건 | 근거 |
| --- | --- | --- |
| `DISCONNECTED` | raw status `DISCONNECTED`; 또는 state JSON `updated_at` stale ≥10s; state 파싱 예외 | `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:588-589`, `:2097-2105`, `:2225-2227` |
| `PAUSED` | `control.paused` 또는 `state.paused` 또는 raw `PAUSED` | `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:580`, `:590-591` |
| `WAITING` | raw `LAUNCHING.../LAUNCHING`, `WAITING/WAIT/*WAITING*`, `MENU`, `MANUAL_WAIT`, `AUTO:OFF/AUTO_OFF`, `IDLE`에서 auto off 또는 active run 아님, 그 외 알 수 없는 raw | `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:592-605`, `:614-615` |
| `THINKING` | `busy`/`thinking`/`inferring`/`inference_active` 또는 raw `THINKING`/`ANIMATING`; 단 `DISCONNECTED`와 `paused`가 우선 | `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:582-583`, `:606-607`, `:567` |
| `DWELL` | busy가 아니고 dwell flag(`dwell_active`/`phase_dwell`/`dwell`/`dwell_pad_ms>0`) 또는 raw `DWELL`; **raw `PLAYING`/`RUNNING`/`ACTIVE`/`INFER`에서도 `pacing=="normal"`이면 DWELL** | `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:566-573`, `:608-613` |
| `PLAYING` | busy/dwell 아님 + raw `PLAYING`/`RUNNING`/`ACTIVE`/`INFER` + `pacing=="turbo"` (또는 `pacing`이 normal이 아닐 때) | `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:566-573`, `:610-613` |

> As-Is quirk: 현재 agent는 `pacing` 기본값을 `normal`로 두고 (`scripts/run_balatrobot_agent.py:1133-1140`), HUD도 기본 `normal`이다 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:62-70`). 따라서 대부분의 정상 실행에서 `RUNNING` 상태가 `DWELL` 배지로 표시되며, `PLAYING`은 Turbo일 때만 보인다. 또한 `THINKING`은 `hud_busy_status="ANIMATING"`이 설정되는 action RPC 구간에만 발생하고 추론 중에는 설정되지 않는다 (`scripts/run_balatrobot_agent.py:5715`, `:5903`; `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:582-583`).

### 1.5 HUD 파일 리로드 / parser / control / update notice (현재 구현)

- **state 폴링**: 0.2s 간격으로 `poll_state_file()`이 실행되고 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:2025-2031`), `file_signature()`는 Love `getInfo` 또는 `lfs.attributes`의 `mtime:size`를 사용한다 (`:1135-1176`).
- **same-size/mtime 강제 리로드**: 마지막 리로드 후 `STATE_RELOAD_INTERVAL_S=1.0s`가 넘으면 `force_reload=true`가 되어 signature가 같아도 `read_json_file()`로 다시 읽는다 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:2033-2050`). 단 `fresh_read=true`는 `updated_at`을 제외한 비교 대상 필드가 바뀐 경우에만 설정된다 (`:2052-2077`). `updated_at`만 바뀐 갱신은 파싱/`HUD.state.updated_at`에는 반영되지만 `_last_receive_t`는 갱신되지 않는다 (`:2094-2096`, `:2123`).
- **update status 폴링**: `fsd_update_status.json`은 `POLL_INTERVAL_S=0.2s`마다 확인하되 signature가 같으면 캐시를 재사용하고, state 파일과 달리 **강제 리로드가 없다**. `native_updater`가 `fsd_update_status.json`을 원자적으로 쓰고, Lua 변경 또는 native 바이너리 실제 갱신 시 `restart_required=true`와 notice(`Mod updated - applies on next restart` / `Native binary updated - applies on next restart` / 결합 notice)를 기록한다. HUD는 `restart_required`가 있으면 `restart` 색상/900s TTL을 적용하되, `phase=error`일 때는 오류 메시지를 항상 우선 표시하고(짧은 오류면 restart notice 병기 가능) 오류가 restart 안내에 가려지지 않게 한다. `updated`/`checking|downloading|verifying|building|copying` phase별 문구/색상과 일반 180s TTL을 적용한다. launcher의 offline fallback 알림은 이전 `restart_required`를 물려받지 않는다. Lua/native 변경은 Balatro 재시작으로만 적용되며 TTL 경과는 적용을 의미하지 않는다.
- **parser**: `parse_json_flat()`은 전역 `json.decode`가 있으면 사용하고, 없으면 `is_complete_json_object()` 구조 검사 후 제한적 flat parser를 사용한다 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:976-1133`). fallback parser는 `[%w_]+` flat key의 string/number/true/false/null만 추출하고, `target_indices`, `recent_actions`, `top_candidates`, `hand_cards`, `hand_signature` 배열만 별도 파싱한다 (`:1081-1131`). **nested object/일반 배열/하이픈 키는 지원하지 않으므로** 신규 protocol 필드는 flat top-level key로 설계해야 한다.
- **제어 JSON 경로**: `write_control_file()`은 `fsd_hud_control.json`을 tmp 작성 후 `replace_file_atomic()`로 교체하고, payload는 `paused, auto_restart, compact, hud_x, hud_y, pacing, seq, updated_at` flat 필드다 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:1903-1944`). `replace_file_atomic()`은 Windows에서 direct rename 실패 시 target→`.bak`→tmp→target 순서로 백업 swap한다 (`:1842-1901`). 이 과정에서 target 파일이 잠시 존재하지 않을 수 있다.
- **F6–F10 / 마우스**: 키보드 `trigger_shortcut()`는 F6 pacing 토글, F7 compact, F8 pause, F9 `auto_restart` 토글, F10 manual launch를 수행한다. F10 수동 실행은 repo에 `sync_and_launch_live.ps1`가 있으면 detached WMI로 해당 런처를 호출해 최신 Release `.pt` 검증과 native/mod sync를 거치며 HUD 설정의 agent 실행 인자(`url`/`device`/`delay_ms`/`deck`/`stake`/`start_paused`/`auto_log_rotate`/repeat 등)를 보존 전달한다. 런처 스크립트가 없을 때만 직접/WMI VBS fallback을 사용한다. `love.keypressed` 훅은 `handle_keypressed()` 호출 후 **이전 keypressed도 항상 호출**한다 (`:3099-3105`). 마우스는 panel 내부 left click을 버튼/드래그/내부 소비로 처리하고, non-left도 panel 내부면 소비하며, `love.mousepressed`에서 consumed면 이전 handler를 호출하지 않는다 (`:3001-3034`, `:3107-3115`). `mousereleased`도 pointer capture/panel 내부면 소비한다 (`:3048-3069`, `:3125-3133`). F6–F10 버튼 사각형은 `draw_button_row()`가 계산한 `HUD.ui.buttons`와 일치한다 (`:2464-2563`, `:2917-2918`).
- **Track2 update notice와 HUD 표시**: HUD는 `HUD.update.line`이 있으면 full/mini panel 모두에 한 줄로 표시한다 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:2713-2715`, `:2760-2763`, `:2841-2844`, `:2896-2910`). `clear_update_line()`은 파일이 없거나 파싱 실패 시 호출된다 (`:2321-2325`, `:2344-2346`).

---

## 2. 프로세스 경계 & Source of Truth 매트릭스

| 프로세스 | 소유 상태(State of Truth) | 입력 신호 | 출력 신호 | IPC 파일/포트 | 타임아웃/실패 동작 | 근거 |
| --- | --- | --- | --- | --- | --- | --- |
| **Balatro + Exporter** (Lua mod, game process 내부) | public game phase(`current_phase`), `fsd_meta` readiness/fingerprint/terminal_state, payload/phase cache, TCP/fallback 전송 상태, pacing override 캐시, diag 상태 | `G` 공개 필드(phase, hand/jokers/shop/pack, round, GAME, E_MANAGER 등), `fsd_hud_control.json`의 `pacing` | PlayerView JSON NDJSON(TCP), atomic `fsd_player_view.json`, `fsd_meta`(`phase`, `state_fingerprint`, `phase_ready`, `anim_idle`, `round_eval_ready`, `terminal_state`, `pacing_mode_override`), diag log | TCP loopback `127.0.0.1:47830` (`DEFAULT_HOST/PORT`); fallback `fsd_player_view.json`; control `fsd_hud_control.json` read; diag `fsd_exporter_diag.log` | TCP 실패 시 atomic fallback(최소 0.5s 간격, backoff 0.25–2s); payload error 시 stats/에러; phase/ready edge는 0.1s 상한의 urgent push; pacing 파일 없음/오류 시 `pacing_mode_override=null`(CLI/default pacing) | `mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:3-8`, `:24-45`, `:62-77`, `:1427-1527`, `:1640-1752`, `:2816-2930`, `:2933-2955`, `:3096-3131`, `:3399-3498`, `:3802-3843`, `:3855-3877`, `:4103-4218` |
| **Python Agent** (`scripts/run_balatrobot_agent.py`) | single-instance lock, `TransitionState`, `paused`/`auto_restart`, control/pacing cache, overlap scheduler/cache, watchdog, restart/win/run 상태, HUD state payload | `gamestate` RPC 결과, exporter PlayerView/receiver, `fsd_meta`, `fsd_hud_control.json`, CLI args, timer/watchdog | action RPC(`play`, `discard`, `select`, `skip`, `cash_out`, `buy`, `use`, `pack`, `sell`, `reroll`, `next_round`, `rearrange`, `menu`, `start`), `fsd_hud_state.json`, lock heartbeat, JSONL/anomaly log, 종료 코드 | HTTP JSON-RPC `http://127.0.0.1:12346/` (client default); exporter receiver TCP `47830`; HUD `fsd_hud_state.json` / `fsd_hud_control.json`; `fsd_agent.lock`; `fsd_player_view.json` fallback | RPC timeout 기본 30s; msg 오류 `BalatroBotTransportError`/`ProtocolError`/`RPCError`; 연결 실패/`exit_on_disconnect` threshold 5; action transport recovery 3×0.5s; RPC+exporter 10s 미도달 watchdog 종료; state poll auto floor 0.15s, paused loop 0.2s; HUD state write OSError는 silent ignore | `scripts/run_balatrobot_agent.py:89-116`, `:254-318`, `:927-1023`, `:1578-1790`, `:2647-2661`, `:2954-3084`, `:3110-3184`, `:3590-3640`, `:3879-3985`, `:6156-6306`, `:6326-6391`; `src/balatro_fsd/bridge/balatrobot_adapter.py:1098-1315`; `src/balatro_fsd/bridge/companion_stream.py:75-88` |
| **BalatroFSD HUD** (Lua mod, game process 내부) | badge/status UI, action target snapshot, control UI prefs(`paused`, `auto_restart`, `compact`, `pacing`, `hud_x/y`), update notice UI, highlight 일회성 피드백, state/update signature cache, launch state | `fsd_hud_state.json`, `fsd_update_status.json`, `fsd_hud_control.json`(초기 prefs), `fsd_hud_config.json`, live `G` snapshot, keyboard/mouse, `fsd_agent.lock` + agent heartbeat | `fsd_hud_control.json`(F6–F9/드래그), agent launch/VBS/auto-sync 실행, HUD panel draw, `fsd_hud_launch.log` | Mods dir `fsd_hud_state.json`, `fsd_hud_control.json`, `fsd_hud_config.json`, `fsd_update_status.json`, `fsd_agent.lock`, `fsd_hud_launch.log`; no network port; live `G` read | state 0.2s poll, 1.0s forced reload; `updated_at` 10s stale → DISCONNECTED; action 2.5s stale clear; update status TTL 180/900s; 128KB 상한; 파일 없음/파손 시 마지막 상태 유지; agent active 판정 heartbeat 16s 또는 lock 30s; Windows control swap 중 파일 부재 가능 | `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:14-36`, `:128-161`, `:451-516`, `:1272-1310`, `:1903-1944`, `:2025-2228`, `:2250-2347`, `:2649-3134` |
| **BalatroBot RPC** (vendored external mod/process) | HTTP JSON-RPC 2.0 API와 게임 action 검증/실행 상태(서버가 요구 상태/endpoint 판정) | JSON-RPC request(`health`, `gamestate`, `start`, `menu`, `select`, `skip`, `play`, `discard`, `cash_out`, `buy`, `use`, `pack`, `sell`, `reroll`, `next_round`, `rearrange`) | JSON-RPC result/error (`BAD_REQUEST`, `INVALID_STATE`, `NOT_ALLOWED`, `INTERNAL_ERROR` 등), 게임 상태 갱신 | HTTP POST `/` `127.0.0.1:12346` (single-client non-blocking HTTP/1.1) | adapter가 `_RPC_STATE_GATES`/`_validate_phase`로 사전 차단; HTTP timeout/transport/protocol/RPC error를 예외로 변환; transient UI error는 제한 재시도, permanent는 거절/거부로 처리 | `vendor/jackdaw-balatro/third_party/balatrobot/v1.5.2/src/lua/core/server.lua:1-4`, `:73-79`; `vendor/jackdaw-balatro/third_party/balatrobot/v1.5.2/src/lua/settings.lua:7-8`, `:49`; `src/balatro_fsd/bridge/balatrobot_adapter.py:1027-1078`, `:1098-1315`, `:1972-2085`, `:4256-4274`, `:4730-4763`, `:4765-5037` |

### 2.1 현재 Source-of-Truth 요약

1. **Board phase/fingerprint**: 게임의 공개 상태이며, exporter가 `phase`와 `fsd_meta.state_fingerprint`(`public_state_fingerprint`)를 산출한다 (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:2720-2794`, `:2933-2955`, `:3096-3131`). Adapter/Agent는 exporter 또는 RPC 중 선택된 state source 결과를 소비한다 (`src/balatro_fsd/bridge/live_state_source.py:613-662`). 단 exporter는 MENU/SPLASH를 `selecting_hand`로 collapse할 수 있다 (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1487-1517`).
2. **Inference decision / execution**: policy가 `ActionDecision`을 만들고 `UXGuard.apply_mode_gate()`가 `should_execute`를 설정하지만 (`src/balatro_fsd/strategy/rl_policy.py:1260-1274`; `src/balatro_fsd/strategy/base.py:24-38`), 현재 agent는 `should_execute`를 실행 게이트로 사용하지 않는다 (`scripts/run_balatrobot_agent.py:2410-2470`, `:5020-5245`). 실제 action 검증은 `select_safe_plan()` + `ActionTranslator`가 담당한다 (`:2442-2469`; `src/balatro_fsd/bridge/balatrobot_adapter.py:4745-4763`).
3. **Control (pause/auto_restart/pacing)**: HUD가 `fsd_hud_control.json`을 쓰고 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:1903-1944`), Agent와 Exporter가 각각 읽는다 (Agent `scripts/run_balatrobot_agent.py:3070-3084`; Exporter `mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:2879-2930`). `pacing`은 exporter `fsd_meta.pacing_mode_override`를 통해 Agent에 우선 적용되고, 없으면 Agent의 control/CLI 순으로 fallback한다 (`scripts/run_balatrobot_agent.py:3086-3094`).
4. **Presentation state**: Agent가 `fsd_hud_state.json`을 원자적으로 쓰고 (`scripts/run_balatrobot_agent.py:947-962`, `:2954-3039`), HUD는 read-only로 표시한다 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:2025-2228`). HUD는 `G`를 직접 읽어 live mismatch를 검사한다 (`:451-516`).

---

## 3. 프로세스별 Target FSM (To-Be)

공통 원칙: **board 상태가 바뀔 때만 1회 추론**하고, UI highlight 변화는 추론/승인 유효성을 깨지 않는다. 모든 실행은 `decision.should_execute == True` AND live authority gate를 통과해야 한다. 파일 protocol은 기존 flat JSON parser 제약(`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:1081-1131`)을 피하기 위해 flat key만 사용한다.

### 3.1 Python Agent FSM

#### 3.1.1 Mermaid `stateDiagram-v2`

```mermaid
stateDiagram-v2
    [*] --> DISCONNECTED: 프로세스 시작
    DISCONNECTED --> WAITING_FOR_RUN: 연결 성공 + 비활성 런
    DISCONNECTED --> INFERRING: 연결 성공 + 활성 런 확인
    DISCONNECTED --> DISCONNECTED: 재연결 대기
    WAITING_FOR_RUN --> INFERRING: 활성 phase + board_fingerprint 확보
    WAITING_FOR_RUN --> TRANSITIONING: auto_restart=on + MENU/terminal 재시작
    WAITING_FOR_RUN --> PAUSED: F8 pause
    TRANSITIONING --> INFERRING: stable phase + anim_idle + cooldown 종료
    TRANSITIONING --> WAITING_FOR_RUN: 재시작 off/중지/식별자 부족
    TRANSITIONING --> DISCONNECTED: RPC 전송/타임아웃 실패
    TRANSITIONING --> PAUSED: F8 pause
    PAUSED --> INFERRING: resume + 활성 런
    PAUSED --> WAITING_FOR_RUN: resume + 비활성 런
    INFERRING --> DWELL: FSD 추론 완료
    INFERRING --> AWAIT_CONFIRM: Auto Pilot 추론 완료
    INFERRING --> AWAIT_MANUAL: Hint 추론 완료 + should_execute=false
    DWELL --> EXECUTING: dwell 만료 + board_fingerprint 유지
    DWELL --> INFERRING: board_fingerprint 변경
    DWELL --> AWAIT_CONFIRM: 모드 전환 Auto Pilot + 캐시 유효
    DWELL --> AWAIT_MANUAL: 모드 전환 Hint + 캐시 유효
    DWELL --> PAUSED: F8 pause
    AWAIT_CONFIRM --> EXECUTING: confirm_seq 증가 + board_fingerprint 일치
    AWAIT_CONFIRM --> INFERRING: confirm_board_fp 불일치/stale 또는 board_fingerprint 변경
    AWAIT_CONFIRM --> DWELL: 모드 전환 FSD + 캐시 유효
    AWAIT_CONFIRM --> AWAIT_MANUAL: 모드 전환 Hint + 캐시 유효
    AWAIT_CONFIRM --> PAUSED: F8 pause
    AWAIT_MANUAL --> INFERRING: board_fingerprint 변경 (수동 실행)
    AWAIT_MANUAL --> DWELL: 모드 전환 FSD + 캐시 유효
    AWAIT_MANUAL --> AWAIT_CONFIRM: 모드 전환 Auto Pilot + 캐시 유효
    AWAIT_MANUAL --> PAUSED: F8 pause
    EXECUTING --> TRANSITIONING: 단일 action RPC 성공
    EXECUTING --> INFERRING: refusal/UI retry 소진 후 재추론
    EXECUTING --> DISCONNECTED: transport 실패/복구 소진/watchdog
    DWELL --> DISCONNECTED: state RPC/transport 실패
    AWAIT_CONFIRM --> DISCONNECTED: state RPC/transport 실패
    AWAIT_MANUAL --> DISCONNECTED: state RPC/transport 실패
    INFERRING --> DISCONNECTED: state/RPC/watchdog 실패
    note right of DWELL
        FSD 전용. board_fingerprint가
        유지되는 동안 ui_fingerprint만
        변해도 재추론하지 않는다.
    end note
    note right of AWAIT_CONFIRM
        Auto Pilot 전용. 승인은
        confirm_seq 단조 증가와
        board_fingerprint 일치가
        모두 필요하다.
    end note
    note right of AWAIT_MANUAL
        Hint 전용. should_execute=false로
        EXECUTING 진입이 차단된다.
    end note
```

#### 3.1.2 전이 테이블

| 현재 노드 | 이벤트/트리거 | 추론 여부 | 대기 시그널 | 생성 시그널 | 다음 노드 | 적용 모드 |
| --- | --- | --- | --- | --- | --- | --- |
| `[*]` | 프로세스 시작, lock 획득 후 초기 상태 | 아니오 | `health`/초기 state | `state.status=DISCONNECTED` 또는 초기 대기 상태 | `DISCONNECTED` | 공통 |
| `DISCONNECTED` | RPC health/state 복구 + 비활성 런(`MENU`/`SPLASH`/`UNKNOWN` 또는 terminal & auto off) | 아니오 | `gamestate`/PlayerView 폴링 | `state.status=WAITING_FOR_RUN`, overlay hidden | `WAITING_FOR_RUN` | 공통 |
| `DISCONNECTED` | RPC health/state 복구 + 활성 phase와 `board_fingerprint` 확보 | 아니오(다음 노드에서 1회) | `gamestate`/PlayerView | `state.status=INFERRING` 준비 | `INFERRING` | 공통 |
| `DISCONNECTED` | RPC+exporter 양쪽 10s 미도달, watchdog closed | 아니오 | 없음(프로세스 종료) | `state.status=DISCONNECTED` final write, overlay hidden | 프로세스 종료 | 공통 |
| `WAITING_FOR_RUN` | 활성 phase + `board_fingerprint` 확보, paused=false | 예정(INFERRING에서 1회) | `fsd_meta`/`gamestate`, `control.paused` | `state.status=INFERRING`, mode 전달 | `INFERRING` | 공통 |
| `WAITING_FOR_RUN` | auto_restart=on + `MENU`/terminal 재시작 트리거, paused=false | 아니오 | stable MENU poll/cooldown/`anim_idle` | `state.status=TRANSITIONING`, overlay hidden | `TRANSITIONING` | 공통 |
| `WAITING_FOR_RUN` | `control.paused=true` | 아니오 | `control.paused` | `state.status=PAUSED` | `PAUSED` | 공통 |
| `TRANSITIONING` | `menu()`/`start()` 진행 후 stable phase + `anim_idle` + post-start cooldown 종료 | 아니오(다음 노드에서 1회) | stable polls/cooldown/`anim_idle` | `state.status=TRANSITIONING` 유지, overlay hidden | `INFERRING` | 공통 |
| `TRANSITIONING` | 재시작 취소/off/identity 부족/일시 중지 | 아니오 | `control.paused`/`auto_restart`/identity | `state.status=WAITING_FOR_RUN` 또는 `PAUSED` | `WAITING_FOR_RUN` 또는 `PAUSED` | 공통 |
| `TRANSITIONING` | RPC 전송/타임아웃/프로토콜 실패 | 아니오 | 재시도 backoff | `state.status=DISCONNECTED` | `DISCONNECTED` | 공통 |
| `PAUSED` | `control.paused=false`, 활성 런 유지 | 아니오(캐시 없으면 INFERRING에서 1회) | `control.paused`, state | `state.status=INFERRING` 준비 | `INFERRING` | 공통 |
| `PAUSED` | `control.paused=false`, 비활성 런 | 아니오 | `control.paused`, state | `state.status=WAITING_FOR_RUN` | `WAITING_FOR_RUN` | 공통 |
| `INFERRING` | `board_fingerprint` 캐시 miss, 새 보드 | 예: `decide()` 1회(단일 forward) | state/fetch 완료 | `state.status=INFERRING`, decision cache(`board_fingerprint`), overlay payload 준비 | `DWELL` | FSD |
| `INFERRING` | `board_fingerprint` 캐시 miss, 새 보드 | 예: `decide()` 1회(단일 forward) | state/fetch 완료 | `state.status=INFERRING`, decision cache, `target_indices`/`top_candidates` | `AWAIT_CONFIRM` | Auto Pilot |
| `INFERRING` | `board_fingerprint` 캐시 miss, 새 보드 | 예: `decide()` 1회(단일 forward) | state/fetch 완료 | `state.status=AWAIT_MANUAL`, `should_execute=false`, Top-1 overlay | `AWAIT_MANUAL` | Hint |
| `INFERRING` | 같은 `board_fingerprint` 캐시 hit | 아니오 | decision cache | `state.status` 대기 노드, overlay 재사용 | `DWELL` / `AWAIT_CONFIRM` / `AWAIT_MANUAL` | 모드별 |
| `DWELL` | dwell timer 만료 + `board_fingerprint` 동일 + `anim_idle`/phase 안정 | 아니오 | dwell 타이머, `fsd_meta` | `state.status=DWELL`, `dwell_active=true`, overlay 표시 | `EXECUTING` | FSD |
| `DWELL` | `board_fingerprint` 변경 | 아니오(새 보드에서 INFERRING 1회) | PlayerView/fsd_meta | overlay hidden, cache invalidate, `state.status=INFERRING` | `INFERRING` | FSD |
| `DWELL` | `ui_fingerprint`만 변경(카드 선택만 변경) | 아니오 | `ui_fingerprint` | overlay 유지, 추론/실행 타이머 변경 없음 | `DWELL` | FSD |
| `DWELL` | `control.mode` 전환(F5) + 캐시 유효 | 아니오 | `control.mode`, `mode_seq` | 권한 재평가, overlay 유지 | `AWAIT_CONFIRM` | Auto Pilot |
| `DWELL` | `control.mode` 전환(F5) + 캐시 유효 | 아니오 | `control.mode`, `mode_seq` | `should_execute=false`, overlay 유지 | `AWAIT_MANUAL` | Hint |
| `DWELL` | `control.paused=true` | 아니오 | `control.paused` | `state.status=PAUSED` | `PAUSED` | FSD |
| `AWAIT_CONFIRM` | `control.confirm_seq > last_consumed` AND `control.confirm_board_fp == state.board_fingerprint` AND frame/phase 유효 | 아니오 | 30–50ms fast-poll control | `confirm_ack_seq=confirm_seq, result=accepted`; 단일 실행 permit | `EXECUTING` | Auto Pilot |
| `AWAIT_CONFIRM` | `confirm_seq` 증가했지만 `confirm_board_fp != board_fingerprint` 또는 phase/frame 불일치 | 아니오(새 보드에서 INFERRING 1회) | fast-poll control + 최신 state | `confirm_ack_seq, result=rejected_stale`; cache invalidate | `INFERRING` | Auto Pilot |
| `AWAIT_CONFIRM` | `ui_fingerprint`만 변경(사용자 카드 직접 클릭) | 아니오 | `ui_fingerprint` | `highlight_owner=yielded`; 승인 무효화/재추론 없음 | `AWAIT_CONFIRM` | Auto Pilot |
| `AWAIT_CONFIRM` | `board_fingerprint` 변경(승인 없음) | 아니오(새 보드에서 INFERRING 1회) | PlayerView/fsd_meta | overlay hidden, cache invalidate | `INFERRING` | Auto Pilot |
| `AWAIT_CONFIRM` | `control.mode` 전환(F5) + 캐시 유효 | 아니오 | `control.mode`, `mode_seq` | FSD 실행 권한으로 재평가 | `DWELL` | FSD |
| `AWAIT_CONFIRM` | `control.mode` 전환(F5) + 캐시 유효 | 아니오 | `control.mode`, `mode_seq` | `should_execute=false`, 승인 대기 해제 | `AWAIT_MANUAL` | Hint |
| `AWAIT_CONFIRM` | `control.paused=true` | 아니오 | `control.paused` | `state.status=PAUSED` | `PAUSED` | Auto Pilot |
| `AWAIT_MANUAL` | `board_fingerprint` 변경(사용자 수동 실행) | 아니오(새 보드에서 INFERRING 1회) | PlayerView/fsd_meta | overlay hidden, cache invalidate | `INFERRING` | Hint |
| `AWAIT_MANUAL` | `ui_fingerprint`만 변경(사용자 선택/해제) | 아니오 | `ui_fingerprint` | overlay/힌트 유지, RPC 없음 | `AWAIT_MANUAL` | Hint |
| `AWAIT_MANUAL` | `confirm_seq`/Space 승인 신호 수신 | 아니오 | fast-poll control | `confirm_ack=rejected_mode`; 실행 path 진입 금지 | `AWAIT_MANUAL` | Hint |
| `AWAIT_MANUAL` | `control.mode` 전환(F5) + 캐시 유효 | 아니오 | `control.mode`, `mode_seq` | FSD 권한으로 재평가 | `DWELL` | FSD |
| `AWAIT_MANUAL` | `control.mode` 전환(F5) + 캐시 유효 | 아니오 | `control.mode`, `mode_seq` | 승인 대기로 전환 | `AWAIT_CONFIRM` | Auto Pilot |
| `AWAIT_MANUAL` | `control.paused=true` | 아니오 | `control.paused` | `state.status=PAUSED` | `PAUSED` | Hint |
| `EXECUTING` | 단일 action RPC 성공(command batch는 검증 후 1회 실행) | 아니오 | RPC response | `state.status=EXECUTING` → overlay hidden; `action_ack`/다음 transition 대기 | `TRANSITIONING` | 공통 |
| `EXECUTING` | RPC refusal/UI retry 소진/IllegalAction | 아니오 | 거절된 action set | rejected action cache, backoff, overlay hidden | `INFERRING` | 공통 |
| `EXECUTING` | transport/protocol 실패, recovery 소진 또는 watchdog | 아니오 | recovery 시도 | `state.status=DISCONNECTED` | `DISCONNECTED` | 공통 |
| `INFERRING` / `DWELL` / `AWAIT_CONFIRM` / `AWAIT_MANUAL` | state/RPC/transport 실패 또는 watchdog 10s | 아니오 | 재연결/health | `state.status=DISCONNECTED`, overlay hidden | `DISCONNECTED` | 공통 |

**To-Be 불변식**
- `INFERRING`은 `board_fingerprint` 캐시 miss일 때만 실제 model forward를 1회 수행한다. 동일 `board_fingerprint`에서 `ui_fingerprint`/highlight만 변하면 `INFERRING`을 재진입하지 않는다.
- `EXECUTING`은 오직 다음 중 하나로만 진입한다: (a) FSD에서 `decision.should_execute == True` 및 dwell 완료, (b) Auto Pilot에서 `confirm_seq` 단조 증가 + `confirm_board_fp == board_fingerprint` + `decision.should_execute == True`. Hint에서는 절대 진입하지 않는다.
- `confirm_ack`은 `confirm_seq`당 정확히 1회 기록하며, 같은 `confirm_seq`를 중복 실행하지 않는다(idempotency).
- `TRANSITIONING` 동안 HUD overlay는 hidden이며, stable phase/`anim_idle`/fingerprint 변경이 확인될 때까지 inference/execution을 하지 않는다.

### 3.2 BalatroFSD HUD FSM

HUD FSM은 **카드 overlay/승인 상호작용 레이어**의 상태다. 하단 상태 패널은 별도로 항상 렌더링될 수 있으며, overlay는 `HIDDEN`일 때 그리지 않는다.

```mermaid
stateDiagram-v2
    [*] --> DISCONNECTED: HUD 로드
    DISCONNECTED --> HIDDEN: state fresh 10s 이내 + status not DISCONNECTED
    DISCONNECTED --> DISCONNECTED: state stale 10s 이상 또는 missing
    HIDDEN --> RENDER_OVERLAY: state fresh 2.5s 이내 + selecting_hand + 유효 Top-1 + G.OVERLAY_MENU=false + frame_id 일치
    RENDER_OVERLAY --> HIGHLIGHT_OWNED: overlay가 Top-1 조합을 소유하고 G.hand.highlighted가 추천과 일치/중립
    RENDER_OVERLAY --> HIGHLIGHT_YIELDED: 사용자 선택 ui_fingerprint로 highlight가 추천과 불일치
    RENDER_OVERLAY --> HIDDEN: G.OVERLAY_MENU=true 또는 stale 2.5s 이상 또는 transition state 또는 frame_id/board_fingerprint mismatch
    HIGHLIGHT_OWNED --> HIGHLIGHT_YIELDED: G.hand.highlighted/ui_fingerprint 변경
    HIGHLIGHT_YIELDED --> HIGHLIGHT_OWNED: 선택 해제/추천 조합 복귀 같은 board_fingerprint
    HIGHLIGHT_OWNED --> CONFIRM_PENDING: Auto Pilot + Space 승인 + board_fingerprint 일치
    HIGHLIGHT_YIELDED --> HIDDEN: board_fingerprint 변경 또는 stale/transition 또는 frame_id mismatch
    HIGHLIGHT_OWNED --> HIDDEN: G.OVERLAY_MENU/stale 2.5s 이상/transition/frame_id mismatch/DISCONNECTED stale 10s 이상
    CONFIRM_PENDING --> HIDDEN: confirm_ack accepted 또는 rejected_stale/rejected_mode 또는 stale/transition
    CONFIRM_PENDING --> CONFIRM_PENDING: ack 대기 제한 시간 내
    CONFIRM_PENDING --> HIGHLIGHT_YIELDED: 사용자 카드 클릭 ui_fingerprint만 변경
    HIDDEN --> DISCONNECTED: state stale 10s 이상 또는 missing/status DISCONNECTED
    RENDER_OVERLAY --> DISCONNECTED: state stale 10s 이상
    HIGHLIGHT_YIELDED --> DISCONNECTED: state stale 10s 이상
    CONFIRM_PENDING --> DISCONNECTED: state stale 10s 이상
```

| 현재 HUD 노드 | 전이 조건 | 다음 노드 | 동작 |
| --- | --- | --- | --- |
| `DISCONNECTED` | `updated_at` 10s 이내이고 status가 `DISCONNECTED`가 아니며 active `selecting_hand` 후보가 있음 | `HIDDEN` | overlay 생성 전 중간 상태. 상태 패널은 별도 표시 |
| `DISCONNECTED` | `updated_at` 없음/10s 초과 또는 파일 파손/agent status `DISCONNECTED` | `DISCONNECTED` | overlay 미표시, 상태 패널 `DISCONNECTED` 배지 |
| `HIDDEN` | state fresh(<2.5s), `phase=selecting_hand`, Top-1 존재, `G.OVERLAY_MENU` 아님, `frame_id`/`board_fingerprint` 일치, mode `fsd`/`autopilot`/`hint` | `RENDER_OVERLAY` | overlay 그리기. `target_indices`를 카드 위치에 맞춰 강조(게임 `G.hand.highlighted`는 변경하지 않음) |
| `RENDER_OVERLAY` | overlay 소유 highlight가 추천 조합과 일치하고 `ui_fingerprint`가 기대값과 일치 | `HIGHLIGHT_OWNED` | 소유권 획득 표시 |
| `RENDER_OVERLAY` | live `G.hand.highlighted`가 추천과 다름 또는 `ui_fingerprint` 변경 | `HIGHLIGHT_YIELDED` | highlight 소유권 양보, overlay는 유지하되 클릭/선택을 가로채지 않음 |
| `HIGHLIGHT_OWNED` | live `G.hand.highlighted` 변경(사용자 카드 클릭) | `HIGHLIGHT_YIELDED` | Agent에 `ui_fingerprint`만 전달되는 상황; overlay는 클릭-through, Agent 재추론 금지 |
| `HIGHLIGHT_OWNED` | Auto Pilot + Space 키, `confirm_board_fp == state.board_fingerprint`, pending 아님 | `CONFIRM_PENDING` | `fsd_hud_control.json`에 `confirm_seq` 1 증가 + `confirm_board_fp` 기록 |
| `HIGHLIGHT_OWNED` / `RENDER_OVERLAY` / `HIGHLIGHT_YIELDED` | `G.OVERLAY_MENU` truthy, stale ≥2.5s, transition state(phase≠selecting_hand 또는 agent status가 `TRANSITIONING`/`WAITING_FOR_RUN`/`PAUSED`/`DISCONNECTED`), `frame_id` mismatch, `board_fingerprint` mismatch | `HIDDEN` | overlay 즉시 제거(상태 패널은 유지 가능) |
| `CONFIRM_PENDING` | Agent state에 `confirm_ack_seq == confirm_seq`이고 `result=accepted` | `HIDDEN` | overlay 숨김; Agent가 EXECUTING/TRANSITIONING 진행 |
| `CONFIRM_PENDING` | `result=rejected_stale`/`rejected_mode` 또는 `board_fingerprint`/`frame_id` mismatch | `HIDDEN` | overlay 숨김; 다음 fresh state에서 재렌더 |
| `CONFIRM_PENDING` | 사용자 카드 직접 클릭(ui_fingerprint만 변경) | `HIGHLIGHT_YIELDED` | 승인 대기 취소 표시, Agent는 보드 불변으로 재추론하지 않음 |
| 임의 overlay 상태 | state stale ≥10s, `updated_at` missing, status DISCONNECTED | `DISCONNECTED` | overlay 제거 + 배지 `DISCONNECTED` |

**숨김 조건 명시 (To-Be)**

| 숨김 조건 | 판정식 | 현재 As-Is | To-Be 동작 |
| --- | --- | --- | --- |
| `G.OVERLAY_MENU` | `type(G)=="table" and G.OVERLAY_MENU` truthy | 검사 없음 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:2649-2926`, `:3091-3097`) | overlay 즉시 `HIDDEN` |
| stale ≥2.5s | `state_refresh_age`/`action_age >= HUD.ACTION_STALE_S` | `Now:`/`Top:`만 clear (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:788-809`) | overlay도 `HIDDEN` |
| transition 상태 | agent status `TRANSITIONING`/`WAITING_FOR_RUN`/`DISCONNECTED`/`LAUNCHING...` 또는 phase≠`selecting_hand`/`board_fingerprint` 변경 직후 | 별도 overlay 없음 | overlay `HIDDEN` |
| `frame_id` mismatch | overlay에 결합된 `frame_id != live/fsd_meta frame_id` | `frame_id` 필드 자체 없음 (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:2933-2955`) | overlay `HIDDEN`, 새 decision 전까지 표시 금지 |
| stale ≥10s | `updated_at` 기준 wall age > `STALE_TIMEOUT_S` | 상태 패널 `DISCONNECTED` (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:2097-2105`) | overlay `DISCONNECTED`/`HIDDEN` |

---

## 4. 프로세스 간 시퀀스 다이어그램 (To-Be)

### 4.1 FSD 모드: stable state → 1회 추론 → card_overlays → DWELL → EXECUTING RPC → TRANSITIONING(overlay hidden)

```mermaid
sequenceDiagram
    autonumber
    participant G as Balatro_Exporter
    participant F as IPC_Files
    participant A as Python_Agent
    participant H as BalatroFSD_HUD
    participant R as BalatroBot_RPC
    G->>A: PlayerView phase=selecting_hand, board_fingerprint=F1, anim_idle=true
    A->>A: board_fingerprint 캐시 miss -> decide() 1회
    A->>F: fsd_hud_state.json (mode=fsd, status=INFERRING, board_fingerprint=F1, target_indices=[0,2,5], card_overlays)
    F->>H: poll state (0.2s) -> Top-1 card_overlays
    H->>H: HIDDEN -> RENDER_OVERLAY -> HIGHLIGHT_OWNED (frame_id F1 일치)
    A->>A: DWELL timer 시작 (ui_fingerprint 변화 무시)
    A->>F: fsd_hud_state.json status=DWELL, dwell_active=true
    F->>H: poll state -> DWELL badge
    A->>R: DWELL 만료 후 단일 action RPC play(cards=[0,2,5])
    A->>F: fsd_hud_state.json status=EXECUTING
    R-->>A: result ok
    A->>F: fsd_hud_state.json status=TRANSITIONING, overlay hidden
    F->>H: poll state -> overlay HIDDEN
    G-->>A: 새 PlayerView board_fingerprint=F2, phase 변경/anim_idle
    A->>A: TRANSITIONING 종료 -> 캐시 무효화 -> INFERRING 1회
    A->>F: 다음 fsd_hud_state.json (board_fingerprint=F2)
```

### 4.2 Auto Pilot 모드: Space 승인 vs 사용자 카드 직접 클릭

```mermaid
sequenceDiagram
    autonumber
    participant G as Balatro_Exporter
    participant F as IPC_Files
    participant H as BalatroFSD_HUD
    participant A as Python_Agent
    participant R as BalatroBot_RPC
    A->>F: fsd_hud_state.json (mode=autopilot, status=AWAIT_CONFIRM, board_fingerprint=F1, target_indices)
    F->>H: poll state -> RENDER_OVERLAY -> HIGHLIGHT_OWNED
    alt Space 승인
        H->>F: write fsd_hud_control.json (confirm_seq=N+1, confirm_board_fp=F1, mode=autopilot)
        A->>F: 30–50ms os.stat/control fast-poll -> confirm_seq > last 확인
        A->>A: confirm_board_fp == board_fingerprint(F1) 검증
        A->>F: write fsd_hud_state.json confirm_ack_seq=N+1, result=accepted
        F->>H: poll state -> CONFIRM_PENDING 종료
        A->>R: 단일 action RPC 실행 (1회)
        A->>F: state status=EXECUTING -> TRANSITIONING, overlay HIDDEN
        R-->>A: result ok
        G-->>A: PlayerView board_fingerprint=F2
        A->>A: F2 캐시 무효화 -> INFERRING 1회
        A->>F: 다음 Top-1 overlay 상태
    else 사용자 카드 직접 클릭 (승인 없음)
        G->>H: live G read, G.hand.highlighted 변경 (ui_fingerprint U1 -> U2, board_fingerprint F1 유지)
        H->>H: HIGHLIGHT_OWNED -> HIGHLIGHT_YIELDED
        A->>A: ui_fingerprint만 변경 확인 -> 재추론/승인 소비 없음
        A->>F: state 유지 (board_fingerprint=F1, AWAIT_CONFIRM)
        G->>G: 사용자가 직접 Play 실행 (Balatro UI)
        G-->>A: PlayerView board_fingerprint=F2 (phase/board 변경)
        A->>A: 캐시 무효화 -> INFERRING 1회
        A->>F: overlay 재렌더 상태, HIDDEN 해제
    end
```

### 4.3 Hint 모드: INFERRING → AWAIT_MANUAL (실행 차단) → 수동 action → 재추론

```mermaid
sequenceDiagram
    autonumber
    participant G as Balatro_Exporter
    participant F as IPC_Files
    participant A as Python_Agent
    participant H as BalatroFSD_HUD
    participant R as BalatroBot_RPC
    G->>A: PlayerView board_fingerprint=F1, phase=selecting_hand
    A->>A: INFERRING 1회 (policy mode=ADVISOR/Hint, should_execute=false)
    A->>F: write fsd_hud_state.json (mode=hint, status=AWAIT_MANUAL, top-1 target_indices, board_fingerprint=F1)
    F->>H: poll state -> RENDER_OVERLAY -> HIGHLIGHT_OWNED (읽기 전용 overlay)
    A->>A: should_execute=false -> EXECUTING 경로 차단
    Note over A,R: Hint 모드에서는 action RPC를 절대 전송하지 않음
    G->>H: 사용자 수동 카드 선택/Play (게임 UI)
    G-->>A: PlayerView board_fingerprint=F2 (변경)
    A->>A: AWAIT_MANUAL -> 캐시 무효화 -> INFERRING 1회
    A->>F: write 새 Top-1 overlay (F2)
    F->>H: poll state -> HIDDEN 해제 / 새 overlay
```

### 4.4 예외/복구: stale confirm 거절, RPC failure, 10s watchdog → DISCONNECTED recovery

```mermaid
sequenceDiagram
    autonumber
    participant G as Balatro_Exporter
    participant F as IPC_Files
    participant H as BalatroFSD_HUD
    participant A as Python_Agent
    participant R as BalatroBot_RPC
    Note over H,A: (a) stale confirm 거절
    H->>F: write control confirm_seq=N+1, confirm_board_fp=F_old
    F->>A: fast-poll control read
    G-->>A: 최신 PlayerView board_fingerprint=F_new
    A->>A: F_old != F_new -> 승인 거절
    A->>F: write state confirm_ack_seq=N+1, result=rejected_stale
    F->>H: poll state -> overlay HIDDEN
    A->>A: 새 board_fingerprint F_new 기준 INFERRING 1회
    Note over A,R: (b) RPC 실패/복구
    A->>R: action RPC
    R-->>A: transport/protocol error 또는 ui_not_ready
    A->>A: 제한 재시도 / gamestate recovery (3회 × 0.5s)
    alt 복구 성공
        A->>F: write state status=TRANSITIONING -> INFERRING
    else 복구 실패
        A->>F: write state status=DISCONNECTED, overlay HIDDEN
    end
    Note over A,H: (c) RPC + exporter 10s watchdog / DISCONNECTED recovery
    A->>A: GameClosedWatchdog closed (10s both unreachable) 또는 exit_on_disconnect threshold
    A->>F: finally write state.status=DISCONNECTED (final write)
    F->>H: poll state -> updated_at 10s 초과 또는 status DISCONNECTED
    H->>H: DISCONNECTED 배지, overlay HIDDEN
    alt 재기동/재연결
        H->>A: F10 manual launch 또는 auto-launch / 새 프로세스
        A->>G: health/gamestate + PlayerView 연결
        A->>F: write fresh state (WAITING_FOR_RUN 또는 INFERRING)
        F->>H: poll state -> DISCONNECTED -> HIDDEN -> overlay 재개
    else 계속 미도달
        A->>A: 재시도/backoff 유지 또는 프로세스 종료
        H->>H: DISCONNECTED/HIDDEN 유지
    end
```

---

## 5. Invariants & As-Is vs To-Be Gap Analysis

### 5.1 Fingerprint 분리: `board_fingerprint` vs `ui_fingerprint`

#### As-Is 증거

- **`public_state_fingerprint(g)`은 highlight를 포함하지 않는다**: phase, ante, round, dollars, chips, skips, hands/discards counters, reroll, back/stake, blind, public card 상태(hand/jokers/consumables, visible shop/pack)만 누적하고 `stable_hash_hex`로 해시한다 (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:2720-2794`). `public_card_state_token()`은 `facing=="back"`이면 `"back"`만, 공개 카드도 center/base/edition/seal/debuff/cost/ability만 사용한다 (`:2682-2705`). 이 함수 범위 어디에도 `highlighted`/`is_selected`가 없다.
- **하지만 dirty `fingerprint_state(g, now)`은 highlight를 포함한다**: `card_fp()`가 `hl=`로 `card.highlighted`/`card.is_selected`를 넣고 (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:2220`), `hand.highlighted`/`hand.highlighted_count`를 추가한다 (`:2508-2511`; `highlighted_fp` 구현 `:2234-2262`).
- **export되는 `fsd_meta.state_fingerprint`는 board fingerprint다**: `meta.state_fingerprint = public_state_fingerprint(g)` (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:2938`). `fingerprint_state()`는 dirty 감지용으로만 쓰이고 (`:4169-4177`), `state_fingerprint`를 dirty fingerprint에 포함시킨다 (`:2319`).
- **PlayerView/Adapter에는 highlight 필드가 없다**: `FSD_META_KEYS`는 `state_fingerprint`만 허용하며 `ui_fingerprint`/`frame_id`는 없다 (`src/balatro_fsd/bridge/player_view_adapter.py:172-191`, 추출 `:194-221`). PlayerView 카드 키 목록에도 highlight가 없다 (`:117-135`; hand 변환 `:778-811`).
- **Agent의 보조 fingerprint**: `_gamestate_fingerprint(snapshot)`은 phase/ante/round/dollars/hands/discards/chips/blind_chips + hand (sort_id,rank,suit) + jokers/consumables/shop/pack key만 사용하며 highlighted를 포함하지 않는다 (`scripts/run_balatrobot_agent.py:2347-2366`).
- **HUD live snapshot**: `read_live_game_snapshot()`은 `G.hand.cards`에서 short card token만 읽고 highlight를 읽지 않는다 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:451-516`).

#### 왜 두 fingerprint가 필요한가 (To-Be invariant)

| Fingerprint | 포함 대상 | 소비자 | 용도 |
| --- | --- | --- | --- |
| `board_fingerprint` | 현재 `public_state_fingerprint`(phase, 판돈/라운드/카운터, 공개 hand/jokers/consumables/shop/pack) | Agent inference cache, DWELL 만료 검증, Auto Pilot 승인 검증, stale confirm 거절, transition 감지 | 보드가 실제로 변했을 때만 재추론/승인 유효성 판단. highlight-only 변화로 추론 cache를 깨지 않는다. |
| `ui_fingerprint` | `G.hand.highlighted`의 card identity/order + `highlighted_count`(또는 동등한 selection hash) | HUD highlight ownership/yield(`HIGHLIGHT_OWNED` ↔ `HIGHLIGHT_YIELDED`), Agent의 승인 무효화 금지 판정 | 사용자의 카드 클릭과 HUD의 추천 강조를 구분. `board_fingerprint`는 불변이므로 재추론/실행을 트리거하지 않는다. |

- **현재 구조의 위험**: dirty `fingerprint_state()`는 highlight 변화마다 payload 재빌드를 유발하지만 (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:2220`, `:2509-2510`, `:4169-4182`), 최종 payload가 동일하면 `payload == _last_payload`에서 전송을 생략한다 (`:4200-4208`). 따라서 Agent는 highlight 변화를 `PlayerView`로 받지 못하고, HUD는 live `G`를 직접 읽지 않는 한 yield를 감지할 수 없다. 반대로 `state_fingerprint` 대신 dirty fingerprint를 승인/추론 키로 쓰면 사용자의 카드 선택만으로 DWELL/승인이 깨지는 jitter가 발생한다.
- **To-Be 변경 범위**:
  - Exporter: 기존 `fsd_meta.state_fingerprint`를 `board_fingerprint` 의미로 고정(필드명 호환 유지), `fsd_meta.ui_fingerprint`와 `fsd_meta.frame_id` 신설. `ui_fingerprint`는 `highlighted_fp()` (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:2234-2262`)와 `highlighted_count`를 안정 해시로 요약한다. `frame_id`는 실제 전달되는 PlayerView마다 증가시켜 highlight-only rebuild가 전송/프레임을 증가시키지 않게 한다.
  - Adapter: `FSD_META_KEYS` (`src/balatro_fsd/bridge/player_view_adapter.py:172-191`)에 `ui_fingerprint`, `frame_id`(그리고 필요 시 `board_fingerprint` alias)를 추가한다. `PlayerViewAdapter` snapshot에는 highlight를 넣지 않는다(Public-State-Only 유지).
  - Agent: inference/approval/DWELL cache는 `board_fingerprint`만 사용; `confirm_board_fp`도 `board_fingerprint`와 비교한다. `ui_fingerprint`는 로그/ownership 판정에만 쓰고 cache를 무효화하지 않는다.
  - HUD: live `G.hand.highlighted` 또는 `fsd_meta.ui_fingerprint`로 yield를 감지한다. `frame_id` mismatch는 overlay를 hidden 처리한다.

### 5.2 UXGuard의 기존 `autopilot` 의미 vs HUD 3단계 Auto Pilot 충돌

#### As-Is

- `OperationMode`는 `ADVISOR`, `AUTOPILOT`, `FSD` 3값이다 (`src/balatro_fsd/schema.py:12-15`).
- `UXGuard.apply_mode_gate()`는 `ADVISOR`는 항상 `should_execute=false`, `AUTOPILOT`은 `phase == SELECTING_HAND`이고 action이 `{"PlayHand","Discard","SwapJokersRight","SwapJokersLeft"}`인 경우에만 `should_execute=true`, `FSD`는 `action is not None`이면 true로 설정한다 (`src/balatro_fsd/strategy/base.py:24-38`).
- `TokenTransformerPolicy._decide_impl()`은 `should_execute=False`로 `ActionDecision`을 만든 뒤 UXGuard를 적용해 반환한다 (`src/balatro_fsd/strategy/rl_policy.py:1260-1274`).
- 그러나 live agent는 모든 호출에서 `OperationMode.FSD`만 전달하며 (`scripts/run_balatrobot_agent.py:5020`, `:5039`, `:5185`, `:5205`, `:5215`, `:5241`), `decision.should_execute`를 검사하지 않고 `select_safe_plan()`에서 action/proposals를 그대로 사용한다 (`:2410-2470`). `should_execute`는 overlap 결과 복사에만 등장한다 (`:1344`).
- 따라서 현재 `UXGuard`/`ADVISOR`는 live 실행 차단에 실질적으로 사용되지 않는다.

#### 충돌 지점

- 기존 `OperationMode.AUTOPILOT`은 "**SELECTING_HAND의 combat action만 자동 실행**"이라는 의미인데 (`src/balatro_fsd/strategy/base.py:27-35`), HUD 3단계 Auto Pilot은 "**모든 action을 Space 승인 후 1회 실행**"을 의미한다. 이름은 같지만 권한 의미가 정반대다(기존은 조건부 자동, HUD는 조건부 수동 승인).
- HUD "Hint"는 실행을 막아야 하므로 기존 `OperationMode.ADVISOR`와 의미가 일치하지만, 현재 agent는 ADVISOR를 호출하지 않는다.

#### 충돌 해결 (To-Be)

| HUD 3단계 모드 | policy에 전달할 `OperationMode` | `UXGuard` 결과 | live execution gate | 실행 조건 |
| --- | --- | --- | --- | --- |
| **FSD** | `OperationMode.FSD` | `should_execute = (action is not None)` | DWELL 경과 후 자동 실행 | `decision.should_execute == True` AND `mode=="fsd"` AND DWELL 만료 |
| **Auto Pilot** | `OperationMode.FSD` (logits/behavior를 FSD와 동일하게 유지) | `should_execute = (action is not None)` | **AWAIT_CONFIRM**에서 승인 대기 | 위 조건 AND `confirm_seq` 단조 증가 AND `confirm_board_fp == board_fingerprint` |
| **Hint** | `OperationMode.ADVISOR` | `should_execute = False` | 실행 경로 차단 | 항상 false (`EXECUTING` 진입 금지) |

- 기존 `OperationMode.AUTOPILOT`은 legacy Rust/HTTP sidecar와의 schema 계약이므로 **HUD Auto Pilot에 재사용하지 않는다**. live 3단계 모드는 `fsd_hud_control.json`/`fsd_hud_state.json`의 별도 `mode` 필드(`fsd|autopilot|hint`)로 표현하고, policy에는 위 표대로 매핑한다.
- 만약 향후 `OperationMode` 자체를 3단계 UI와 통합해야 한다면 `AGENTS.md`의 schema parity 계약에 따라 Rust/Python/Lua 3자 schema와 fixtures를 함께 갱신하고 `should_execute` 의미를 재정의해야 한다. HUD v4에서는 schema breaking 없이 **live gate를 추가**하는 방식을 우선한다.
- 실행 게이트 구현 위치: `select_safe_plan()` 앞에서 `decision.should_execute`와 live approval(FSD/Auto Pilot)을 모두 확인하는 명시적 `authorize_execution()` 단계를 둔다. 현재처럼 `select_safe_plan()`이 무조건 후보를 수용해서는 안 된다 (`scripts/run_balatrobot_agent.py:2410-2470`).

### 5.3 `[F9] auto_restart` 충돌과 별도 모드 전환 키 제안

#### As-Is

- HUD F9는 `auto_restart` 토글이고 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:2947-2954`), `fsd_hud_control.json`에 `auto_restart`를 기록하며 (`:1914-1924`), Agent가 control token 변경 시 `auto_restart`를 갱신한다 (`scripts/run_balatrobot_agent.py:3075-3084`).
- HUD는 `--auto-restart --repeat-last-run` / `--no-auto-restart`를 launch 시 전달한다 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:1626-1631`, fallback `:1798-1802`). F9는 이미 `Auto:ON/OFF` 버튼/푸터와 결합되어 있다 (`:2488-2493`, `:2607`, `:2618`).
- F6은 실제로 Normal/Turbo pacing 토글이지만 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:2932-2938`, 버튼 라벨 `:2469-2475`), footer 문자열은 `"[F6] Mode"`로 표기되어 있다 (`:2618`). control JSON에는 `mode` 필드가 없다 (`:1914-1924`).

#### 충돌 및 제안

- F9를 3단계 mode 전환 키로 바꾸면 auto_restart 조작/런치 스크립트/운영 습관과 충돌한다. 따라서 **F9는 `Auto:ON/OFF`(auto_restart)로 유지**한다.
- **별도 mode 전환 키로 F5를 제안**한다:
  - F5: `mode` 순환 `fsd → autopilot → hint → fsd`; `fsd_hud_control.json`에 flat key `mode`와 `mode_seq` 기록 (`seq`도 함께 증가).
  - F6: 라벨/의미를 `[F6] Pace`(Normal/Turbo)로 명확히 하고 footer의 `[F6] Mode` 오표기를 수정.
  - F7: Mini/Full(현행 유지), F8: Pause/Resume(현행), F9: Auto:ON/OFF(현행 유지), F10: Run(현행).
  - 마우스 버튼 row에 `[F5] Mode:FSD|Auto|Hint` 추가; panel 내부 클릭 소비/클릭-through 규칙은 기존 `handle_mousepressed`/`love.mousepressed` (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:3001-3034`, `:3107-3115`)을 유지한다.
  - 기존 control JSON에 `mode`가 없으면 `fsd`로 간주해 하위 호환성을 유지한다.

### 5.4 `AWAIT_CONFIRM` / `AWAIT_MANUAL`의 30–50ms fast-poll 승인 latency 계획

#### As-Is 지연 경로

- Agent control 읽기는 `read_hud_control_cached()`가 `(st_mtime_ns, st_size)` 동일 시 캐시를 반환하며 (`scripts/run_balatrobot_agent.py:997-1023`), `_sync_hud_control()`은 메인 루프에서 스텝마다 1회, `_sleep_with_heartbeat()`에서 최대 0.2s sleep 슬라이스마다 호출된다 (`:3175-3184`, `:3880`, `:3887`).
- auto 모드 state poll 최소 간격은 `AUTO_MIN_POLL_INTERVAL_S = 0.15s` (`scripts/run_balatrobot_agent.py:98`, `:3142-3173`), paused loop sleep은 0.2s (`:3886`)다. 따라서 승인 키 입력 후 RPC 실행까지 수백 ms(폴링 0.15–0.2s + 파일 읽기/파싱 + RPC)가 걸릴 수 있다.
- HUD control 쓰기는 `write_control_file()`이 tmp write 후 `os.replace` 계열 `replace_file_atomic()`을 호출한다 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:1903-1944`). Windows에서 direct rename이 실패하면 target→`.bak`→tmp→target 백업 swap이라 (`:1842-1901`) 그 순간 target 파일이 없을 수 있다.

#### To-Be fast-poll 설계

1. **전용 fast-poll 구간**: `AWAIT_CONFIRM`과 `AWAIT_MANUAL`에서만 `AGENT_FAST_POLL_S = 0.04`(40ms, 30–50ms 범위)로 control 파일을 확인한다. 다른 상태(`INFERRING`, `DWELL`, `TRANSITIONING`, `WAITING_FOR_RUN`)는 기존 0.15–0.2s 주기를 유지해 CPU/I/O를 늘리지 않는다.
2. **stat + monotonic seq 이중 검사**:
   - 매 poll마다 `os.stat(control_path)`로 `(st_mtime_ns, st_size)`를 확인하고, 변경 시에만 JSON 파싱/검증한다.
   - **Windows stat 해상도 caveat**: NTFS는 100ns 지만 FAT/exFAT는 2초 해상도이고, 동일 크기 파일을 빠르게 다시 쓰면 `mtime_ns/size`가 같을 수 있다. 따라서 `AWAIT_CONFIRM`에서는 stat이 같아도 **매 poll(40ms) 또는 최대 2–3 poll마다 강제 파싱**을 수행해 `confirm_seq`를 확인한다. control 파일은 `MAX_HUD_CONTROL_BYTES=64KB` 상한이므로 (`scripts/run_balatrobot_agent.py:91`, `:972-975`) 25Hz 소형 읽기는 허용 범위다.
   - `st_ino`는 Windows에서 신뢰할 수 없으므로 핵심 키로 사용하지 않는다.
   - **atomic rename/file-missing caveat**: `replace_file_atomic()` 백업 swap 중 `FileNotFoundError`/`PermissionError`가 발생할 수 있다. fast-poll은 이를 오류로 승격하지 않고 `previous_control` 유지 + 다음 40ms poll 재시도한다. 현재 `read_hud_control_cached()`는 stat 실패 시 cache를 `None`으로 리셋하고 `None`을 반환하지만 (`scripts/run_balatrobot_agent.py:1003-1010`), `_sync_hud_control()`은 `ctrl`이 없으면 return하므로 (`:3072-3074`) 기존 `paused`/`pacing` 값을 보존한다. 이 보존 원칙을 confirm에도 적용한다.
   - **control writer race**: HUD는 `seq`를 증가시키고 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:1905-1907`) `updated_at`은 초 단위 `os.time()`이다 (`:1907`). 승인 식별은 `updated_at`이 아니라 단조 증가하는 `confirm_seq`로만 판정한다.
3. **승인 프로토콜(flat key)**:
   - HUD control 추가 필드: `mode`, `mode_seq`, `confirm_seq`, `confirm_board_fp` (모두 flat scalar; fallback parser 제약 회피 `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:1081-1131`).
   - HUD Space 키: Auto Pilot에서 `mode=autopilot`, overlay가 `HIGHLIGHT_OWNED`/추천 표시 중이고 `confirm_board_fp == state.board_fingerprint`일 때만 `confirm_seq`를 +1하고 control을 원자적으로 쓴다.
   - Agent: `confirm_seq > last_consumed_confirm_seq`이고 `confirm_board_fp == state.board_fingerprint`이며 phase/frame이 유효하면 **정확히 1회** 실행하고 state에 `confirm_ack_seq=confirm_seq`, `confirm_ack_fp`, `confirm_ack_result="accepted"`를 기록한다. 불일치면 `confirm_ack_result="rejected_stale"`로 기록하고 새 board를 재추론한다. Hint 모드에서 confirm이 오면 `rejected_mode`로 기록하고 실행하지 않는다.
   - **ack write 손실 caveat**: 현재 `write_hud_state()`는 OSError를 조용히 return한다 (`scripts/run_balatrobot_agent.py:947-962`). 따라서 ack는 (a) 다음 HUD state heartbeat payload에도 최신 `confirm_ack_*`를 포함하고, (b) `write_hud_state` 실패 시 다음 tick/heartbeat에서 재시도하며, (c) HUD는 `confirm_ack_seq`가 `confirm_seq`와 일치할 때까지 `CONFIRM_PENDING`을 유지(단 stale/timeout 시 HIDDEN)한다.
4. **HUD fast ack poll**: HUD `CONFIRM_PENDING`에서만 `fsd_hud_state.json`을 50ms 내외 `os.stat` fast-poll(또는 기존 0.2s poll에서 `confirm_ack` 우선 확인)해 ack 수신 즉시 overlay를 숨긴다. HUD state reload는 1.0s 강제 리로드가 이미 있으므로 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:2033-2047`) 동일 size/mtime 문제도 강제 파싱으로 완화하되, fast ack는 별도로 처리한다.
5. **키 이벤트 소비**: 현재 `love.keypressed` 훅은 F키 처리 후 이전 handler를 항상 호출한다 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:3099-3105`). Auto Pilot Space 승인은 게임 UI에 전달되지 않도록 `handle_keypressed()`가 consume 여부를 반환하고 `love.keypressed`에서 consume 시 early return하도록 바꾼다(기존 F6–F10 동작은 유지).

### 5.5 `selecting_hand` overlay: Top-1 추천 조합 고정, 프레임/재추론 jitter 금지

#### As-Is 근거

- `TokenTransformerPolicy._decide_impl()`은 한 번의 model forward로 action type/entity logits를 계산하고 (`src/balatro_fsd/strategy/rl_policy.py:934-1021`), subset scorer가 활성이면 `play_subset_logits`/`disc_subset_logits`의 argmax로 `chosen_play_indices`/`chosen_disc_indices`를 디코딩한다 (`:995-1021`). pointer_v1이면 `ranked_types`/slot/target을 골라 `chosen_action`과 `baseline_action`을 확정한다 (`:1028-1158`).
- `last_card_target_info`는 선택된 action type/slot/target mask/targets/source를 기록한다 (`src/balatro_fsd/strategy/rl_policy.py:1130-1141`). `decide_with_pimc_candidates()`는 같은 forward 결과에서 candidates를 추가 수집한다 (`:794-829`, `:1276-1577`).
- Agent는 `describe_action()`으로 `PlayHand`/`Discard`의 `target_area="hand"`와 `target_indices`를 만들고 (`scripts/run_balatrobot_agent.py:2147-2192`), HUD state payload에 `target_indices`/`top_candidates`를 기록한다 (`:2954-2975`). action 성공 후 `last_action_*`를 갱신하고 step을 증가시킨다 (`:6123-6149`).
- 현재 overlay는 없으며, helper 피드백은 action 성공 후 `step` 증가 시 1회 `trigger_diegetic_feedback()`가 실행된다 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:2214-2223`, `:1982-2023`).
- 일반 non-overlap 경로는 `board_fingerprint` 캐시 없이 매 루프 `policy.decide()`를 호출한다 (`scripts/run_balatrobot_agent.py:5237-5245`; overlap만 `:4993-5073`).

#### To-Be invariant

- **Top-1 고정**: `selecting_hand` overlay는 `decision.action`의 Top-1 조합(`PlayHand`/`Discard`의 `target_indices`, `UseConsumable`/`PickPackCard`의 `hand_targets`)을 그대로 표시한다. 대안 후보를 프레임마다 다시 고르거나 재추론하지 않는다.
- **단일 forward 재사용**: overlay는 `decide()`/`decide_with_pimc_candidates()`가 이미 계산한 action·`target_indices`·`last_card_target_info`만 소비한다. 추가 model forward는 **0회(+0ms)**다. HUD v3는 Agent state에 `board_fingerprint`/`target_indices`/`hand_targets`/`target_area`를 flat field로 전달한다.
- **jitter 차단 키**: overlay는 `(board_fingerprint, frame_id, mode, decision_action)`에 바인딩한다. `ui_fingerprint`(highlight)만 변하면 같은 overlay를 유지하고, HUD만 `HIGHLIGHT_YIELDED`로 ownership을 바꾼다. `board_fingerprint`가 변했을 때만 이전 overlay를 hidden하고 재추론 1회 후 새 overlay를 그린다.
- **실행과 표시 분리**: overlay 표시는 `decision.should_execute`와 분리한다. Hint에서도 Top-1을 표시할 수 있지만 `should_execute=false`로 실행 경로는 차단된다.

### 5.6 기타 Gap 요약

| 항목 | As-Is | To-Be | 근거 |
| --- | --- | --- | --- |
| HUD overlay 상태 | 없음(패널만 항상 렌더) | `DISCONNECTED/HIDDEN/RENDER_OVERLAY/HIGHLIGHT_OWNED/HIGHLIGHT_YIELDED/CONFIRM_PENDING` | `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:2649-2926`, `:3091-3097` |
| Agent DWELL | 상태 없음; HUD가 `pacing=="normal"`로 추측 | 명시적 DWELL 타이머/`dwell_active`/`dwell_pad_ms` state field | `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:566-573`; `scripts/run_balatrobot_agent.py:2954-3015` |
| HUD stale mismatch | `hands_left`/`hand_signature`/`state_key` 미기록으로 사실상 ante/round/phase만 비교 | Agent가 해당 flat field 기록, HUD mismatch 판정 완성 | `scripts/run_balatrobot_agent.py:2954-3015`; `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:372-419`, `:752-787` |
| `should_execute` | UXGuard가 설정하지만 Agent가 무시 | `authorize_execution()`에서 필수 조건으로 강제 | `src/balatro_fsd/strategy/base.py:24-38`; `scripts/run_balatrobot_agent.py:2410-2470` |
| MENU/SPLASH exporter | `selecting_hand`로 collapse | `board_fingerprint`와 별개로 `phase`/`terminal` 명시적 전달 또는 Agent `WAITING_FOR_RUN` 판정 보강 | `mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1487-1517` |
| HUD parser | flat scalar + 5개 배열만 지원 | 신규 필드 전부 flat scalar로 제한 | `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:1061-1133` |

---

## 6. 단계별 로드맵: HUD v3 vs HUD v4

### Phase 1 — HUD v3: FSD-only 카드 overlay (+0ms single-forward reuse)

**목표**: 기존 exporter/agent/policy를 깨지 않고 FSD 모드에서 `selecting_hand` Top-1 카드 overlay를 추가한다. 승인/3단계 모드는 포함하지 않는다.

| 작업 | 내용 | 파일/접점 | 완료 기준 |
| --- | --- | --- | --- |
| V3-1 | Agent HUD state payload에 flat field 추가: `board_fingerprint`(exporter `fsd_meta.state_fingerprint` 또는 `_gamestate_fingerprint` fallback), `target_area`, `target_indices`, `hand_targets`, `hands_left`, `discards_left`, `hand_signature`, `dwell_active`/`dwell_pad_ms`, `state_key`, `action_state_key` | `scripts/run_balatrobot_agent.py:2954-3015`; exporter `mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:2933-2955` | 기존 HUD UX v2 mismatch/stale가 실제 필드로 동작 |
| V3-2 | HUD overlay FSM 축소판: `DISCONNECTED`, `HIDDEN`, `RENDER_OVERLAY`(+ 내부 highlight draw). `G.OVERLAY_MENU`, stale ≥2.5s, transition status, phase≠`selecting_hand`, `board_fingerprint` 불일치 시 `HIDDEN`; 기본 panel/status/update notice는 현행 유지 | `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:2649-2926`, `:3072-3134` | FSD에서만 Top-1 overlay 표시; overlay가 마우스 클릭을 가로채지 않음(panel 기존 소비 규칙 유지) |
| V3-3 | `selecting_hand` overlay는 `decision.action`의 Top-1 조합을 고정 표시; `target_indices`가 없으면 표시하지 않음. `HIGHLIGHT_OWNED`/`YIELDED`는 v3에서 내부 표시만(또는 v4 유보) | `src/balatro_fsd/strategy/rl_policy.py:995-1021`, `:1028-1158`; `scripts/run_balatrobot_agent.py:2147-2192` | 추가 model forward 0회; highlight-only 입력으로 overlay/decision이 바뀌지 않음 |
| V3-4 | 회귀 검증: Lua/Lupa 단위 테스트(overlay hidden 조건, flat parser, mouse pass-through), Agent payload/single-forward 계측 | `tests/unit/test_win11_hud_ux_v2.py`, `tests/unit/test_live_state_source.py` 등 기존 테스트 스타일 | `PYTHONDONTWRITEBYTECODE=1` CPU 테스트로 검증; 기존 F6–F10 유지 |

**Phase 1에서 명시적으로 하지 않는 것**: Auto Pilot/Hint mode, `confirm_seq`, `ui_fingerprint`, `frame_id` 강제 hide, `AWAIT_CONFIRM`/`AWAIT_MANUAL` Agent FSM. FSD overlay는 `pacing`과 무관하게 `DWELL` 표시를 정확히 하기 위해 Agent가 `dwell_active`를 기록하도록 한다(기존 HUD의 normal→DWELL 추측 보완).

### Phase 2 — HUD v4: fingerprint 분리, 승인/힌트 FSM, ownership/yield, 3단계 모드 UI

| 작업 | 내용 | 파일/접점 | 완료 기준 |
| --- | --- | --- | --- |
| V4-1 | Exporter/Adapter protocol 확장: `fsd_meta.board_fingerprint`(=기존 `state_fingerprint` 호환 유지), `fsd_meta.ui_fingerprint`, `fsd_meta.frame_id`; Adapter `FSD_META_KEYS`/`extract_fsd_meta` 갱신 | `mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:2234-2262`, `:2933-2955`; `src/balatro_fsd/bridge/player_view_adapter.py:169-221` | highlight-only 변화가 `frame_id`/board를 바꾸지 않음; hash fixture parity 유지 |
| V4-2 | Agent FSM 구현: `DISCONNECTED`, `WAITING_FOR_RUN`, `TRANSITIONING`, `PAUSED`, `INFERRING`, `DWELL`, `AWAIT_CONFIRM`, `AWAIT_MANUAL`, `EXECUTING`; `board_fingerprint` 캐시로 단일 forward; `authorize_execution()`에서 `should_execute`+승인 게이트 강제 | `scripts/run_balatrobot_agent.py:2410-2470`, `:2954-3084`, `:4974-5340`, `:5407-6152` | 동일 board에서 재추론 0회; Hint에서 action RPC 0건; Auto Pilot 승인 1회/confirm_seq |
| V4-3 | 승인 protocol: control flat fields `mode`, `mode_seq`, `confirm_seq`, `confirm_board_fp`; state flat fields `confirm_ack_seq/fp/result`, `frame_id`, `ui_fingerprint`, `board_fingerprint`; 30–50ms `os.stat` fast-poll + ack 재시도/heartbeat 포함 | `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:1903-1944`; `scripts/run_balatrobot_agent.py:947-1023`, `:3070-3084` | Space 승인 p95 latency 목표 30–50ms poll + RPC; stale confirm `rejected_stale`; Windows atomic swap 중 missing 파일 내성 |
| V4-4 | HUD 완전 FSM: `DISCONNECTED/HIDDEN/RENDER_OVERLAY/HIGHLIGHT_OWNED/HIGHLIGHT_YIELDED/CONFIRM_PENDING`; hide 조건 `G.OVERLAY_MENU`, stale≥2.5s, transition, `frame_id` mismatch; ownership/yield는 `ui_fingerprint`로만; overlay는 카드 클릭을 가로채지 않음 | `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:2649-2926`, `:3001-3069`, `:3072-3134` | 사용자 카드 클릭 시 HUD yield + Agent 재추론 0; 직접 Play 후 board 변경 시 재추론 1회 |
| V4-5 | 3단계 모드 UI: **F5 Mode cycle**(FSD/Auto Pilot/Hint), F6 `[F6] Pace`, F7 Mini, F8 Pause, F9 Auto:ON/OFF 유지, F10 Run; Space 승인 키 consume; footer/버튼 라벨 정정 | `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:2464-2502`, `:2929-2970`, `:3099-3105` | F5/F6/F7/F8/F9/F10 및 마우스 버튼 동작 회귀 없음; Space가 게임 UI에 누출되지 않음 |
| V4-6 | UXGuard/live gate 통합: Hint→ADVISOR, FSD/Auto Pilot→FSD+live gate; 기존 `OperationMode.AUTOPILOT`은 legacy로 유지; schema 변경 시 3자 parity/fixtures 재생성 | `src/balatro_fsd/strategy/base.py:24-38`; `src/balatro_fsd/strategy/rl_policy.py:1260-1274`; `src/balatro_fsd/bridge/balatrobot_adapter.py:108-135` | FSD/Auto Pilot/Hint 실행 권한표 100% 일치; `softlocks=0`, `refused_actions=0`, SLA 영향 없음 |

### 6.1 Phase gate / rollback

- **Phase 1 gate**: FSD-only overlay가 기존 status panel/F6–F10/update notice/Track2 갱신을 깨지 않고, `selecting_hand` Top-1이 단일 forward 결과와 일치하며, `G.OVERLAY_MENU`/stale/transition에서 숨겨질 것. 문제 시 overlay draw만 비활성화하면 기존 HUD 동작으로 즉시 rollback 가능.
- **Phase 2 gate**: `board_fingerprint`/`ui_fingerprint`/`frame_id` 분리 후에도 Public-State-Only 및 기존 PlayerView fixture parity 유지; Auto Pilot confirm_seq idempotency/stale reject/RPC 1회 실행; Hint RPC 0회; Windows `os.replace` race/누락 파일에서 control/ack 유실 없음; 기존 F9 auto_restart/launch 경로 유지.
- **HUD v4 feature flag(제안)**: `fsd_hud_config.json`에 `mode_ui_v4`/`overlay_v4`(미지정 시 `false`)를 두어 Phase 1이 기본값이 되게 하고, Phase 2 검증 후 기본 활성화한다. 기존 flat parser 제약상 flag는 flat boolean key로 둔다 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:1081-1114`).

---

## 부록 A. 신규 발견 quirk / 충돌 요약

1. **Exporter가 MENU/SPLASH를 `selecting_hand`로 collapse**: `current_phase()` fallback (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:1487-1517`) 때문에 exporter state source에서 `WAITING_FOR_RUN`이 성립하지 않을 수 있다.
2. **Board fingerprint와 dirty fingerprint의 highlight 혼재**: `public_state_fingerprint`는 highlight를 제외하지만 (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:2720-2789`), dirty `fingerprint_state`는 `hl=`/`hand.highlighted`를 포함한다 (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:2220`, `:2508-2511`). PlayerView에는 highlight가 없어 HUD ownership/yield용 `ui_fingerprint`가 별도로 필요하다.
3. **`should_execute`가 실행을 막지 못함**: Agent는 항상 `OperationMode.FSD`로 호출하고 (`scripts/run_balatrobot_agent.py:5020`, `:5238-5245`), `select_safe_plan()`은 `decision.should_execute`를 보지 않는다 (`scripts/run_balatrobot_agent.py:2410-2470`). HUD UX v2의 mismatch 필드(`hands_left`, `hand_signature`, `state_key` 등)도 Agent payload에 없다 (`scripts/run_balatrobot_agent.py:2954-3015` vs `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:2131-2177`).
4. **배지 `DWELL` 오탐 및 `THINKING` 부재**: HUD는 `pacing=="normal"`이면 DWELL로 표시하고 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:566-573`), `ANIMATING` busy는 action RPC 구간에만 설정된다 (`scripts/run_balatrobot_agent.py:5715`, `:5903`). 추론 중에는 THINKING이 아니라 DWELL/PLAYING으로 보인다.
5. **F6 라벨 불일치와 F9 auto_restart 결합**: HUD footer는 `[F6] Mode`라고 표기하지만 F6은 pacing 토글 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:2618` vs `:2932-2938`)이고, F9는 `auto_restart` 토글 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:2947-2954`)이다. 또한 HUD keypressed 훅은 F키 처리 후에도 이전 게임 handler를 호출한다 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:3099-3105`).
6. **Windows control swap/parser 제약**: HUD `replace_file_atomic`은 백업 swap 중 target 파일을 잠시 제거할 수 있고 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:1842-1901`), Agent `write_hud_state`는 OSError를 무시하며 (`scripts/run_balatrobot_agent.py:947-962`), HUD fallback parser는 flat scalar/5개 배열 외 nested 구조를 지원하지 않는다 (`mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:1061-1133`). Phase 2 approval/ack는 이 제약을 전제로 flat key + 재시도/강제 파싱으로 설계해야 한다.

---

## 7. Phase 1 Wire & Memory Contract (Locked)

본 절은 Bidirectional TCP Socket + Lua In-Memory SPSC Bus + HUD v3/v4 FSM 구현(Phase 2)을 위한 **잠금 계약(Locked Contract)**이다. 기존 `companion_stream.py`의 `jackdaw.player_view/1` 처리와 `BalatroFSD_HUD.lua`의 flat parser 제약을 깨지 않고 확장한다.

### 7.1 Bidirectional TCP NDJSON (`127.0.0.1:47830`)

- **전송 계층**: 단일 loopback TCP 소켓(`127.0.0.1:47830`, `TCP_NODELAY=1`, NDJSON `\n` 구분).
- **Envelope 형식**:
  ```json
  {"type": "<msg_type>", "seq": 123, "frame_id": 45, "board_fingerprint": "hex", "ui_fingerprint": "hex", "payload": { ... }}
  ```
  - **하위 호환 규칙**: `type` 키가 없고 `"format": "jackdaw.player_view/1"`이면 legacy `player_view` 프레임으로 해석한다 (`companion_stream.py` 기존 테스트/클라이언트 무중단).
  - **공통 필수 메타**: `seq`(송신 방향별 단조 증가 정수), `frame_id`(실제 전송되는 `player_view`마다 +1; highlight-only 재빌드는 증가시키지 않음), `board_fingerprint`(공개 보드 상태 해시, `fsd_meta.state_fingerprint` 호환), `ui_fingerprint`(선택/강조 상태 해시, 보드 추론/승인 무효화 금지).
- **메시지 4종 + 선택 1종** (모두 `payload` 내부는 **flat scalar + HUD 지원 5개 배열** 유지):

| `type` | 방향 | 필수 flat `payload` 키 | Coalescing / 큐 정책 |
| --- | --- | --- | --- |
| `player_view` | Lua Exporter → Python Agent | `jackdaw.player_view/1` 문서 (`fsd_meta`에 `board_fingerprint`, `ui_fingerprint`, `frame_id` 포함) | Latest-only (`deque(maxlen=1)`); unsent complete frame 덮어쓰기 허용 |
| `hud_control` | Lua Exporter → Python Agent (HUD에서 Bus로 수신) | `paused`, `auto_restart`, `compact`, `pacing`, `mode` (`fsd\|autopilot\|hint`), `mode_seq`, `confirm_seq`, `confirm_board_fp`, `hud_x`, `hud_y`, `updated_at` | FIFO 무손실(유계 큐, 예: `maxlen=32`); `player_view` coalescing으로 절대 덮어쓰지 않음 |
| `hud_state` | Python Agent → Lua Exporter (Bus로 HUD 전달) | `status`, `mode`, `step`, `p_win`, `phase`, `ante`, `round`, `hands_left`, `discards_left`, `hand_signature`, `state_key`, `action_state_key`, `board_fingerprint`, `ui_fingerprint`, `frame_id`, `target_area`, `target_indices`, `top_candidates`, `dwell_active`, `dwell_pad_ms`, `confirm_ack_seq`, `confirm_ack_fp`, `confirm_ack_result`, `paused`, `auto_restart`, `updated_at` | Latest-only + ack 변경 시 즉시 push(heartbeat에도 최신 `confirm_ack_*` 유지) |
| `confirm_ack` | Python Agent → Lua Exporter (Bus로 HUD 전달) | `confirm_ack_seq`, `confirm_ack_fp`, `confirm_ack_result` (`accepted\|rejected_stale\|rejected_mode`), `board_fingerprint`, `frame_id`, `updated_at` | FIFO 무손실(유계 큐, 예: `maxlen=16`); `confirm_seq`당 1회 idempotent emit |
| `update_status` *(optional)* | Python Agent → Lua Exporter (Bus로 HUD 전달) | `phase`, `message`, `notice`, `restart_required`, `seq`, `updated_at` | Latest-only; 미구현/미전송 시 기존 파일 fallback 유지 |

- **디스크 JSON 격하**: `fsd_hud_control.json` / `fsd_hud_state.json`은 **cold-start prefs 영속화**와 **TCP 단절 시 fallback** 전용으로 격하한다. TCP 연결 중 정상 경로의 제어/상태/승인/ack는 TCP NDJSON으로만 주고받는다.
- **Adapter 허용 키 (`src/balatro_fsd/bridge/player_view_adapter.py`)**: `FSD_META_KEYS`에 scalar 공개 키 `board_fingerprint`, `ui_fingerprint`, `frame_id`를 추가한다(기존 `state_fingerprint` 유지).
- **LuaSocket 비동기 Full-Duplex 제약 및 규칙 (`BalatroFSD_Exporter.lua`)**:
  - `sock:settimeout(0)` 유지; `love.update` 내부에서 `socket.select`를 non-zero timeout으로 호출 금지.
  - 수신: `local line, err, partial = sock:receive("*l", E._recv_buffer)`.
    - `line ~= nil` → `line:gsub("\r$", "")` 후 파싱, `E._recv_buffer = ""`.
    - `err == "timeout"` → `E._recv_buffer = partial or ""`로 보존(부분 수신 바이트 유실 방지). `#E._recv_buffer > MAX_RECV_BUFFER_BYTES (65536)`이면 버퍼 폐기 + 소켓 재연결.
    - `err == "closed"` 또는 기타 하드 에러 → `close_socket(now)` 후 백오프 재연결.
    - 프레임당 수신 루프 상한: `MAX_DRAIN_PER_FRAME = 16`.
  - 송신: 기존 `E._send_buffer` 부분 전송 처리 유지. `hud_control` 라인은 `player_view` coalescing 슬롯(`E._send_pending_line`)과 분리된 유계 FIFO 큐(`MAX_CTRL_OUTBOUND = 16`)로 관리한다.

### 7.2 Lua In-Memory SPSC Bus (`_G.BALATRO_FSD_BUS`)

- 단일 Lua VM 내부에서 Exporter와 HUD가 파일 I/O 없이 통신하기 위한 **고정 슬롯 단일 생산자-단일 소비자(SPSC)** 테이블이다.
- **전역 네임스페이스**: `_G.BALATRO_FSD_BUS = { version = 1, exporter_to_hud = {...}, hud_to_exporter = {...} }`.
- **Single-Writer 소유권**:
  - `exporter_to_hud`: **Exporter만 write**, HUD만 read/drain.
  - `hud_to_exporter`: **HUD만 write**, Exporter만 read/drain.
- **링 버퍼 구조 및 메모리/GC 제약**:
  - 사전 할당 고정 슬롯(`SLOT_COUNT = 32`, 1-indexed 링 버퍼): `slots[1..32]`, `head`(소비 인덱스), `tail`(생산 인덱스), `dropped`(overflow 카운터).
  - 각 슬롯 테이블은 `{ seq = 0, msg_type = "", frame_id = 0, board_fp = "", ui_fp = "", json = "" }` 형태로 **재사용(in-place overwrite)**하여 프레임당 테이블 할당/GC churn을 차단한다.
  - 가득 찬 경우(`count == SLOT_COUNT`): `hud_to_exporter`의 `hud_control`은 오래된 비-승인 항목만 drop/카운트하고 `confirm_seq` 포함 슬롯은 보존을 우선한다. `exporter_to_hud`는 가장 오래된 `hud_state`를 덮어쓴다(최신 상태 우선, `confirm_ack` 우선 보존).
  - 프레임당 드레인 상한: `MAX_DRAIN_PER_FRAME = 16` (`love.update` frame budget 보호).

### 7.3 Deadlock-Free FSM Transitions & Timeout Constants

| 상수명 | 기본값 | 용도 / 탈출 전이 |
| --- | --- | --- |
| `AGENT_FAST_POLL_S` | `0.04` (40ms) | `AWAIT_CONFIRM` / `AWAIT_MANUAL` 시 TCP/fallback control 빠른 폴링 |
| `MAX_TRANSITION_WAIT_S` | `8.0` | `TRANSITIONING` 타임아웃 탈출: `anim_idle`/phase 안정이 기한 내 미도달 시 `INFERRING` resync(연결 생존 시) 또는 `DISCONNECTED`(transport/RPC 미응답 시) |
| `CONFIRM_ACK_TIMEOUT_S` | `1.5` | HUD `CONFIRM_PENDING` 타임아웃 탈출: `confirm_ack` 미수신 시 무조건 `HIDDEN` 복귀(UI 잠금 방지) |
| `ACTION_STALE_S` | `2.5` | HUD overlay / action row stale → `HIDDEN` |
| `STALE_TIMEOUT_S` | `10.0` | HUD / Agent disconnect 기준 → `DISCONNECTED` |

- **전역 탈출 규칙(모든 활성 상태 `INFERRING`, `DWELL`, `AWAIT_CONFIRM`, `AWAIT_MANUAL`, `TRANSITIONING` 공통)**:
  - `MENU` / `GAME_OVER` / `SPLASH` 감지(또는 terminal + auto_restart off) → 즉시 **`WAITING_FOR_RUN`** (overlay `HIDDEN`, pending confirm 폐기).
  - `F8` (`paused=true`) → 즉시 **`PAUSED`** (overlay `HIDDEN`, 실행 차단).
  - Transport/RPC 치명 오류 또는 10s watchdog → 즉시 **`DISCONNECTED`**.
- **`HIGHLIGHT_YIELDED` 승인 정책**:
  - Space 승인은 **`HIGHLIGHT_OWNED` 상태에서만** `CONFIRM_PENDING`으로 진입한다.
  - `HIGHLIGHT_YIELDED`에서 Space를 누른 경우: 사용자 수동 선택을 존중해 자동 승인하지 않고, **`HIGHLIGHT_YIELDED`를 유지**한다(명시적 yield 해제 또는 추천 조합 복귀 후에만 `HIGHLIGHT_OWNED` → Space 승인 가능). 이는 사용자가 카드를 고르는 도중 실수로 AI 액션을 발사하는 사고를 차단한다.

### 7.4 Async Overlap PIMC Pipelining

- `INFERRING`은 단일 빠른 정책 forward 1회(**+0ms**)로 Top-1을 즉시 산출해 `DWELL` 또는 `AWAIT_CONFIRM`으로 진입한다.
- Overlap PIMC 백그라운드 정제는 `DWELL` / `AWAIT_CONFIRM` 진행 중 병렬 실행할 수 있으며, 다음 3 조건을 **모두** 만족할 때만 overlay와 대기 액션을 갱신한다:
  1. `result.board_fingerprint == current.board_fingerprint` (보드 불변),
  2. 검증된 개선(예: 기대값/안전도 우위 및 legal action 검증 통과),
  3. 아직 `EXECUTING` 진입 전(`confirm_seq` 미소비).
- `board_fingerprint`가 바뀐 늦은 Overlap 결과는 즉시 폐기한다.

### 7.5 Schema Parity Preservation

- `OperationMode.AUTOPILOT`(`src/balatro_fsd/schema.py`, Rust/Lua schema 1.0.0)은 **legacy 그대로 유지**한다(수정 금지, fixtures 재생성 불필요).
- HUD 3단계 모드(`fsd | autopilot | hint`)는 별도 `mode` 필드로 전달하고 `authorize_execution()`에서만 매핑한다:
  - `hint` → `OperationMode.ADVISOR` (`should_execute=False`, RPC 실행 절대 차단).
  - `fsd` → `OperationMode.FSD` (`should_execute=True` + DWELL 만료 게이트).
  - `autopilot` → `OperationMode.FSD` (`should_execute=True` + `confirm_seq` 단조 증가 & `confirm_board_fp == board_fingerprint` 게이트).

### 7.6 Phase 2 Exact File Ownership Split

| Track | Branch | 소유 파일 (독점 편집) |
| --- | --- | --- |
| **Python track** | `feat/tcp-bus-py` | `src/balatro_fsd/bridge/companion_stream.py`, `src/balatro_fsd/bridge/player_view_adapter.py`, `src/balatro_fsd/bridge/agent_fsm.py` *(new)*, `scripts/run_balatrobot_agent.py`, Python unit tests (`tests/unit/test_tcp_bus*.py`, `tests/unit/test_agent_fsm*.py`) |
| **Lua track** | `feat/tcp-bus-lua` | `mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua`, `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua`, `tests/unit/test_lua_tcp_bus_and_hud_fsm.py` *(new)* |

두 트랙은 파일 영역이 완전히 분리되어 병렬 작업 가능하며, 위 §7.1–7.5 와이어/버스/FSM 계약을 공통 기준으로 삼는다.
