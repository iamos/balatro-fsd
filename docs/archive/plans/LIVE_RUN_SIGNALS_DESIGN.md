# Live Run Lifecycle Signals & HUD Design Spec

> **Implementation Status (`main @ affc762`)**: The full lifecycle signal stack (`run_generation`, `run_start_kind`, `run_digest`, `run_public_id`, `overlay_open`, `overlay_kind`, `settings_paused`, `endless`, `win_screen`, HUD `lifecycle`) is **implemented in `main`**. Additionally, S3 (`16a384c` / `4da2cd8`) added `mods/BalatroFSD_ActionDispatcher/`, `src/balatro_fsd/bridge/action_dispatcher.py`, `src/balatro_fsd/bridge/live_runner.py`, and `scripts/run_balatrobot_agent.py --action-backend {balatrobot,lua}`. Line-number citations below reflect the pre-implementation design snapshot.
>
> Derived from Subagent 1 (`LIVE-RUN-SIGNALS-RESEARCH`, read-only).
> Scope: Exporter -> Python background state management -> HUD (Mini 3-Zone + Full).
> Naming note: the lifecycle digest field is **`run_digest`** (renamed from the research draft's seed-hash field) so that `test_lua_companion_exporter.py`'s `"seed"` non-leak assertions remain intact. Semantics stay the same: raw seed/RNG is never emitted; only an irreversible digest is exposed via `fsd_meta`.

---

## 0. 불변 조건 (Scope / Contract)

- 수정 범위: `mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua`, `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua`, `src/balatro_fsd/bridge/{player_view_adapter,live_state_source,action_barrier}.py`, `scripts/run_balatrobot_agent.py`, 관련 `tests/unit`.
- **금지/불변**: `vendor/`, `crates/`, `_native*.so`, `artifacts/`, Rust schema/`SCHEMA_VERSION="1.0.0"` 변경 없음. `PlayerView` canonical snapshot(mask 포함) 스키마 변경 없음 — 신규 lifecycle 신호는 전부 `fsd_meta` side-channel과 HUD payload로만 전달.
- **Zero-Heuristic / Public-State-Only**: 정책/서치 입력(snapshot/mask/observation)에 lifecycle 신호를 넣지 않음. RNG/미래 덱/숨은 정보 사용 없음. `G.GAME.pseudorandom.seed` 원문은 계약상 export 금지(§1.2 참조), 비가역 `run_digest`만 `fsd_meta`에 허용.
- 기존 계약 유지: `win_verified` latch(`Exporter.lua:1794-1813`), `round_eval_ready`(`:1762-1788`), `inactive_phase="menu"/"splash"`(`:1615-1664`), LIVE-2 readiness(`action_barrier.py:496-589`), 일반 액션 0ms debounce(`:33-45`, `check_pre_dispatch:866`), refusal breaker(`record_refusal:922`), HUD fixed anchors / F5–F10 / hitbox / click-through. **일반 액션 인위적 debounce 0ms 카지노 템포 유지.**

---

## 1. 식별된 Public-State-Only 신호 (근거 포함)

### 1.1 Run identity / 전환

| 신호 | 근거 path | 의미 / 판정 | 한계 |
|---|---|---|---|
| `G.start_run` / `G.FUNCS.start_run` | `vendor/jackdaw-balatro/third_party/balatrobot/v1.5.2/src/lua/endpoints/start.lua:147` (`G.FUNCS.start_run(nil, run_params)`); `.../endpoints/load.lua:98` (`G:start_run({ savetext = G.SAVED_GAME })`); `vendor/jackdaw-balatro/crates/jackdaw-core/src/run.rs:1-5,278` | 신규 런 시작 및 Continue/Load 진입의 공통 관문. 래핑으로 monotonic `run_generation` 증가. `savetext ~= nil` 이면 `run_start_kind="continue"`, 없으면 `"new"` | BalatroBot `start`뿐 아니라 vanilla Continue/Load도 `start_run`을 타므로 **호출 횟수만으로 New/Continue 구분 불가** → 인자 `savetext` + digest 보조 필요. 훅 미설치/Exporter 재로드 시 generation=0 가능 |
| `G.GAME.pseudorandom.seed` | `vendor/.../lua/utils/gamestate.lua:753-754` (`state_data.seed = G.GAME.pseudorandom.seed`); `vendor/jackdaw-balatro/crates/jackdaw-core/src/rng.rs:550` (`G.GAME.pseudorandom = {seed, hashed_seed}`) | 런 고유 seed. Continue(같은 run 재진입) vs New(새 run) 판별의 강신호 | **원문 export 금지**: `vendor/jackdaw-balatro/crates/jackdaw-core/src/player_view.rs:19` ("no seed, no RNG state"), `docs/PHASE4_LUA_COMPANION_EXPORTER.md:17-19`, 기존 테스트 `tests/unit/test_lua_companion_exporter.py:727-737` (`SEED_SHOULD_NOT_LEAK`/`RNG_SHOULD_NOT_LEAK`/`"seed"`/`"pseudorandom"` 부재). 대안은 §2 `run_digest` (hex digest, non-reversible) |
| deck: `G.GAME.selected_back` | Exporter `selected_back_key` `BalatroFSD_Exporter.lua:2155-2190` (effect.center.key/center_key/config.center.key/key/문자열/back fallback); `run.back`은 `build_run:2218-2229`; BalatroBot도 `G.GAME.selected_back.effect.center.key`(`gamestate.lua:743-746`) | run identity + HUD deck 표시. Python `run_identity_from_snapshot`(`balatrobot_adapter.py:180-193`) → BalatroBot `start` enum 정규화(`normalize_deck_for_start:132`) | `selected_back` 미존재/구버전은 `b_red` fallback(`:2163-2165`) — 실제와 다를 수 있음 |
| stake: `G.GAME.stake` | Exporter `stake_level` `:2192-2214`; `build_run` `:2222`; BalatroBot `gamestate.lua:748-750` | 1..8 clamp. `run_identity_from_snapshot` → `normalize_stake_for_start`(`:151`) | stake 0/누락 시 1(WHITE) fallback |
| challenge: `G.GAME.challenge` | Exporter `:2223-2227` (`challenge.id`/`challenge.key` string) → `run.challenge`; `run_cache_key:2933-2950`; `fingerprint_state:2734-2735` | challenge run 여부, `win_ante`가 8이 아닐 수 있음(`run.rs:300`; `select.rs:303`) → hardcode 금지, `G.GAME.win_ante` 사용 | challenge 내부 변형 id는 `c_*` 문자열 그대로; HUD 표기는 truncate 필요 |
| seeded run 여부 | 명시 공개 필드 근거 없음(`challenge`만 export됨). seed 존재 자체는 모든 런에 생성될 수 있어 구분 불가 | "Seeded" 배지는 **검증 불가**이므로 표시하지 않음(또는 미래에 `G.GAME.seeded`가 확인될 때만 opt-in) | false-positive 방지 위해 HUD에서 seeded 표기 보류 |
| `G.GAME` table 교체 | Exporter `reset_card_ids:796-806` (`game ~= E._run_ref` 시 `_verified_win=false`, 카드 id/캐시 초기화, `clear_section_caches:784`), `run_cache_key`(`:2933`) | `start_run`이 새 `G.GAME` 객체를 만들므로 table ref 변경 = run 경계. `run_generation` 훅 누락 시 fallback 경계로 사용 | Continue/Load도 새 table 생성 → 단독으로 New/Continue 구분 불가 |

### 1.2 Manual user intervention (MENU / OVERLAY / PAUSE)

| 신호 | 근거 path | 의미 / 판정 | 한계·False-positive |
|---|---|---|---|
| Main menu: `G.STATE == G.STATES.MENU` | Exporter `resolve_state_name:1624-1642`, `INACTIVE_PHASE_BY_STATE.MENU="menu"` `:1615-1618`, `resolve_inactive_phase:1650-1664`, `current_phase:1670-1710` (menu는 last active phase로 collapse), `build_fsd_meta:3347-3354` (`inactive_phase="menu"`); Python `exporter_inactive_phase:571-586`, `exporter_view_to_gamestate:589-635` → `state="MENU"`, `exporter_game_over_is_nonterminal:200-230` | 메인 메뉴 상태. 단독으로는 **game-over 후 자동 메뉴 전환**과 **사용자 수동 MENU 복귀** 구분 불가 | `G.OVERLAY_MENU` 옵션에서 "Main Menu" 클릭, 수동 메뉴 복귀 모두 MENU로 관찰됨. `G.STATES.MENU` 값 매핑은 `g.STATES` 테이블 참조 의존(캐시 `:1693-1699`). `UNKNOWN`/`SPLASH`는 inactive 아님(`:1615-1618`) |
| (보조) `G.MAIN_MENU_UI` | `vendor/.../endpoints/menu.lua:39` (`G.STATE == G.STATES.MENU and G.MAIN_MENU_UI`) | MENU UI materialize 완료 신호(선택적). Exporter가 read-only로 존재 여부만 bool 가능 | vanilla/버전별 필드 차이 가능 → nil-safe bool only |
| In-game modal/overlay: `G.OVERLAY_MENU` | HUD 기존 검사 `is_overlay_menu_open` `BalatroFSD_HUD.lua:3727-3735`; FSM hide guard `step_hud_fsm:3794-3868`; 테스트 `tests/unit/test_lua_tcp_bus_and_hud_fsm.py:533-541`; `docs/HUD_PROCESS_FSM_DESIGN.md:337` | truthy(`type(G)=="table" and G.OVERLAY_MENU`)이면 옵션/런 정보/덱 뷰/일시정지 등 modal 열림. RPC 액션을 hold해야 함 | 정확한 overlay 종류(`options`/`run_info`/`deck_view`) 필드 근거 없음 → `overlay_kind`는 best-effort("other"/"unknown"), 존재 여부만 신뢰 |
| `G.SETTINGS.paused` | `vendor/.../endpoints/play.lua:87`; `.../utils/gamestate.lua:823-830`; `vendor/jackdaw-balatro/crates/jackdaw-core/src/game.rs:364-367`; `docs/balatrobot.md:222-224` | true면 게임 이벤트 처리 정지(일시정지/옵션/승리 화면/게임오버 화면). active run 중 true면 hold 대상 | **GAME_OVER/승리 화면에서도 true** (`game.rs:364-365`, `docs/balatrobot.md:222-224`) → terminal/VICTORY 우선 처리, active phase에서만 hold. F8 agent pause와 별개 |
| `G.CONTROLLER.locked`, `G.STATE_COMPLETE`, `E_MANAGER.queues` | Exporter readiness `inspect_readiness:1924-2115` (`phase_ready`/`anim_idle`), `fingerprint_state:2646-2685` | 전환 중 입력 lock/큐 대기. 기존 LIVE-2/barrier가 이미 처리 | overlay hold와 중복 금지(추가 debounce 금지) |

### 1.3 Run status (Victory / Endless / Game Over)

| 신호 | 근거 path | 의미 / 판정 | 한계 |
|---|---|---|---|
| `G.GAME.won` | Exporter `update_verified_win:1794-1813`; `build_run:2229` (`run.won = verified_win`); `serialize_player_view:3529` (`win_verified`); BalatroBot `gamestate.lua:739`; `jackdaw-env/src/reward.rs:30-35` | raw `won=true`는 Ante 8 보스 **패배**에서도 켜짐(G260). Exporter는 active run 중 latch 또는 `ante >= win_ante+1`(Endless)일 때만 verified. Python adapter는 game_over에서만 `win_verified` 요구(`player_view_adapter.py:1472-1486`) | `_verified_win`은 `reset_card_ids`의 G.GAME table 교체 시 리셋(`:796-806`); start_run 훅과 중복 리셋 주의. `win_verified`는 런 종료 후 재진입 전까지 유지 |
| Ante / win_ante | Exporter `build_run:2228` (`win_ante`, default 8); `game.ante`는 `round_resets.ante` 우선(`build_game`, `:2233-2235`); `fingerprint_state:2738+` | `endless = (game.won == true) and (ante > win_ante)` (또는 `ante >= win_ante+1`). Agent도 이미 `last_ante >= 9`/`won`으로 Endless win 로깅(`run_balatrobot_agent.py:5586-5640`, win 감지 `:6100+`). `win_ante`는 challenge에서 8이 아닐 수 있음(`select.rs:303`) | Ante 8 승리 직후 phase는 `round_eval` + `won=true`, `settings_paused=true` 가능(`play.lua:101,125`; `docs/balatrobot.md:222-224`) → game_over가 아닌 win screen이므로 lifecycle VICTORY 별도 판정 필요 |
| Game over | Exporter `PHASE_BY_STATE.GAME_OVER="game_over"` `:1594-1595`; `is_terminal_state:1644-1663`; `fsd_meta.terminal_state` `:3349`; Python `exporter_game_over_is_nonterminal:200-230`, `live_state_source.py:1034-1039` | `GAME_OVER`/`GAME_WON`만 terminal. 비-terminal game_over는 selecting_hand로 repair | transient false game_over 억제 로직 기존 유지 |
| 승리 화면(win screen) | `G.GAME.won==true` + `phase=="round_eval"` 또는 `G.SETTINGS.paused==true`; agent `terminal_outcome` 보정 `:6032-6048` | HUD VICTORY / auto-restart 대기 표시용. Python `victory = verified_won and phase in ("round_eval","game_over")` (terminal handler와 일관) | endless 진입 전까지 phase가 round_eval 유지 가능 |

### 1.4 현재 스냅샷으로 안전하게 추론 불가한 항목 (Fallback 정책)

1. **raw seed 원문**: 계약상 export 금지. 안전한 대안은 §2의 `run_digest` (비가역 digest) 또는 `run_generation`+`run_start_kind`+`run_public_id`. digest 미사용/미존재 시 Continue(같은 run)와 New(같은 seed 명시 재시작)는 `run_start_kind` 없이는 구분 불가 → 보수적으로 "동일 public identity면 preserve" (자동 리셋 안 함).
2. **seeded vs unseeded**: 공개 필드 근거 없음. HUD에 `Seeded` 배지 표시하지 않음. Challenge는 `run.challenge`로 확실히 표시.
3. **overlay 종류**: `G.OVERLAY_MENU` 존재 여부만 신뢰. `overlay_kind`는 whitelist(`options/run_info/deck_view/pause/other`) + 실패 시 `"overlay"`/`"other"`. 알 수 없으면 bool만 사용.
4. **manual MENU vs game-over 자동 MENU**: exporter 단독 스냅샷으로 불가. Python이 (a) 직전 terminal 처리 여부(`handled_terminal_fp`/`terminal_handled_for_generation`), (b) self-initiated `TransitionState.transition_in_progress` 여부로 판정. 둘 다 아니고 active run을 본 세션에서 MENU가 관찰되면 **manual MENU**.
5. **Continue 감지**: `start_run` 훅 인자 `savetext` + `run_digest`/`run_generation`으로 판정. 훅 누락 시 `G.GAME` table 교체 + public identity/digest 비교 fallback; 애매하면 preserve(fail-safe, 사용자 런 상태 파괴 방지).
6. **Exporter 재로드/에이전트 중간 시작**: `run_generation`이 0/감소하거나 첫 관찰이면 **baseline 채택만** 하고 auto-reset 하지 않음. `wins/losses`, 진행 중 런 상태 보존.

---

## 2. Exporter 설계 (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua`)

### 2.1 신규/확장 `fsd_meta` 필드

`build_fsd_meta:3299-3354`에서 계산, `new_object()` 기본값으로 nil-safe(모든 접근 `is_table`/`type`/`pcall`). `serialize_player_view:3496-3531`가 자동 포함.

| 필드 | 타입 / 기본값 | 계산 위치 / 의미 |
|---|---|---|
| `run_generation` | number int ≥0, default `0` | `E._run_generation`: `start_run` hook 호출마다 +1. Continue/Load 포함 호출마다 증가. `E.reset()`에서는 0으로 초기화(프로덕션 재로드 시 Python이 baseline 채택) |
| `run_start_kind` | string `"unknown"` / `"new"` / `"continue"` | hook args에서 `savetext ~= nil`(첫 인자/둘째 인자 테이블 모두 확인) → `"continue"`, 아니면 `"new"`; hook 미관찰 시 `"unknown"` |
| `run_digest` | string hex24 또는 nil/`JSON_NULL`, default `JSON_NULL` | `G.GAME.pseudorandom.seed`가 string이고 non-empty일 때 `stable_hash_hex("fsd_run|" .. seed)` (`stable_hash_hex` 기존 `:3030-3046`). **원문 seed/RNG는 절대 emit하지 않음**. 키 이름은 `run_digest` (기존 `"seed"` 비노출 테스트 호환) |
| `run_public_id` | string hex24, default hash of defaults | `stable_hash_hex("fsd_rid|"..selected_back_key.."|"..stake_level.."|"..challenge.."|"..win_ante)` — digest 없이 run 공개 구성 식별. digest 미사용 정책에서도 deck/stake/challenge 변경 감지 |
| `overlay_open` | bool, default `false` | `type(g.OVERLAY_MENU) ~= "nil" and g.OVERLAY_MENU ~= false` (truthy). `pcall`로 격리. HUD `is_overlay_menu_open()`(`HUD.lua:3727-3735`)와 동일 시맨틱 |
| `overlay_kind` | string `"none"`/`"overlay"`/`"options"`/`"run_info"`/`"deck_view"`/`"pause"`/`"other"` | best-effort: `g.OVERLAY_MENU` 내부의 `config.id`/`ID`/`id`가 string이면 소문자 substring whitelist 매핑, 없으면 `overlay_open and "overlay" or "none"`. 읽기 실패는 `pcall`로 무시 |
| `settings_paused` | bool, default `false` | `type(g.SETTINGS)=="table" and g.SETTINGS.paused==true` |
| `endless` | bool, default `false` | `game.won == true` and `ante > win_ante` (`ante`=`round_resets.ante or game.ante`, `win_ante=number_or(game.win_ante,8)`); `update_verified_win` latch와 독립적으로 계산 |
| `win_screen` | bool, default `false` | `game.won == true and phase == "round_eval"` (Ante 8 클리어 직후 VICTORY 화면; `settings_paused`와 조합) |

- `inactive_phase`(`menu`/`splash`)는 기존 필드 재사용(`:3347-3354`).
- `serialize_player_view`의 `run`/top-level snapshot 필드는 **변경하지 않음**(schema parity 보호). `run.won`/`win_verified` 기존 유지.
- `E.reset()`(`:4911+`)에 `E._run_generation=0`, `E._run_start_kind="unknown"`, `E._run_digest=nil`, `E._run_hook_table=nil`, `E._last_watch_fp=nil` 추가. `reset_card_ids:796-806`에서 `game ~= E._run_ref`일 때 `_verified_win=false` 유지 + `_run_table_epoch` 증가(훅 미설치 fallback 판정용).

### 2.2 `start_run` hook 설치 (nil-safe, 중복 방지)

- `E.install_game_hooks:3451-3485` 또는 `install_hooks:4889`에서 `E._start_run_hook_installed` 플래그로 1회 설치.
- 우선순위: `type(root.start_run)=="function"` 래핑 (load.lua:98의 `G:start_run`과 start.lua:147의 `G.FUNCS.start_run` 내부 위임 모두 포착); 없으면 `root.FUNCS.start_run` 래핑. 두 곳 동시 래핑 금지(이중 증가 방지). 래퍼:
  ```lua
  local orig = ...
  root.start_run = function(self, args, ...)
    E._run_generation = (E._run_generation or 0) + 1
    local kind = "new"
    if is_table(args) and args.savetext ~= nil then kind = "continue" end
    E._run_start_kind = kind
    E._run_generation_pending = true
    E._last_watch_fp = nil -- overlay/run watch urgent 발행
    return orig(self, args, ...)
  end
  ```
  pcall로 감싸지 말고 원 호출 오류 전파(기존 `install_game_hooks`의 re-error 패턴 참조). `pcall` 실패 시 플래그 롤백.
- 훅이 아직 없거나 `G.GAME` table만 교체된 경우: `reset_card_ids`에서 `not E._run_generation_pending`이고 table ref가 바뀌면 `_run_generation += 1`, `_run_start_kind="unknown"`(또는 table epoch 변경을 별도 카운터로 두고 `run_start_kind` unknown 유지). 훅이 fires하면 pending 해제.
- `run_digest`는 `serialize_player_view`에서 현재 `G.GAME.pseudorandom.seed`로 매번 계산(또는 run table ref 캐시). seed 없으면 `JSON_NULL`. **snapshot/observation/로그에는 넣지 않음**.

### 2.3 Fingerprint / dirty / 발행 설계

- `fingerprint_state(g, now)`(`:2646-2820`)에 아래를 **추가**:
  `fsd.run_generation`, `fsd.run_start_kind`, `fsd.run_digest`, `fsd.overlay_open`, `fsd.overlay_kind`, `fsd.settings_paused`, `fsd.endless`, `fsd.win_screen`, `fsd.inactive_phase` (기존 `inactive_phase`는 현재 fingerprint에 없음 → MENU 진입/이탈도 새 스냅샷 발행되도록 추가). `E._verified_win` 기존 포함(`:2667`) 유지.
- `public_state_fingerprint(g)`(`:3077-3180`)에는 **run identity만** 추가: `run_generation`, `back`/`stake`/`challenge`/`win_ante`, `run_digest`(있으면). **overlay_open/settings_paused/inactive_phase는 넣지 않음**:
  - `state_fingerprint`/`state_epoch`(`next_state_epoch:1898`)는 board/PIMC/barrier epoch이므로 overlay/메뉴 일시상태로 epoch가 바뀌면 overlap PIMC 캐시 무효화·불필요 재추론 발생.
  - 반면 `run_generation`/run identity 변화는 새 런의 동일 ante1/round0 blind_select라도 반드시 epoch/fingerprint가 달라져야 하므로 포함.
- `compute_ui_fingerprint:3290` 변경 없음(하이라이트 전용).
- 발행 latency: `E.tick:4721-4890`은 `fingerprint_state`가 바뀌면 `export_document` 후 `deliver`. 기존 urgent edge는 `phase_ready`/`anim_idle` 상승만 감지(`:4760-4790`) → **watch 상태(`overlay_open`, `settings_paused`, `inactive_phase`, `run_generation`, `run_start_kind`, `endless`, `win_screen`)의 변화를 tick마다 가벼운 scalar 비교로 감지해 `E._pending_urgent_edge=true` 설정** (최소 0.1s `MIN_URGENT_INTERVAL_S` 상한 유지). 이렇게 하면 overlay open/close, MENU 진입, new run 전환이 0.25s throttle을 기다리지 않고 0.1s 내 전달됨. 정상 전투/상점/팩 액션 fingerprint/ready 로직은 변경 없음 → LIVE-2 및 0ms tempo 영향이 없음.
- `E.push_once:4458`도 동일 `fingerprint_state` 캐시를 쓰므로 자동 일관.
- `deliver`/`fallback`/`state_key`(`export_document:4447-4456`) 변경 없음(하위 호환). `state_key`는 `phase|ante|round` 그대로 유지.

---

## 3. Python Background State Management 설계

### 3.1 데이터 흐름

1. Exporter `serialize_player_view` → `fsd_meta` 포함 NDJSON TCP / atomic JSON fallback.
2. `companion_stream.PlayerViewStreamReceiver` → raw view dict(기존 `fsd_meta` pass-through; `companion_stream.py:893-906` duplex HUD 상태와 별개).
3. `LiveStateSource._exporter_sample` (`live_state_source.py:990-1065`):
   - `PlayerViewAdapter.translate(view)` → 기존 `snapshot`/`mask`(변경 없음, schema 1.0.0).
   - `exporter_view_to_gamestate(view, snapshot)` (`:589-635`): inactive `menu`/`splash` → `state="MENU"/"SPLASH"`. `overlay_open`은 phase/state를 바꾸지 않음(게임은 active phase 유지).
   - `fsd_meta = extract_fsd_meta(view_copy)` (`:1046`).
4. `PlayerViewAdapter`:
   - `FSD_META_KEYS`(`player_view_adapter.py:196-229`)에 신규 키 추가: `run_generation`, `run_start_kind`, `run_digest`, `run_public_id`, `overlay_open`, `overlay_kind`, `settings_paused`, `endless`, `win_screen`.
   - `extract_fsd_meta`(`:231-277`)는 whitelist 복사. 정규화 추가: `run_generation`은 int≥0만 유지(bool 제외), `run_start_kind`는 `{"new","continue","unknown"}` 외 값은 `"unknown"`, `overlay_kind`는 whitelist 외 `"other"`, `run_digest`/`run_public_id`는 hex/non-empty string만. 알 수 없는 키는 기존처럼 drop.
   - `exporter_view_to_gamestate`가 반환하는 dict key set(`state, phase, won`)은 변경하지 않음 — 기존 테스트 `test_live_state_source.py:206` 유지.
5. `LiveStateSample.fsd_meta`/`player_view` → agent `state_fsd_meta` (`run_balatrobot_agent.py:5626-5637`).
6. Agent가 lifecycle를 계산하여 HUD flat payload (`_emit_hud:3724-3860`)에 추가 → `fsd_hud_state.json` / duplex `hud_state` → HUD `poll_state_file:3118-3365` parsing.

### 3.2 Run identity state machine & auto-reset 정책

Agent 내부 상태(신규, `run_active` 근처):
```
run_identity = {
  generation: int|None, start_kind: str, digest: str|None,
  public_id: str|None, initialized: bool, terminal_seen_for_gen: bool,
  manual_menu: bool, overlay_active: bool, first_decision_gen: int|None,
}
```
Active snapshot(`snapshot.phase in ACTIVE_RUN_PHASES`, `exporter_inactive_phase` 없음) 수신 시:

- `is_first = not initialized` → baseline 채택만, **reset 없음**(중간 시작/Exporter 재로드 보호). `last_deck/last_stake`만 snapshot에서 갱신.
- `kind == "continue"` (또는 `digest` 동일 & generation 동일/증가) → **same run preserve**. (Continue 후 재개: Action-Barrier, Overlap PIMC, refusal, HUD sticky, JSONL log, last_deck/stake 모두 유지.)
- New run 판정 (`_is_new_run`):
  - `digest` 존재 && 기존과 다름 → new
  - 또는 `public_id` 다름 → new
  - 또는 `kind == "new"` && `generation` 변경 → new (같은 seed 명시 New Run 포함)
  - 또는 `kind != "continue"` && `generation` 변경 && (digest 미제공이면 public/public+phase regression) → new
  - `generation`이 nil/0/감소(Exporter 재로드) → **reset 금지**, baseline 재채택.
  - `fsd_meta` 없는 RPC-only/구형 snapshot → 기존 로직(terminal 후 새 active run, ante/round regression)만 fallback.
- New run 확정 시 `_on_new_run_boundary(snapshot, meta)` **1회 실행**:

| 대상 | 조치 |
|---|---|
| Action-Barrier | `action_barrier.force_reset()` (dispatch anchor/readiness/refusals 초기화; `notify_transition_start` 불필요 — 일반 액션 0ms 유지, blind-boundary는 기존 `check_pre_dispatch` 60ms readiness 적용). `rejected_actions.clear()`, `denied_consumable_actions.clear()`, `no_blind_refusal_cooldown_*`, `blind_precondition_*` 초기화 |
| Overlap PIMC | `overlap_payload_cache.clear()`; `live_overlap_scheduler.reset()`; `last_overlap_extra={}`; `last_board_fingerprint/last_ui_fingerprint/last_frame_id` 새 meta로 갱신, `last_state_fp=None`, `last_reorder_state_fp=None`, `reordered_this_state=False` |
| Round/terminal 상태 | `round_eval_key=None`, `round_eval_since=None`, `cash_out_sent_keys.clear()`, `handled_terminal_fp=None`, `terminal_wait_logged_fp=None`, `run_win_logged=False`, `verified_win_latched=False`, `restart_pending=False`, `restart_failure_count=0`, `restart_backoff_until=0.0`, `last_restart_error=None`, `waiting_for_run_announced=False`, `manual_menu=False`, `overlay_active=False` |
| HUD sticky | `_reset_sticky_hud_decision()` (`HudStickyDecisionState.reset:229`, `last_p_win=None`, `last_action_label="-"`, `top_candidates=[]`); HUD payload `run_generation` 증가 → HUD도 `HUD._sticky`/anim/`_last_run_marker` 리셋 |
| JSONL log rotation | 기존 open run이 있으면 `_end_live_log_run(clean_exit=True, write_session_end=True)`(`run_balatrobot_agent.py:4774-4804`) → `_ensure_live_log_run`가 새 deck/stake로 새 `live_run_*.jsonl` 생성(`:4806-4875`; `live_log_rotator.start_run:335-373`). 같은 런 Continue/수동 MENU 중에는 end/rotate 하지 않음. `--log-jsonl` 단일 파일은 기존 그대로 append(회전은 `AsyncRunLogger` auto-rotate 경로만) |
| `--repeat-last-run` 동기화 | `run_identity_from_snapshot(snapshot)` (`balatrobot_adapter.py:180`)로 `last_deck,last_stake` 즉시 갱신(기존 `_observe_run_identity_and_cancel:4451-4480` 로직을 boundary에서 선행 실행). 이후 auto-restart `start`가 새 덱/스테이크 사용 |
| 유지 | 누적 `wins/losses`, `step`, `hud_step`, F8/F9/control prefs, `mode`, singleton lock, session metadata |
| HUD 표시 | `lifecycle="new_run"` (첫 decision 전까지), `run_generation`/`run_deck`/`run_stake`/`run_challenge` 갱신, `phase`는 snapshot phase |

### 3.3 Manual MENU vs game-over auto-restart vs Continue

- **Terminal 자동 재시작 (기존 유지)**: `terminal_outcome` 처리(`:5829-6100`)에서 `restart_pending=True`, `handled_terminal_fp=terminal_fp`, `restart_*` 진행. 이어서 `_attempt_restart_transition`(`:4110-4445`)의 `_restart_run`(`:2202-2420`)이 `client.menu()` 호출 → stable MENU → `client.start(last_deck,last_stake)` 호출. 이 경로에서 관찰되는 MENU는 `transition_state.transition_in_progress=True`이고 terminal이 이미 처리된 상태이므로 **manual MENU로 오인 금지**.
- **Manual MENU (신규)**: active run을 본 세션에서 `raw_state=="MENU"`/`inactive_phase=="menu"` 관찰 &&
  `not transition_state.transition_in_progress` &&
  `not terminal_handled_for_current_generation` &&
  (`run_active == True` or active run seen this session) &&
  `not self_initiated_restart_pending`:
  - `manual_menu=True`; `restart_pending=False`; `restart_backoff_until=0`; `restart_suspended_reason` 유지(또는 clear); `restart_failure_count=0`.
  - **`menu()`/`start()` RPC 절대 호출 금지.** `--auto-restart` ON이어도 시작하지 않음; `--deck/--stake`로 덮어쓰지 않음.
  - HUD status는 기존 `_wait_status()`(paused→"PAUSED", auto off→"AUTO:OFF", else "IDLE") 유지 + `lifecycle="menu"`, `menu_reason="manual"`, `phase="menu"`, `overlay_open=false`.
  - JSONL: rate-limited `wait="manual_menu_wait"` (기존 `run_state=WAITING_FOR_RUN`), `last_deck/last_stake` 보존.
  - `run_active`는 유지(또는 `seen_run_in_session=True`), log run file은 열린 상태 보존(Continue 대비).
  - MENU에 머무는 동안 `runtime`은 짧은 idle sleep/heartbeat; `auto_restart`가 켜져 있어도 `self`가 `start`하지 않음.
  - 사용자가 New Run을 시작(active snapshot + new generation) → `_on_new_run_boundary` 실행, `manual_menu=False`, `last_deck/last_stake` 새 런 값으로 동기화, 이후 그 런의 GAME_OVER부터 auto-restart 재개.
  - 사용자가 Continue(같은 seed/run, `kind=="continue"` 또는 identity 동일) → `manual_menu=False`, **모든 런 상태 보존**(barrier/overlap/refusal/sticky/log/last_deck/stake).
- **Startup MENU**: 세션에서 아직 run을 본 적 없고(`not seen_run_in_session`) `repeat_last_run`이면 기존처럼 last identity 없으면 `waiting_for_last_run_identity`로 대기(`test_live_repeat_last_run.py:398` 유지). `auto_restart` + CLI deck/stake + `not repeat_last_run`인 기존 startup transition(`:5206-5268`)은 하위 호환을 위해 유지하되, "manual MENU return" 이후에는 절대 타지 않음(별도 `manual_menu` 플래그로 분기). 필요 시 `--no-startup-autostart` 옵션으로 별도 tightening 가능(기본은 기존 테스트 보존).
- **계약**: `_restart_run`의 `manual_run_detected` cancel 로직(`:2249-2330`, 테스트 `:715-847`)은 유지.

### 3.4 OVERLAY_MENU / settings paused hold

- Agent helper `_overlay_hold_reason(meta, phase, terminal_outcome)`:
  ```
  if terminal_outcome is not None: return None  # GAME_OVER/VICTORY 우선
  if meta.get("overlay_open") is True: return "overlay_open"
  if meta.get("settings_paused") is True and phase in ACTIVE_RUN_PHASES:
      return "settings_paused"
  return None
  ```
  `phase=="game_over"`/inactive menu 또는 win screen은 terminal/victory 처리로 우선.
- Main loop 위치: `state_fsd_meta` 계산(`:5626-5637`) + `terminal_outcome` 계산 후, **barrier observe/settle(`:5648-5680`) 이후, inference(`:6205+`) 이전**:
  - barrier가 blocking(`AWAITING_COMMIT`/`SETTLE`/`RECOVERING`)이면 기존 `action_barrier.observe`/recovery는 그대로 수행(진행 중 커밋 정산은 막지 않음). 단 새 `mark_in_flight`/새 dispatch 없음.
  - `hold_reason` 있으면:
    - inference/policy 미호출, RPC 미호출(refusal 카운터 미증가), `last_action`/sticky 갱신 안 함, `last_phase`/context는 snapshot 값 유지.
    - HUD payload: `lifecycle="overlay"`, `overlay_open=true`, `settings_paused`, `overlay_kind`, status는 `RUNNING`/기존 그대로 두어 HUD가 배지 OVERLAY로 덮음(`PAUSED`/`DISCONNECTED` 우선).
    - JSONL wait rate-limited `wait="overlay_hold"`, `overlay_kind`, `run_generation`.
    - `_sleep_with_heartbeat(min(_auto_wait_s(...), 0.05))` 또는 receiver event wait; step은 유지(감소 없음). Control `_sync_hud_control()`/`paused` 루프는 계속 반응.
    - `overlay_active=True`.
  - `hold_reason is None`으로 바뀌면 `overlay_active=False`; **즉시** 기존 정상 루프(inference→dispatch)로 진행. 추가 sleep/min-settle 없음.
- Action-Barrier defense-in-depth:
  - `_extract_observation`에 `overlay_open = _opt_bool(meta.get("overlay_open"))`, `settings_paused = _opt_bool(meta.get("settings_paused"))` 추가 (obs view `fsd_meta`/meta 인자 모두).
  - `check_pre_dispatch:866`에서 structural 검사 후(ready_key/`_ready_since` 갱신은 평소대로 수행하되 `reset_readiness`는 호출하지 않음) `if info["overlay_open"] is True or info["settings_paused"] is True: return False`.
  - `pre_dispatch_block_reason`도 `"overlay_open"`/`"settings_paused"` 반환. **`_structural_block_reason`에는 넣지 않음** → overlay 때문에 `observe()`가 `reset_readiness()`를 호출해 blind-boundary 60ms을 새로 유발하지 않음. 일반 액션은 `debounce_normal_s=0.0` 그대로.
  - `overlay_open`/`settings_paused`는 `state_epoch`/`state_fingerprint`(board)에 포함되지 않으므로 overlay 종료 후 같은 board면 `overlap_payload_cache` 재사용 → 즉시 dispatch.
  - overlay 중 refusal 기록 없음(회로차단기 오작동 없음); 기존 refusal key/카운트는 보존. `record_refusal`의 `(state_epoch,phase,blind_on_deck)` 키만 사용하므로 overlay가 키를 바꾸지 않음.
  - RPC-only/구형 exporter: `overlay_open`/`settings_paused` 없음 → 기존 동작 그대로(fail-open, false hold 없음).
- F8 `paused`와의 관계: F8은 기존 `while paused` 루프(`:4956+`)로 blocking; UI 배지 우선순위는 `PAUSED` > `OVERLAY`. `settings_paused`는 게임 자체 pause이므로 agent F8 상태를 변경하지 않음.

### 3.5 HUD payload 신규 flat 필드 (`_emit_hud:3724-3860`)

`parse_json_flat` 제약(`docs/HUD_PROCESS_FSM_DESIGN.md §1.5`; nested/배열/hyphen 불가)에 맞춰 **모두 top-level flat scalar**:
- `lifecycle`: `"run"|"menu"|"new_run"|"overlay"|"victory"|"endless"|"game_over"|"waiting"|"paused"|"disconnected"`
- `overlay_open` bool, `overlay_kind` string, `settings_paused` bool
- `run_generation` int, `run_start_kind` string
- `run_deck` string (`BLUE` 등 정규화; active 관찰값), `run_stake` string (`GREEN` 등), `run_challenge` string (`""`/id), `run_won` bool, `run_endless` bool, `win_ante` int, `run_seeded` bool(false 고정 또는 생략)
- `menu_reason` string (`""|"manual"|"startup"|"game_over"`)
- `wait_reason` string (`""|"overlay_hold"|"manual_menu_wait"|"waiting_for_run"|...`) — `_sanitize_hud_action_label` 금지어 목록에 `overlay_hold`/`manual_menu_wait` 추가하여 action_label 누출 방지.
- 기존 `deck`/`stake`/`last_deck`/`last_stake`/`phase`/`status`/`wins`/`losses`/`paused`/`auto_restart` 등은 유지. `phase`는 MENU 시 `"menu"`로 명시(기존 stale phase 문제 해결).

Lifecycle 결정 우선순위(agent):
1. `status=="DISCONNECTED"` → disconnected
2. `paused`(F8) → paused
3. `overlay_open`/`settings_paused` hold → overlay
4. `raw_state in ("MENU","SPLASH")`/inactive → menu
5. verified win & phase in (`round_eval`,`game_over`) & not endless → victory
6. `run_won`/`run_endless` (ante > win_ante) → endless
7. `phase=="game_over"` → game_over
8. `run_generation` 새 런 & 아직 decision 없음 → new_run
9. else active run (`run`)
10. 미시작/MENU 대기 → waiting/menu

---

## 4. HUD 설계 (Mini 3-Zone + Full)

### 4.1 재사용 vs 신규

**재사용**: `HUD.state`/`HUD.control`/`HUD.ui`(기본값 `BalatroFSD_HUD.lua:49-117`), `resolve_status_badge:1141-1197`, `evaluate_action_rows`(`:1249-1392`), `update_run_marker_and_maybe_reset:438-490`, `draw_hud:4472-5125`, `compute_mini_bar_bounds:4160-4221`, `button_specs/layout/draw_button_row:4242-4390`, `build_display_lines:4392-4470`, `poll_state_file:3118-3365`, `HUD.fsm` overlay hide(`:3794-3868`), `evaluate_action_rows` mismatch/stale, sticky `HUD._sticky`.

**신규 HUD state 필드**(기본값; `poll_state_file`에서 flat parse, absent 시 기존 동작 유지):
`lifecycle="waiting"`, `overlay_open=false`, `overlay_kind=""`, `settings_paused=false`, `run_generation=0`, `run_start_kind="unknown"`, `run_deck="--"`, `run_stake="--"`, `run_challenge=""`, `run_won=false`, `run_endless=false`, `win_ante=8`, `menu_reason=""`, `wait_reason=""`.
`HUD.state.run_generation`이 이전 값과 다르면 `reset_sticky_and_anim()` + `HUD._last_run_marker=nil` (기존 `update_run_marker`에 run_generation 조건 추가; 기존 ante/round/W-L marker 유지).

### 4.2 상태 배지 확장 (고정 폭 보존)

- `STATUS_BADGE_MAX_LABEL = "DISCONNECTED"`(`:4097-4107`) 그대로 → `MENU`(4), `NEW RUN`(7), `OVERLAY`(7), `VICTORY`(7), `ENDLESS`(7), `PAUSED`(6), `THINKING`(8), `WAITING`(7) 모두 예약 폭 안. **상태 pill/버튼/[F5] x 앵커 1px도 이동 없음.**
- `STATUS_COLORS`(`:1079-1085` 부근)에 추가(기존 Balatro palette 계열):
  - `MENU`: `{0.62,0.72,0.84}` (WAITING 동일 slate-blue)
  - `NEW RUN`: `{0.34,0.74,0.98}` (THINKING blue)
  - `OVERLAY`: `{0.98,0.68,0.24}` (PAUSED amber와 구분되는 주황/골드)
  - `VICTORY`: `{0.29,0.87,0.50}` (emerald) + gold accent 가능
  - `ENDLESS`: `{0.961,0.773,0.259}` (Balatro gold)
- `resolve_status_badge` 우선순위:
  `DISCONNECTED` > `PAUSED`(control/state/raw) > `OVERLAY`(lifecycle=="overlay" or state.overlay_open) > `MENU`(lifecycle=="menu") > `VICTORY`(lifecycle=="victory") > `NEW RUN`(lifecycle=="new_run") > `ENDLESS`(lifecycle=="endless" and not busy) > `THINKING`(busy) > `DWELL`(기존 explicit dwell) > `PLAYING`(기존).
  - 기존 raw status 매핑(`IDLE`/`AUTO:OFF`/`WAITING`/`MENU`/`MANUAL_WAIT`/`LAUNCHING...`)은 lifecycle 미제공 구형 payload에서 그대로 동작 → 기존 테스트 불변.
- `evaluate_action_rows`:
  - `lifecycle=="overlay"`/`overlay_open==true` → `{clear=true, reason="overlay", guidance="Overlay open - held", sticky_allowed=true, reset_run=false}`. `draw_hud`의 `use_sticky` 제외 조건(`:4558-4561`)에 `reason ~= "overlay"`가 없으므로 기존 sticky가 dimmed 0.72로 유지됨.
  - `lifecycle=="menu"` → `guidance="Main menu - select run"`, `reason="waiting"`, `reset_run=true`(MENU에서 기존 `update_run_marker`도 reset; sticky/values `--`).
  - `lifecycle=="victory"` → `guidance="Victory - A{ante} {DECK}/{STAKE}"`, `clear`, `sticky_allowed=false`, `reset_run=false`(W/L·Win 100% 유지), `p_win` fresh/verified이면 100%.
  - `lifecycle=="endless"` → 활성 런처럼 동작(clear=false if fresh); guidance fallback `"Endless A{ante} - {DECK}/{STAKE}"`.
  - `lifecycle=="game_over"` → 기존 waiting guidance(`"Game over - waiting"`/auto restart 상태) + reset_run=true.
  - 기존 `PAUSED`/`WAITING`/`DISCONNECTED`/mismatch/stale 우선순위 보존.

### 4.3 Mini 3-Zone 레이아웃 (고정 앵커 / no-jitter)

좌표/높이/버튼 계산은 **전부 기존 유지**: `compute_mini_bar_bounds`(`:4160-4221`, MENU/SPLASH fallback `bar_x=sw*0.26, y=2, h=26`), `MINI_BAR_H=26`(`:4091`), `MINI_EVAL_W=40`, `win_label_reserved_width("Win 100%")`(`:4110-4116`), `sep_x = win_x + win_max_w + 4`, `action_x = sep_x + text_width("|") + 4`(`:4940-4985`), `ellipsize_text_to_width`(`:4140-4154`). 높이 1줄 그대로 → `bar_y=2`, `bar_h<=jokers_top_px-4`(`:4207-4212`) 유지로 **joker 0px overlap 보존**.

- **Left Zone**: 상태 pill(고정 예약 폭 `status_badge_reserved_text_width`) + `[F5] Mode` 버튼. 라벨만 lifecycle 배지로 교체. 폭/간격/`left_budget` 로직 불변.
- **Center Zone**: Eval bar(40px) + 우측정렬 `Win XX%`(예약 폭 `Win 100%` 고정) + `|`(sep_x 고정) + `action_x` 고정 action text(가용 폭 ellipsize) + delta flash. lifecycle 문자열은 모두 `center_base`/`center_with_c2`로만 전달되어 `text_avail_w`로 ellipsize → **어떤 상태에서도 x 앵커 불변**.
  - `MENU`: `win_token="--"`(reset_run), `center_base="Menu · Select run"`, Eval bar muted, `[F5]` 등 그대로. deck/stake는 MENU에서 stale일 수 있으므로 표시하지 않음(또는 `menu_reason=="startup"`이면 미표시).
  - `NEW RUN`: `win_token="--"`(첫 p_win 없을 때), `center_base="New run · {DECK}/{STAKE}"` (challenge 있으면 `"New run · {DECK}/{STAKE} · Ch"`), 첫 decision 이후 정상 `"Select Small Blind"` 등으로 자연 전환. Eval bar muted/0.
  - `OVERLAY`: 기존 `Win`/sticky p_win 유지, `center_base`는 sticky action label(있으면, dimmed 0.72; 없으면 `"Overlay open - held"`). Eval bar/sticky p_win 유지, delta flash는 자연 감쇠. `overlay_kind`가 `"options"`/`"run_info"` 등이면 `"{kind} - held"` 표시 가능.
  - `VICTORY`: `win_token="100%"`(verified win일 때; 아니면 기존 p_win/`--`), `center_base="Victory · {DECK}/{STAKE}"`, Eval bar emerald full. W/L·A·R은 meta에 유지.
  - `ENDLESS`: 정상 액션/`Win XX%`/Eval bar 그대로; `center_base`(decision 없을 때) `"Endless · A{ante} · {DECK}/{STAKE}"`. 배지 ENDLESS + Full meta에 `Endless` 표기.
  - `GAME_OVER`: `win_token="--"`(reset), `center_base="Game over - {wait guidance}"` (auto restart wait/off), Eval bar muted.
  - deck/stake/run context: active run에서는 `center_base`를 액션 텍스트로 우선 사용하고, Mini에서는 lifecycle 전환/대기/승리/새 런에서만 deck/stake를 center 문자열에 포함; Full meta에 상시 표시.
- **Right Zone**: `[F6] Pace`..`[F10] Run` specs/폭/간격/`layout_button_specs`/`HUD.ui.buttons` 그대로(`button_specs:4242-4295`, `layout_button_specs:4297-4356`). lifecycle로 버튼 추가/제거 없음. hitbox 100% 동일.

### 4.4 Full 패널

- 헤더 status pill + Win XX% + Win bar 유지; 배지 라벨만 lifecycle로 확장 (예약 폭 이슈 없음).
- `Now:`/`Top:`:
  - OVERLAY: sticky decision 유지(dimmed 0.72) + cue `"[HOLD]"` (기존 `thinking_dots_label` 대신 overlay cue; 토큰 폭 변경은 line 내부라 center anchor 없음). sticky 없으면 `Now: Overlay open - held`, `Top: --`.
  - MENU: `Now: Main menu - select run`, `Top: --`.
  - VICTORY: `Now: Victory · {DECK}/{STAKE}`, `Top: --` (또는 `Restarting...` / `Auto restart off`).
  - NEW RUN: `Now: New run · {DECK}/{STAKE}`, `Top: --` (decision 전).
  - ENDLESS: 정상 action/top 유지.
- `meta_line`(`:4715-4725`): 기존 `W/L · A/R · infer · Auto · Pacing` 뒤에 lifecycle/deck-stake/challenge를 **append** (기존 substring/테스트 보존):
  ` ... · {DECK}/{STAKE}` + (challenge 있으면 ` · Ch:{truncate(challenge,12)}`) + (lifecycle victory/endless/new_run/overlay/menu면 ` · {LifecycleLabel}`). Full 패널은 `w` autosize + `sw-20` clamp(`:4800-4815`) 그대로, 긴 문자열은 `ellipsize_text_to_width`로 clamp.
- `source_line`/`update_line`/footer 버튼 유지.
- `read_live_game_snapshot`(`:1007-1061`)는 기존 6 phase만 매핑 유지; MENU/OVERLAY는 agent payload lifecycle/state 필드로 표시. HUD 로컬 `G.OVERLAY_MENU`는 `step_hud_fsm` hide guard(`:3794-3868`)에서만 사용 — **기존 테스트 `G.OVERLAY_MENU=true → HIDDEN` 유지**. status 패널은 계속 표시(OVERLAY 배지).
- Sticky:
  - 보존: THINKING/transition/OVERLAY/stale/mismatch (기존 `use_sticky` 로직 `:4553-4592`).
  - 리셋: `run_generation` 변경, MENU/GAME_OVER(`update_run_marker:438-490`), DISCONNECTED(기존), `eval.reset_run`.
  - VICTORY: 표시는 lifecycle guidance로 대체하되 `HUD._sticky`는 유지(같은 런 Endless 계속 시 즉시 복귀 가능), p_win/anim은 유지.
- F5–F10 / 마우스 / drag / click-through / `handle_keypressed` fallback(`:5127-5360`) 변경 없음. `HUD.ui.buttons`는 draw 시 매 프레임 재계산 유지.

---

## 5. 테스트 계획 (Subagent 2용)

### 5.1 Exporter Lua 회귀 (`tests/unit/test_lua_companion_exporter.py`, `test_lua_tcp_bus_and_hud_fsm.py`)
- `start_run` hook: `G.FUNCS.start_run`/`G.start_run` 호출 시 `run_generation` 증가, `savetext` 유무로 `run_start_kind` `"new"/"continue"`, 중복 래핑 없음(1회만 증가), nil `G.START_RUN` 안전.
- `run_digest`: `pseudorandom.seed` 설정 시 raw seed/RNG 문자열 미노출 유지(`SEED_SHOULD_NOT_LEAK`/`RNG_SHOULD_NOT_LEAK` 부재), `fsd_meta.run_digest` 안정적·seed 변경 시 변경, seed nil 시 `null`/미존재.
- `fsd_meta` 신규 필드 타입/기본값: `overlay_open` truthy/ nil/false, `settings_paused`, `inactive_phase` MENU, `endless` ante>win_ante, `win_screen` round_eval+won, `run_public_id` deck/stake/challenge 변화.
- Fingerprint: overlay open/close, settings paused, MENU 진입, run_generation 변경 시 **public board fingerprint 동일해도** `fingerprint_state`가 달라져 fresh snapshot emit(`tick`/`push_once`), `state_epoch`은 overlay/paused에서는 불변, run_generation/run identity에서는 증가.
- Urgent 발행: overlay open/close 및 run 전환이 0.1s urgent cap 내 emit(기존 0.25s throttle 대기 없음), LIVE-2 nonblocking queue 테스트(`test_live2_overlap_pimc_idle.py`) PASS 유지.

### 5.2 Python adapter / live_state_source / barrier (`test_live_state_source.py`, `test_action_barrier_fsm.py`, `test_live2_overlap_pimc_idle.py`)
- `FSD_META_KEYS`/`extract_fsd_meta`: 신규 키 whitelist 통과, 알 수 없는/비정상 타입 drop, 구형 view(fsd_meta 없음) → `None`, snapshot에 seed/신규 키 미포함(`snapshot` 스키마 불변).
- `exporter_view_to_gamestate`: MENU/inactive 기존 유지; overlay는 active phase 유지, `state` key set 불변.
- ActionBarrier: `overlay_open/settings_paused` meta로 `check_pre_dispatch` False(사유 `overlay_open`/`settings_paused`), `record_refusal` 미증가, `reset_readiness` 미호출; overlay 해제 직후 **일반 액션(Buy/PlayHand/Discard/etc.) 0ms 즉시 PASS**, blind-boundary는 기존 <=80ms 규칙만; 기존 `test_general_actions_zero_debounce_immediate_even_after_new_run:641`·`test_blind_boundary_debounce_capped_within_80ms:712`·`test_refusal_circuit_breaker:829`·`test_live2_nonblocking:880` PASS.
- `run_identity`/`_on_new_run_boundary` 단위 테스트: 새 digest/gen → barrier/refusal/overlap cache/sticky/log rotate/reset; Continue same digest + kind continue → 모두 보존; Exporter reload(gen 0/감소) → reset 없음.

### 5.3 Agent 통합 (`tests/unit/test_live_repeat_last_run.py` 확장/신규)
1. **manual MENU → New Run new digest auto-reset + deck/stake sync**: active BLUE/GREEN → MENU(manual, auto_restart ON) → YELLOW/BLACK new run active. `menu()`/`start()` RPC 0회, HUD lifecycle menu→new_run/run, `run_generation` 변경 시 barrier/overlap/sticky/log rotate, 두 번째 terminal부터 auto_restart가 YELLOW/BLACK으로 start.
2. **manual MENU → Continue same digest preserve**: 같은 run_digest/kind=continue/active 복귀 시 log file 유지, overlap cache/refusal/sticky/action_barrier 유지, `start` RPC 0회, `--repeat-last-run` last_deck/stake 유지.
3. **manual MENU auto_restart non-interference**: `--auto-restart` ON + `--deck`/`--stake` 제공해도 manual MENU에서 `start` 미호출, `idle` heartbeat, HUD status IDLE/WAITING+lifecycle menu; startup MENU+`--repeat-last-run` 기존 테스트(`test_menu_startup...`) PASS.
4. **game-over auto-restart 유지**: 기존 `test_repeat_last_run_learns_restarts...`/`test_manual_new_run_during_menu_wait...`/delay cancel 테스트 PASS(terminal→menu→start 경로가 manual MENU로 오인되지 않음).
5. **OVERLAY hold/resume**: active selecting_hand + `overlay_open=true` exporter meta → policy 미호출, RPC 미호출, HUD `lifecycle=overlay`, sticky 유지; `overlay_open=false` 다음 snapshot에서 추가 sleep 없이 즉시 dispatch(일반 액션 0ms); `settings_paused=true` 동일; GAME_OVER/승리 화면 `settings_paused=true`는 hold가 terminal/victory 처리 방해 안 함.
6. **JSONL rotation**: new run boundary 시 이전 run file end + 새 file deck/stake header; Continue/수동 MENU 중에는 rotate 없음; `--log-jsonl` 단일 파일 append 유지.

### 5.4 HUD Lua (`tests/unit/test_win11_hud_ux_v2.py`, `test_lua_tcp_bus_and_hud_fsm.py`, `test_hud_sticky_payload.py`)
- lifecycle payload parse(flat만; `parse_json_flat` fallback 포함), 구형 payload 필드 부재 시 기존 배지/표시 완전 불변.
- `resolve_status_badge`: MENU/NEW RUN/OVERLAY/VICTORY/ENDLESS/PRIORITY(DISCONNECTED/PAUSED) label/color; 기존 6 배지 테스트 PASS.
- Mini: 각 lifecycle 상태에서 `center_x` Eval bar anchor, `win_x`, `sep_x`, `action_x` **x 좌표 불변**(`test_topbar_center_x_pinned...:1332`, `proportional_font:1425` 확장); 긴 deck/stake/challenge 문자열 ellipsize; narrow width(`test_mini_mode_narrow_width:1224`) overlap 없음; 버튼 hitbox(`:1605`) 100% 동일; `compute_mini_bar_bounds` fallback/MENU 및 joker 0px overlap 유지.
- Full: meta_line에 deck/stake/challenge/lifecycle append, Now/Top OVERLAY cue/sticky dimmed, VICTORY/MENU guidance; hitboxes/click-through(`test_mouse...:1051`) 유지.
- Sticky: `run_generation` 변경/MENU/GAME_OVER reset, OVERLAY/THINKING preserve, VICTORY는 display만 guidance(내부 sticky 유지) — `test_sticky_decision_mini_mode...:2016` 확장.
- `G.OVERLAY_MENU=true` FSM hide guard 기존 테스트(`test_lua_tcp_bus_and_hud_fsm.py:533-541`) PASS; HUD 버튼/F-keys(`:563`) PASS.
- HUD state missing/지연/구형 `fsd_hud_state.json` 무변경 동작(`:1783`, `:1864`).

---

## 6. 리스크 / 엣지 케이스 / 권장 범위

1. **Digest 계약 리스크**: `G.GAME.pseudorandom.seed` 원문은 기존 Public-State-Only/`PlayerView` 타입 계약 위반. 원문은 절대 넣지 말고 `fsd_meta.run_digest`(비가역, snapshot/observation/로그 제외) + `run_generation`/`run_start_kind` 조합을 사용. 키 이름은 `run_digest`로 유지해 `"seed"` 비노출 테스트를 약화시키지 않음. 문서에 "fsd_meta lifecycle digest만 예외, 원문/관찰 비노출"을 명시하고 테스트로 고정. 정책상 엄격 유지가 필요하면 digest 없이 `run_generation`+`run_start_kind`+`run_public_id`만으로도 동작.
2. **hook 이중/누락**: `G.start_run`과 `G.FUNCS.start_run` 동시 래핑 금지; `E._run_generation_pending`으로 table-ref fallback 이중 증가 방지. Exporter 재로드/중간 attach 시 generation 리셋은 Python이 baseline 재채택으로 처리(절대 기존 런 wipe 금지).
3. **MENU 오인**: game-over 자동 `_restart_run`의 `menu()` 호출을 manual로 오인하면 auto-restart가 멈춤 → `transition_state.transition_in_progress`/`terminal_handled_for_generation`/`restart_pending` 우선 확인. 반대로 manual MENU에서 auto-start하면 사용자 덱 선택 hijack → `manual_menu` 동안 `start()` 절대 금지. Startup auto-start는 기존 테스트 호환 위해 manual return과 분리.
4. **Overlay hold 남발**: `G.SETTINGS.paused`는 승리/게임오버에서도 true이고, F8 pause와 별개 → terminal/victory/menu 우선, active run phase에서만 hold. `G.OVERLAY_MENU` 읽기 실패는 false(non-hold)로 fail-open. overlay를 `_structural_block_reason`/`public_state_fingerprint`에 넣으면 blind-boundary debounce/epoch/PIMC 캐시 부작용 → 금지(별도 pre-dispatch check + loop hold).
5. **HUD 지터**: 신규 lifecycle 텍스트는 반드시 `ellipsize_text_to_width`로 `text_avail_w` 안에서만 렌더, `STATUS_BADGE_MAX_LABEL`/`WIN_LABEL_MAX_STRING` 예약 폭/mini bar height/버튼 layout 불변. `parse_json_flat` fallback 호환을 위해 신규 필드는 flat scalar만; `hand_cards` 등 기존 배열 외 nested 금지.
6. **Backward compat**: `fsd_meta` 키 누락/구형 exporter/RPC-only source에서는 신규 분기 모두 no-op. `snapshot`/`mask`/schema Rust/Python/Lua parity 변경 없음. `test_lua_companion_exporter.py`의 no-seed/no-RNG 검사, `test_live_state_source.py`의 gamestate key set, HUD 기존 badge/FSM tests를 그대로 통과해야 함.
7. **Zero-Heuristic 경계**: lifecycle/meta는 agent 제어(홀드/리셋/로깅/HUD)에만 사용하고 policy/overlap PIMC/obs payload에 전달하지 않음. `run_generation`은 `public_state_fingerprint`로만 overlap/barrier epoch를 새 런 경계에 맞추는 데 사용하며 물리/점수 계산에는 개입하지 않음. `scripts/verify_solver_signoff.py` `STATIC_GATE=PASS` 유지 조건 준수.
8. **권장 구현 순서(Subagent 2)**:
   (1) Exporter hook + `fsd_meta` + fingerprint + fingerprint tests →
   (2) adapter whitelist/extract + barrier overlay tests →
   (3) agent run_identity / manual MENU / overlay hold / log rotation tests →
   (4) HUD badge / Mini / Full / sticky tests.
   한 번에 한 레이어씩 검증하고 LIVE-2 / HUD 기존 회귀를 먼저 green으로 고정.
