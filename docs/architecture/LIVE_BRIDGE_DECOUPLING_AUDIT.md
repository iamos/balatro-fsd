# BalatroFSD Live Bridge 디커플링 상세 감사 (Read-Only)

- **감사 기준**: `main` `1f1fedf` (2026-12-30), 정적 코드/문서 읽기 전용.
- **제약 준수**: 파일 수정·빌드·학습·평가·`torch`/`_native` import·MPS/GPU·프로세스 신호·git commit/push 없음. 실행 중 V42 학습/P0 작업과 완전 분리.
- **수행 방식**: 영역별 독립 Read-Only 서브에이전트 4개(AREA-1 SMODS/Lua, AREA-2 Jackdaw 이중 역할, AREA-3 추론 런타임, AREA-4 안정성·단계 계획 입력) + 별도 상호검증 서브에이전트 1개.
- **표기**: 모든 경로는 저장소 루트 기준 상대 경로. `[추론]`은 코드에서 직접 검증되지 않은 해석/추정.
- **핵심 전제**: `jackdaw-balatro`는 개발·학습·검증·Sim-to-Live·리플레이·실플레이 궤적 환원에서 유지해야 하는 자산이며, 일반 유저용 Standalone 배포에서 제거 가능한 것은 **라이브 실행·패키징 표면의 의존성**이다.

---

## 0. 핵심 결론 요약

1. **SMODS 의존도는 매우 낮고 치환 가능하지만, 현재 패키징은 100% Steamodded 로더에 의존한다.**
   - Lua 코드의 실제 SMODS API 사용은 `SMODS.current_mod.path` 2곳(Exporter/HUD)뿐이며, 키바인드·훅·UI·Joker/Consumable API는 0건이다 (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:3956-3957`; `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:509-510`).
   - 나머지는 JSON manifest의 `dependencies: ["Steamodded (>=1.0.0)"]` (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.json:12`; `mods/BalatroFSD_HUD/BalatroFSD_HUD.json:12`; `mods/balatro_fsd_bridge/BalatroFSD.json:12`)와 `SMODS_BOOSTER_OPENED` 상태 **문자열**이다.
   - 대체에 필요한 `lovely.toml`은 저장소에 **없다**; `lovely.*` API 사용도 0건이다. Lovely 단독 실행 시 vanilla `main.lua` anchor와 manifest 검증 스크립트 수정이 필요하다.
2. **`jackdaw-balatro`의 개발/학습/검증 의존성(A)은 `vendor/jackdaw-balatro/crates/jackdaw-core`와 `jackdaw-data` 두 Rust path crate에 집중되어 있다.**
   - 루트 `Cargo.toml:9,22-23` 및 `crates/{balatro-core,balatro-solver,balatro-infer}/Cargo.toml`이 직접 참조한다.
   - `third_party/balatrobot`, `jackdaw-bot`, `jackdaw-env`, `jackdaw-py`, Python `jackdaw/`는 workspace/build 의존이 아니므로 일반 유저 패키지에서 빌드 소스로 포함할 필요가 없다.
   - 단, 향후 실플레이 궤적 환원/Sim-to-Live/재현 파이프라인과 `_native` JSON helper·`public_reseed` 계약은 **A로 동결 보존**해야 한다.
3. **현재 일반 유저 라이브(B)는 "Exporter 상태 스트림 + BalatroBot RPC 제어" 이중 구조다.**
   - Exporter는 `jackdaw.player_view/1`을 TCP/atomic JSON으로 **push만** 하며 게임을 제어하지 않는다 (`docs/PHASE4_LUA_COMPANION_EXPORTER.md:26-28,328-329`; `mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:22-26,3748-3789`).
   - 액션·재시작·health는 state source와 무관하게 BalatroBot JSON-RPC(16개 메서드)를 사용한다 (`scripts/run_balatrobot_agent.py:3263-3280,3424-3425,7864-7884`; `src/balatro_fsd/bridge/balatrobot_adapter.py:1356-1470,4918-5146`).
   - 따라서 BalatroBot을 유저 패키지에서 완전히 제거하려면 **신규 Action Dispatcher(액션 명령 envelope + 16-method 상당 기능 + `ActionBarrierFSM` 유지)** 가 선행되어야 한다.
4. **레거시 `mods/balatro_fsd_bridge`는 라이브 런타임/설치 경로에서 미사용이다.**
   - 472줄 / 18,819B, `install.ps1:729-730` 미설치, 훅 설치 없음, `G.FUNCS` 6개 액션만 호출 (`BalatroFSD.lua:436-463`). 참조는 docs/README/tests/reports/AGENTS.md에 한정(실행 경로 0건).
5. **현재 라이브 추론은 PyTorch + NumPy가 필수이며, `_native.pyd`는 Python fallback이 있어도 Windows 기본 구성에서는 사실상 필수다.**
   - `strategy/rl_policy.py:15` 최상위 `import torch`, `checkpoint.py:1592` `torch.load`, `policy_math.py:10`/`checkpoint.py:20` numpy import (`src/balatro_fsd/strategy/rl_policy.py:15`; `src/balatro_fsd/training/checkpoint.py:20-22,1592`).
   - `balatrobot` PyPI 패키지는 Python 코드에서 import되지 않고 외부 서버로만 실행된다 (`scripts/win11/start_balatrobot_server.ps1:68-80`).
   - ONNX/Rust 추론 코드는 현재 저장소에 0건이며, pointer 카드 5-step autoregressive/bitwise/scatter/nonzero 등 export 난제가 크다.
6. **청구 수치 검증**:
   - `0.38ms exporter overhead`는 코드·문서·로그·테스트에서 **발견되지 않았다** (저장소 전체 검색 0건). 릴리스 전 신규 실측이 필요하다.
   - `0ms casino tempo`는 일반 액션 `DEFAULT_DEBOUNCE_NORMAL_S=0.0`, blind 경계만 60ms(최대 80ms)인 **Action-Barrier debounce 설계**이며 end-to-end 실측치는 아니다 (`src/balatro_fsd/bridge/action_barrier.py:36-53,703-713`).
   - `refused_actions == 0`은 평가/승격 SLA 목표이자 테스트 지표이며 정적 보장이 아니다 (`scripts/eval_token_transformer.py:229-267`; `src/balatro_fsd/eval/promotion_gate.py:570-635`).

---

## 1. SMODS 의존성 전수 목록과 Lovely 치환 가능성

### 1.1 모드 자산 규모 및 구성

`mods/`에는 정확히 6개 파일(Lua 3 + JSON 3)이 있고 `lovely.toml`·아이콘·README는 없다.

| 파일 | 줄 수 | 바이트 | SMODS 문자열/실사용 | 역할 |
|---|---:|---:|---|---|
| `mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua` | 5,224 | 174,575 | 3줄: API 1(`:3956-3957`), 상태명 1(`:1611`), 주석 1(`:1`) | 라이브 상태 export/훅 |
| `mods/BalatroFSD_Exporter/BalatroFSD_Exporter.json` | 13 | 470 | manifest dependency `:12` | Steamodded manifest |
| `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua` | 5,771 | 206,814 | 4줄: API 1(`:509-510`), 상태명 1(`:1055`), 주석 2(`:5597,5688`) | HUD/오버레이/런처/버스 |
| `mods/BalatroFSD_HUD/BalatroFSD_HUD.json` | 13 | 541 | manifest dependency `:12` | Steamodded manifest |
| `mods/balatro_fsd_bridge/BalatroFSD.lua` | 472 | 18,819 | 0줄 | 레거시 HTTP sidecar 브리지 |
| `mods/balatro_fsd_bridge/BalatroFSD.json` | 13 | 400 | manifest dependency `:12` | 레거시 manifest |
| **합계** | **11,506** | **401,619** | Lua 11,467줄 + JSON 39줄 | |

### 1.2 SMODS 전역/API/훅/메타데이터/키바인드 전수 인벤토리

| 사용 지점 (file:line) | 내용 | 분류 | Pure Lovely/LÖVE 대체 가능성 |
|---|---|---|---|
| `mods/BalatroFSD_Exporter/BalatroFSD_Exporter.json:2-12` | `id`, `prefix`, `priority=150`, `main_file`, `version=0.1.0`, `dependencies=["Steamodded (>=1.0.0)"]` | SMODS 로더 메타데이터 | **SMODS 제거 가능**: `lovely.toml` manifest/patch로 대체; 단 현재 preflight/install이 JSON manifest를 검증하므로 스크립트 수정 필요 |
| `mods/BalatroFSD_HUD/BalatroFSD_HUD.json:2-12` | `id`, `prefix`, `priority=200`, version `0.2.1`, 같은 dependency | SMODS 로더 메타데이터 | 동일 |
| `mods/balatro_fsd_bridge/BalatroFSD.json:2-12` | `id=balatro_fsd`, `prefix=fsd`, priority 100, 같은 dependency | SMODS 로더 메타데이터(레거시) | 레거시 모드 폐기/제외 대상 |
| `mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:3956-3957` | `if SMODS and SMODS.current_mod and SMODS.current_mod.path then dir = SMODS.current_mod.path` (`pcall` 내부) | **실제 SMODS API 유일 사용처 1** | **즉시 대체 가능**: `:3959-3964` APPDATA fallback이 이미 있고 `BalatroFSD_Exporter._mod_dir`/`configure(fallback_path=...)` override 존재 (`:3950-3966,3825-3855`) |
| `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua:509-510,515-518` | 같은 `SMODS.current_mod.path` 조회 + APPDATA fallback | **실제 SMODS API 유일 사용처 2** | **즉시 대체 가능**: `HUD._mod_dir` override + APPDATA fallback (`:503-536`) |
| Exporter `:1611` / HUD `:1055` | `"SMODS_BOOSTER_OPENED"` 문자열을 `G.STATES` 이름 lookup에 사용 (Exporter `:1701-1719`; HUD `:1049-1064`) | SMODS API 아님(상태명 문자열) | **불필요/nil-safe**. 없으면 vanilla pack state로 동작 |
| Exporter `:3658-3673`, `:3675-3686`, `:3693-3740` | `G.FUNCS.evaluate_play`, 전역 `card_eval_status_text`, `G.start_run`/`G.FUNCS.start_run` 래핑 | Balatro/LÖVE 네이티브 훅 | **SMODS 불필요**. Pure Lovely에서도 그대로 동작 (`pcall` 체인) |
| Exporter `:5157-5172,5222` | `love.update` 체인 설치 | LÖVE 네이티브 훅 | **SMODS 불필요**; 단 `type(love.update)=="function"`일 때만 설치(`:5161-5163`) → Lovely patch anchor가 vanilla `love.update` 정의 이후여야 함 |
| HUD `:5595-5686,5770` | `G.FUNCS.setup_run` 래핑 + `viewed_back` shim, `love.update`마다 재확인(`:5700`) | Balatro 네이티브 훅 + **BalatroBot v1.5.2 호환 shim** | **SMODS 불필요**; BalatroBot 제거 시 불필요/무해 |
| HUD `:5698-5765,5769-5771` | `love.update/draw/keypressed/mousepressed/mousemoved/mousereleased` 체인 | LÖVE 네이티브 훅 | **SMODS 불필요**; Lovely 로드 시점만 보장되면 됨 |
| HUD `:5430-5493` | raw `love.keypressed`에서 F5(모드 cycle), F6(pacing), F7(compact), F8(pause), F9(auto-restart), F10(manual launch), Space(confirm) 처리 | LÖVE 네이티브 키바인드 | **SMODS 불필요**; `SMODS.register_keybind` 사용 0건. 이전 handler로 F5–F10 전달됨(consumed는 Space 확인 성공 시만 true) (`:5430-5488`) |
| Exporter `:190-250`, HUD `:627-681,3845-3851` | `_G.BALATRO_FSD_BUS` SPSC ring (`slot_count=32`) | 순수 Lua 전역 계약 | SMODS 무관; 이름 충돌/버전 불일치 리스크는 별도 (§1.4) |
| `mods/balatro_fsd_bridge/BalatroFSD.lua:5-6,21-22,401-463` | LuaSocket/ltn12 `require`, JSON, blocking HTTP `127.0.0.1:47810/decide`, `G.FUNCS` 6개 액션 호출 | 순수 Lua(레거시) | **SMODS API 0**; 훅 설치 없음, 핫키 주석(`:2-4`)도 미구현. 라이브 미사용 |

- **SMODS 전용 기능 사용은 사실상 0건**: `SMODS.Atlas/Joker/Consumable/Booster/Back/Edition/Blind/UIBox/UIDef`, `SMODS.register_hook`, `SMODS.keybind`, `SMODS.Mods`, `SMODS.process_loc_text` 등 전부 미사용.
- **Lovely 사용도 0건**: `lovely.*` API 호출 없음, `lovely.toml` 없음. Lovely 관련 코드는 `scripts/win11/install.ps1:309-379`(winmm.dll 설치)와 `scripts/win11/preflight_win11.py:867-913`(winmm hash 검증)뿐이다.
- 정적 **로더 의존**만 남는다: JSON manifest의 `dependencies: ["Steamodded (>=1.0.0)"]` + `main_file`이 현재 유일한 자동 로드 채널이다.

### 1.3 SMODS 사용별 분류: 치환 가능 vs SMODS 필수

| 항목 | 분류 | 판단 근거 |
|---|---|---|
| JSON manifest 3개 전체 | **치환 가능(필수 수정)** | 순수 Lovely에서는 JSON이 무시되므로 `lovely.toml`이 자동 로드를 담당해야 한다. 또한 `install.ps1`/`preflight_win11.py`가 JSON manifest를 검증하므로 배포 프로필 수정 필요 (`scripts/win11/install.ps1:634-731`; `scripts/win11/preflight_win11.py:1049-1135`) |
| `SMODS.current_mod.path` 2곳 | **치환 가능** | `pcall` 가드 + APPDATA fallback + configurable `_mod_dir`/`configure`가 이미 존재 (`Exporter.lua:3950-3966`; `HUD.lua:503-536`) |
| `SMODS_BOOSTER_OPENED` 상태명 | **SMODS 필수 아님** | `G.STATES` 존재 시에만 매핑, 없으면 nil-safe fallback (`Exporter.lua:1611-1719`; `HUD.lua:1049-1064`) |
| `G.FUNCS`/`_G`/`love.*` 훅·키바인드 | **SMODS 필수 아님** | vanilla Balatro/LÖVE API만 사용 |
| BalatroBot Lua 모드(참고) | **SMODS 필수(제거 대상)** | `vendor/jackdaw-balatro/third_party/balatrobot/v1.5.2/balatrobot.lua:2,48,53-58,72-80`이 `SMODS.load_file`/version 및 `love.update` 훅 사용. vendor bytes는 수정 금지(`vendor/jackdaw-balatro/UPSTREAM.md`) |

**현재 코드상 SMODS 제거 시 실질 차단 요인**:
1. 자동 로드 수단 부재(`lovely.toml` 없음, `lovely.*` 미사용).
2. `install.ps1`/`preflight_win11.py`의 Steamodded pinned 요구 + JSON manifest 검증 (`scripts/win11/install.ps1:432-480,634-731`; `scripts/win11/preflight_win11.py:917-990,1049-1135,1139-1177`).
3. 비표준 경로/non-APPDATA 환경에서 `SMODS.current_mod.path` 부재 시 경로 저하 (`Exporter.lua:3978-3987`; `HUD.lua:530-535`).
4. Lovely v0.10.0 `lovely.toml` 스키마와 Balatro 1.0.1 vanilla `main.lua` anchor가 저장소에 없어 **미검증 Unknown**.
5. Exporter `install_hooks`가 vanilla `love.update` 정의 이후 로드되어야 함 (`:5161-5163`).

### 1.4 SMODS가 이미 설치된 사용자 환경과의 공존 조건·충돌 리스크

| 영역 | 현재 구현/근거 | 공존 조건/리스크 |
|---|---|---|
| ID/prefix | Exporter `balatro_fsd_exporter`/`fsdexp` priority 150 (`Exporter.json:2,6,8`); HUD `balatro_fsd_hud`/`fsdhud` priority 200 (`HUD.json:2,6,8`); legacy `balatro_fsd`/`fsd` priority 100 (`BalatroFSD.json:2,6,8`) | ID/prefix 자체는 상호 충돌 없음. Lua는 prefix를 참조하지 않음. 구버전 폴더가 다른 폴더명으로 공존하면 중복 로드 가능 |
| SMODS pinned version | installer는 `Steamodded 26.1223.0` pin과 다르면 **기존 smods를 재설치/교체** (`install.ps1:432-480`), preflight는 pinned 불일치 시 fail (`preflight_win11.py:917-990`) | SMODS가 이미 설치된 유저의 버전을 강제로 교체하거나 설치 실패로 이어질 수 있음. Standalone 프로필에서는 SMODS 검증을 선택화해야 함 |
| Loader 이중 로드 | Lovely는 `lovely.toml` 폴더를 주입하고 SMODS는 `*.json`을 로드함 | 같은 폴더에 `lovely.toml`과 JSON을 함께 두면 **이중 로드 위험**. 확정적 해결은 **JSON-only 또는 lovely.toml-only 단일 채널 배포**가 원칙. Lua에는 top-level `_LOADED` 전역 가드가 없음 |
| 훅 체인 | Exporter: `G.FUNCS.evaluate_play` (`:3658-3673`), `card_eval_status_text` (`:3675-3686`), `start_run` (`:3693-3740`), `love.update` (`:5165-5170`); HUD: `G.FUNCS.setup_run` (`:5665-5686`), `love.*` (`:5698-5765`) | 대부분 원본을 체인(`pcall`)하지만, 제3의 모드가 체인 없이 동일 전역을 덮으면 래퍼 유실. `card_eval_status_text`는 `rawset` 전역 교체(`:3678-3679`). `love.update`의 `prev_update(...)`는 pcall 미보호 (`:5167`, `:5715`) |
| 키바인드 | HUD raw F5–F10 + Space (`:5430-5493`); F5–F10은 `consumed=false`라 이전 handler도 실행됨 | 다른 모드가 F5–F10을 쓰면 **이중 동작**. 현재 remap/disable 옵션 없음. Space만 성공 확인 시 소비 |
| 전역 누출 | Exporter가 `local` 없이 전역 대입: `stable_hash_hex`(`:3060`), `run_lifecycle_snapshot`(`:3162`), `public_state_fingerprint`(`:3262`), `refresh_pacing_mode_override`(`:3456`), `resolve_mod_dir`(`:3950`), `flush_send_buffer`(`:4510`), `now_seconds`(`:4749`). HUD는 `BalatroFSD_HUD`(`:13`) | 제3 모드가 동일 전역명 사용 시 덮어씀 리스크. `local` 정리 필요(추후 수정 과제) |
| 공유 버스/전역 | `_G.BALATRO_FSD_BUS` (`Exporter.lua:190-250`; `HUD.lua:627-681`) | 버전(`version ~= 1`) 또는 `slot_count ~= 32`면 ring 재생성 → 구버전/혼재 시 초기 메시지 유실 가능. 중복 로드 시 SPSC 전제(writer 1개) 깨짐 |
| 파일/경로 | Exporter: `fsd_player_view.json`, `fsd_exporter_diag.log` (`Exporter.lua:24-26,3962-3964`); HUD: `fsd_hud_state.json`, `fsd_hud_control.json`, `fsd_hud_config.json`, `fsd_agent.lock`, `fsd_update_status.json`, `fsd_repo_root.txt`, `launch_*.vbs`, `fsd_hud_launch.log` (`HUD.lua:16-44`) | 폴더명이 `BalatroFSD_Exporter`/`BalatroFSD_HUD`가 아니면 sibling 탐색/파일시그니처(`Exporter.lua:3399-3423`; `HUD.lua:1862-1868`) 불일치 가능. `fsd_hud_control.json`은 Exporter가 여러 후보 경로에서 읽어 stale 사본 우선 가능(`Exporter.lua:3399-3423`) |
| 설치 스크립트 | `Install-FsdModDirectory`가 갱신 시 `Remove-Item -Recurse -Force` (`install.ps1:704`), 이후 `setup_zero_shell.py`가 HUD config 재생성 (`bootstrap_win11.py:1381,1514`; `setup_zero_shell.py:346-350`) | 모드 폴더에 저장된 `fsd_hud_config.json` 사용자 설정이 업데이트 시 **기본값으로 초기화**될 수 있음(정적 추론). `install_hud_mod.ps1`은 config 보존 (`:54-100`) |

**결론(Area 1)**: SMODS API 의존은 사실상 `SMODS.current_mod.path` 두 줄뿐이므로 **Pure Lovely 전환 난이도는 "낮음~중간"** 이다. 진짜 난이도는 Lua 코드가 아니라 **로더/배포·preflight 결합(JSON 강제, pinned SMODS 검증, lovely.toml 부재)** 과 기존 SMODS 유저와의 **단일 로더 채널 보장**이다.

---

## 2. 내재화 `jackdaw-balatro` 이중 역할과 의존성 경계

### 2.1 (A) 개발·학습·검증·실플레이 궤적/리플레이 의존성 — **유지 필수**

#### 2.1.1 직접 Rust 의존

| 경로 | 참조 내용 | 제거 시 파손 |
|---|---|---|
| `Cargo.toml:9,22-23` | `exclude = ["vendor/jackdaw-balatro"]`; `jackdaw-core`/`jackdaw-data` path dependency | 전체 workspace 3개 crate 빌드 실패 |
| `crates/balatro-core/Cargo.toml:8-9`, `crates/balatro-solver/Cargo.toml:9-10`, `crates/balatro-infer/Cargo.toml:19-20` | `jackdaw-core`, `jackdaw-data` | `_native` 빌드·학습 환경/평가 arena/solver 붕괴 |
| `crates/balatro-core/src/extract.rs:1,5-12,391-472,1032-1061`; `pointer.rs:3,219-228`; `public_reseed.rs:15,49-57,131-140,235-361`; `rules.rs:31,46`; `privileged.rs:33-36` | `Game`/`Action`/`hand_eval`/`player_view`/`rebuild`/data tables | canonical snapshot/mask/observation/재현 기반 붕괴 |
| `crates/balatro-solver/src/combat.rs:3-8`; `order_opt.rs:3-6,145-173`; `boss.rs:126,142-153` | exact scoring/subset clone, joker ordering, boss physics | solver signoff/물리 검증 붕괴 |
| `crates/balatro-infer/src/lib.rs:28-29`; `hybrid_env/*`; `eval_arena/*`; `closed_loop_pool.rs:31`; `fdr.rs:19-22`; `live_order.rs:3-17` | training env, arena, FDR/public reseed, closed-loop pool | PPO 수집/평가/리플레이/PIMC 불가 |
| `crates/balatro-py/src/lib.rs:56-73`; `json_api.rs:135,192,227,258,278` | PyO3 `_native`: NativeHybridVecEnv, NativeEvalArena, NativeClosedLoopPool, AnytimePimcSession, encode_*_json, physics_summary_json, joker_reorder_json, estimate_boss_impact_json 등 | Rust-native 학습/평가/라이브 native 기능 붕괴 |

- Rust 참조 규모(간접 포함, 정적 검색 기준): `crates/balatro-core` 14 files/143 ref lines, `crates/balatro-solver` 10/80, `crates/balatro-infer` 16/132; `balatro-py`는 transitively 의존.
- **Python 학습/평가/리뷰 스크립트는 Python `jackdaw` 패키지를 import하지 않는다** (`train_token_ppo.py`, `eval_token_transformer.py`, `run_v38_pipeline.py`, `calibrate_pwin_grvc.py`, `review_lost_games.py`, `audit_exit_dataset.py`, `inspect_postmortem.py`, `probe_postmortem_solvability.py` 등 검색 0건). 이들은 `_native`/canonical schema를 통해 Rust 엔진에 의존한다.

#### 2.1.2 Vendored 계층 역할 분리 (빌드 의존 vs 참고 자산)

| 대상 | 규모(정적 측정) | workspace/build 의존 | 역할 |
|---|---:|---|---|
| `vendor/jackdaw-balatro/crates/jackdaw-core` | 48 files / 26,310 Rust lines / ~1,048 KB | **직접/간접 필수** | 게임 엔진, scoring, player_view, rebuild |
| `vendor/jackdaw-balatro/crates/jackdaw-data` | 4 files / 14,495 Rust lines / ~416 KB | **직접/간접 필수** | centers/생성 데이터 테이블 |
| `vendor/jackdaw-balatro/crates/jackdaw-bot` | 36 files / 5,244 lines | 아님 | BalatroBot v1.5.2 1:1 계층(참고/개발 자산) |
| `vendor/jackdaw-balatro/crates/jackdaw-env`, `jackdaw-py` | 6,379 / 2,232 Rust lines | 아님 | upstream RL env/Python 확장(미사용) |
| `vendor/jackdaw-balatro/jackdaw/` Python | ~760 KB / 169 `.py` | 아님 | upstream Python API(참고) |
| `vendor/jackdaw-balatro/third_party/balatrobot/v1.5.2` | 74 files / 672,579 B per `VENDORED.md:5-10` | **아님** | endpoint/error/gamestate reference authority (`VENDORED.md:14-25`) |
| vendor tests/fixtures/docs/examples | tests ~4.1 MB, examples ~2.8 MB, docs ~1.3 MB | CI/검증 자산 | LuaJIT oracle, solver signoff, parity fixtures |

#### 2.1.3 개발/검증/궤적/Sim-to-Live 의존 경로 전체

| 경로 | 잭다우 의존 내용 | 근거 |
|---|---|---|
| 학습/평가/전투 시뮬 | `jackdaw-core` 기반 Rust `balatro-infer`/`balatro-solver` + `_native.NativeHybridVecEnv`/`NativeEvalArena` | `crates/balatro-infer/Cargo.toml:19-20`; `crates/balatro-py/src/lib.rs:56-73`; `scripts/train_token_ppo.py:30-50`; `scripts/eval_token_transformer.py:23-25` |
| Sim-to-Live / Sim-to-Sim parity | `scripts/verify_sim2sim_diff.py:1-10,33-40,78-118`가 `jackdaw.player_view/1`을 `PlayerViewAdapter`로 변환해 live snapshot/mask와 차분 | `scripts/verify_sim2sim_diff.py`; `src/balatro_fsd/bridge/player_view_adapter.py:1293-1315` |
| 실시간 상태 수신/디버그 | `scripts/run_companion_receiver.py:1-8,27-37` (companion_stream + PlayerViewAdapter) | `scripts/run_companion_receiver.py` |
| Solver/physics signoff | `scripts/verify_solver_signoff.py:129-131,435-442,541-542`; `scripts/verify_batch_a_physics.py:6-18,82,705-745,939-985` | vendor path + `_native` parity |
| LuaJIT oracle gate | `scripts/verify_luajit_oracles.py:4-15,33`; `crates/balatro-core/tests/luajit_oracles.rs:26-30` | vendor fixtures + Rust engine 대조 |
| Public reseed/FDR/closed-loop/live PIMC | `public_reseed.rs:15,49-57,235-361` (`jackdaw_core::rebuild::from_player_view`), `closed_loop_pool.rs:31`, `src/balatro_fsd/strategy/live_pimc.py:7-16,118-136,264-286`, `overlap_scheduler.py:985-991` | public-state replay/PIMC |
| Evaluator/리뷰/EXIT/GRVC/postmortem | `eval_token_transformer.py`, `review/postgame_review.py`, `review/grvc_calibration.py`, `review/pure_rl_vsr.py`, `inspect_postmortem.py` 등이 `_native` physics/canonical schema 경유 | 각 파일 import + `_native` export (`crates/balatro-py/src/lib.rs:56-73`) |
| **실플레이 궤적 수집/가중치 환원** | 현재 저장소에서 라이브 JSONL을 직접 학습 리워드/가중치로 환원하는 in-repo importer는 **발견되지 않음**. 라이브 JSONL은 회전 telemetry (`live_log_rotator.py:1-30`; `run_balatrobot_agent.py:4737,4858`), postmortem 리플레이는 sim eval (`eval_token_transformer.py:1208-1298`; `inspect_postmortem.py:78-115`). 외부/향후 파이프라인은 `PlayerView` 계약 + `_native` canonical/재현 경로에 의존하게 되므로 **A 보존 대상** | 저 위험: 계약을 동결하면 외부 파이프라인도 보존 가능 |

#### 2.1.4 Hidden couplings (A↔B 공유로 깨지기 쉬운 지점)

1. `src/balatro_fsd/bridge/player_view_centers.py:3-5`가 `vendor/jackdaw-balatro/jackdaw/engine/data/centers.json`에서 생성된 static table (612줄 / 18,677B)이며 exporter adapter·RPC adapter·diagnostics가 공유 (`player_view_adapter.py:23`; `balatrobot_adapter.py:49`; `diagnostics/strategic_diversity.py:34`).
2. `PlayerView` format `jackdaw.player_view/1`이 vendor Rust (`vendor/jackdaw-balatro/crates/jackdaw-core/src/player_view.rs:33,373`), Exporter Lua (`BalatroFSD_Exporter.lua:1-4,22,3748-3789`), Python adapter (`player_view_adapter.py:1-6,57-85`) 3곳에 수동 미러링.
3. `scripts/win11/sync_and_launch_live.ps1:25-29,1911-1917`가 `git rev-parse HEAD:vendor/jackdaw-balatro/crates`를 `_native` 재빌드 stamp에 포함 → dev vendor 변경이 Windows updater 동작에 영향.
4. `player_view_adapter.py:18-22`가 `balatrobot_adapter.py`의 3 심볼(`REROLL_BOSS_RPC_SUPPORTED`, `can_reroll_boss_public`, `pack_skip_legal`) import; `strategy/rl_policy.py:17-20`도 adapter에서 2 심볼(`SHOP_REROLL_CAP`, `apply_shop_reroll_guard`) import; `bridge/__init__.py:3-21`이 adapter 심볼을 eager import.
5. 공유 파일/전역: `fsd_hud_control.json` (HUD writer/Exporter reader), `fsd_hud_state.json` (agent writer/HUD reader), `fsd_player_view.json` (Exporter fallback/agent reader), `fsd_hud_config.json`/`fsd_repo_root.txt`, `_G.BALATRO_FSD_BUS`, 공용 fixtures `tests/fixtures/player_view/`.

### 2.2 (B) 일반 유저 라이브가 실제 사용하는 최소 표면

#### 2.2.1 상태 소스 우선순위/기본값/fallback

| 구간 | 현재 기본값 | 근거 |
|---|---|---|
| Agent CLI 직접 실행 | `--state-source balatrobot` | `scripts/run_balatrobot_agent.py:976-983` |
| `LiveStateSource` 자체 | `state_source="balatrobot"` | `src/balatro_fsd/bridge/live_state_source.py:641-651` |
| Windows Zero-Shell | `state_source="exporter"`, `exporter_port=47830` | `scripts/win11/setup_zero_shell.py:78-106` |
| Windows sync launcher | `$StateSource="exporter"`, port 47830 | `scripts/win11/sync_and_launch_live.ps1:60-63,2590-2593` |
| Windows agent wrapper | `$StateSource="exporter"`, port 47830 | `scripts/win11/start_balatrobot_agent.ps1:66-70,179-181` |
| Exporter 실패 fallback | `--exporter-fallback-balatrobot` 기본 ON → RPC `gamestate` | `scripts/run_balatrobot_agent.py:1017-1019`; `live_state_source.py:1247-1256` |
| Fallback OFF | `LiveStateUnavailableError` | `live_state_source.py:1256` |

> 문서 drift: `docs/PHASE4_LUA_COMPANION_EXPORTER.md:226-227`은 “HUD 자동 실행 기본은 balatrobot” 취지로 기술하지만, 현 Windows 래퍼/Zero-Shell/launcher는 `exporter` 기본이다. 단일 소스로 정리 필요.

#### 2.2.2 상태/전송 프로토콜

- Exporter → Python: loopback TCP `127.0.0.1:47830` NDJSON 1 line/frame, dirty fingerprint skip, 변경 push, heartbeat, urgent throttle; fallback atomic `fsd_player_view.json` (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:22-52,4451-4497,4655-4715`; `src/balatro_fsd/bridge/companion_stream.py:134-271`; `docs/PHASE4_LUA_COMPANION_EXPORTER.md:60-146`).
- Payload: `format="jackdaw.player_view/1"`, top-level keys `format, phase, run, game, current_round, blind, blinds, hands, vouchers, tags, consumable_usage, hand, play, jokers, consumables, shop, pack, deck, deck_size, discard_size, last_score, last_play` + `fsd_meta`, `round_eval_ready`, `win_verified`, `last_hand_joker_triggers` (`mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua:3748-3783`; `src/balatro_fsd/bridge/player_view_adapter.py:57-85,193-240`).
- Python → Exporter duplex: `hud_state`, `confirm_ack`, `update_status`; Exporter → Python: `hud_control` (`src/balatro_fsd/bridge/companion_stream.py:174-271,650-782`; `Exporter.lua:4392-4505`).
- In-memory bus: `_G.BALATRO_FSD_BUS` 32-slot SPSC ring (`Exporter.lua:189-320`; `HUD.lua:627-770`).
- **액션 제어는 현재 별도 계약이 없다**: Exporter는 read-only이며 액션 명령 envelope/ACK/refusal 경로가 없다. 액션은 BalatroBot JSON-RPC로 나간다.

#### 2.2.3 최소 BalatroBot RPC 메서드 (실사용 16개)

`BalatroBotRPCClient` (`balatrobot_adapter.py:1356-1470`) + `ActionTranslator.translate` (`:4918-5146`) + restart/health 경로 기준.

| Method | Params | 호출 근거 |
|---|---|---|
| `health` | `{}` | `balatrobot_adapter.py:1356-1362`; `run_balatrobot_agent.py:3274-3280` |
| `gamestate` | `{}` | `balatrobot_adapter.py:1364-1365`; `run_balatrobot_agent.py:4806,6158,8030,8529` |
| `start` | `{deck, stake, seed?}` | `balatrobot_adapter.py:1367-1377`; `run_balatrobot_agent.py:2421` |
| `menu` | `{}` | `balatrobot_adapter.py:1469-1470`; `run_balatrobot_agent.py:2299` |
| `select` | `{}` | `balatrobot_adapter.py:1379-1380,4938` |
| `skip` | `{}` | `:1382-1383,4942` |
| `play` | `{cards:[int]}` | `:1385-1387,4948` |
| `discard` | `{cards:[int]}` | `:1389-1391,4948` |
| `cash_out` | `{}` | `:1393-1394,4944` |
| `buy` | `{card|voucher|pack}` | `:1396-1418,4954-5005` |
| `reroll` | `{}` | `:1420-1421,5007` |
| `next_round` | `{}` | `:1423-1424,5009` |
| `sell` | `{joker|consumable}` | `:1426-1437,5067-5076` |
| `use` | `{consumable, cards?}` | `:1439-1445,4988-4992,5126` |
| `pack` | `{card?, skip?, targets?}` | `:1447-1461,5054-5064` |
| `rearrange` | `{jokers:[int]}` 등 | `:1463-1467,5146`; `run_balatrobot_agent.py:7666,7880-7884` |

- 액션 전송 단일 경로: `client.call(cmd.method, cmd.params)` (`scripts/run_balatrobot_agent.py:7880-7884`).
- `RerollBoss`는 BalatroBot RPC 미지원으로 번역 단계에서 차단된다 (`balatrobot_adapter.py:4925-4927,4934`; 정책 쪽 제약도 동일 계열).
- 재시작/초기화는 `client.menu()` (`:2299`) / `client.start(...)` (`:2421`), 시작 시 `health` (`:3274-3280`)가 필수다.
- `ActionTranslator`는 canonical action 16종 전부를 커버한다: `SelectBlind, SkipBlind, CashOut, PlayHand, Discard, BuyCard, BuyAndUse, RedeemVoucher, OpenBooster, Reroll, NextRound, PickPackCard, SkipPack, SellCard, UseConsumable, SwapJokers*` (`balatrobot_adapter.py:4918-5146`).
- 레거시 `mods/balatro_fsd_bridge/BalatroFSD.lua:436-463`는 이 중 6개(`SelectBlind`, `PlayHand`, `Discard`, `CashOut`, `NextRound`, `Reroll`)만 구현하므로 **그대로는 Action Dispatcher로 부족**하다.

#### 2.2.4 미사용 레거시/대형 코드 정량화

| 대상 | 정적 규모 | 라이브 사용 여부 | 근거 |
|---|---:|---|---|
| `mods/balatro_fsd_bridge/BalatroFSD.lua` + json | 472줄 / 18,819B + 13줄 / 400B | **실행 경로 미사용**. 참조는 docs/README/tests/reports/AGENTS.md에 한정, 설치 스크립트 없음 | `mods/balatro_fsd_bridge/BalatroFSD.lua:1-472`; `scripts/win11/install.ps1:729-730`; `tests/unit/test_lua_schema_parity.py:8`; `tests/unit/test_zero_drop_sensitivity.py:1071` |
| Exporter Lua | 5,224줄 / 174,575B | 활성(상태 export/훅) | `mods/BalatroFSD_Exporter/BalatroFSD_Exporter.lua` |
| HUD Lua | 5,771줄 / 206,814B | 활성(HUD/오버레이/런처/버스) | `mods/BalatroFSD_HUD/BalatroFSD_HUD.lua` |
| `balatrobot_adapter.py` 전체 | 5,220줄 / 210,217B | 혼합: RPC/상태/액션 | `src/balatro_fsd/bridge/balatrobot_adapter.py` |
| — `StateTranslator` | 2,145줄 = **41.1%** | `state_source=balatrobot`/fallback 전용. exporter-only+fallback OFF면 제거 가능 | `balatrobot_adapter.py:2242-4386` |
| — gamestate helper 구간 | 약 760줄 | RPC gamestate/fallback 전용(일부 공용) | `balatrobot_adapter.py:1482-2241` |
| — `ActionTranslator` | 797줄 = **15.3%** | **두 상태 소스 모두 액션 실행에 필수(BalatroBot 유지 시)** | `balatrobot_adapter.py:4424-5220` |
| — RPC client/errors | 442줄 | 액션/health/restart 필수 | `balatrobot_adapter.py:1040-1481` |
| `run_balatrobot_agent.py` | 8,795줄 / 375,551B | 활성 entry/loop이나 HUD/로깅/PIMC/RPC 등 다수 기능 포함 | `scripts/run_balatrobot_agent.py` |
| `review/postgame_review.py` | 11,235줄 | live 기본 경로 밖; `--live-pimc` lazy import로 유입 가능 | `src/balatro_fsd/strategy/live_pimc.py:160` |
| `training/{metrics,rollout_buffer,token_online}.py` | 536 + 1,470 + 28 = 2,034줄 | `rl_policy.py:74` facade 때문에 live import에 불필요 유입 | `src/balatro_fsd/strategy/rl_policy.py:74`; `src/balatro_fsd/training/token_online.py:12-28` |

- 레거시 Lua bridge 비율: 472 / 11,467 ≈ **4.1%** (Lua 전체 기준). 전체 모드 파일(11,506줄) 기준 4.0%.
- 동적 실행 커버리지(deceased ratios)는 측정하지 않았으며, 위 비율은 **정적 라인 비율**이다.

### 2.3 Standalone 경량 패키지 경계 제안

#### 2.3.1 포함/제외 경계

| 구분 | 포함/제외 대상 | 규모/근거 |
|---|---|---|
| **유지 — Lua live mod** | `mods/BalatroFSD_Exporter` (Lua 5,224 + JSON 13 = 5,237줄 / 175,045B), `mods/BalatroFSD_HUD` (5,771 + 13 = 5,784줄 / 207,355B) | 합계 11,021줄 / 382,400B. HUD auto-sync/repo launcher 부분은 standalone에서 옵션화/트림 필요 |
| **유지 — Python live bridge core** | `protocol.py` 90, `phase_state_machine.py` 720, `action_barrier.py` 1,165, `companion_stream.py` 1,290, `connection_state_machine.py` 395, `live_state_source.py` 1,499, `player_view_adapter.py` 1,890, `player_view_centers.py` 612, `live/agent_fsm.py` 643, `schema.py` 154, `card_targets.py` 380, `util/json_safe.py` 111, `strategy/physics_formulas.py` 204 | 합계 **9,153줄 / 335,105B**. `util/atomic_io.py` 116줄 추가 가능 |
| **유지 — 정책/모델 런타임** | `strategy/rl_policy.py` 1,579, `combat_physics.py` 1,881, `joker_reorder.py` 160, `mask_math.py` 124, `base.py` 38; `training/vocab.py` 363, `obs_versions.py` 373, `checkpoint.py` 2,825, `encoder.py` 662, `token_encoder.py` 1,641, `token_model.py` 3,411, `policy_math.py` 2,561 | 중복 제외 **15,618줄** (선택적 `live_pimc.py` 886 + `native_pool.py` 380 별도). Python + PyTorch/NumPy + `.pt` 체크포인트 + `_native.pyd` 필요 |
| **신규 제안** | `action_dispatcher.py`(약 300줄 추정): canonical action→Lua/로컬 액션 envelope + gate; `live_runner.py`(약 1,500–2,000줄 추정): 현 8,795줄 agent의 핵심 루프/추론/HUD state만 발췌 | 신규 코드이므로 미구현·미검증 |
| **제외 — 유저 패키지** | `mods/balatro_fsd_bridge`(485줄/19,219B), `vendor/jackdaw-balatro` 소스/tests/docs/examples, `crates/*` 빌드 소스, Python `jackdaw/`, `jackdaw-bot/env/py`, 학습/평가/리뷰/검증 scripts/tests/fixtures, `StateTranslator` 2,145줄( fallback OFF 시), `balatrobot` 서버/모드(Step 3 완료 후) | A 의존성은 repo/worktree에 그대로 보존. 유저 패키지에는 컴파일 산출 `_native.pyd`와 체크포인트/ONNX 자산만 포함 |
| **경계 정리 필요** | `bridge/__init__.py:3-21` eager import, `player_view_adapter.py:18-22` 3 helper, `rl_policy.py:17-20,74` adapter/token_online import | 공용 심볼을 `bridge/public_rules.py` 등으로 승격 후 import graph 단절 |

> 라인 예산 주의: 위 표의 “합계 20,174줄(Lua 11,021 + bridge core 9,153)”는 **모델/정책 런타임을 제외한** bridge+mod 경계다. 정책/모델 런타임 15,618줄을 더하면 약 35.8k줄(+신규 runner/dispatcher 추정 1.8–2.3k줄)이 전체 standalone Python/Lua 코드 규모가 된다(중복 없는 산술; `[추론]` 배포 번들 구성에 따라 일부 util 생략).

#### 2.3.2 인터페이스 계약 (보존해야 할 경계)

1. **State 계약**:
   - `jackdaw.player_view/1` 필드/의미와 `fsd_meta` whitelist(39 key)는 A의 Sim-to-Live/궤적 환원 계약이므로 변경 금지 (`player_view_adapter.py:57-85,193-240`; `Exporter.lua:3748-3789`).
   - 상태 우선순위: loopback TCP NDJSON → atomic `fsd_player_view.json` freshness → (Standalone에서는 생략 가능) BalatroBot RPC fallback.
   - `fsd_meta`: `phase_ready`, `anim_idle`, `state_epoch`, `state_fingerprint`, `board_fingerprint`, `ui_fingerprint`, `frame_id`, `pacing_mode_override`, `terminal_state`, `overlay_open`, `settings_paused` 등 (`player_view_adapter.py:193-240`; `Exporter.lua:3491-3552`).
2. **Action Dispatcher 계약(신규 필요)**:
   - 입력: canonical `(snapshot, mask, action)` + phase guard; `ActionTranslator`의 검증 로직(`balatrobot_adapter.py:4424-4427,4903-4918,4918-5146`)과 동일한 mask/phase gate 유지.
   - 출력: 기존 duplex envelope family(`type`, `seq`, `frame_id`, `board_fingerprint`, `ui_fingerprint`, `payload`; `companion_stream.py:174-271`)에 **새 versioned action command/ack/refusal 타입**을 추가하는 방식 제안. 현재는 `hud_state`/`confirm_ack`/`update_status`/`hud_control`만 존재 (`Exporter.lua:4392-4505`; `companion_stream.py:650-782`).
   - 16 RPC method에 해당하는 액션 의미를 Lua 직접 실행(`G.FUNCS`/게임 API)로 구현하거나, 최소한 BalatroBot 서버를 외부 전제조건으로 유지하는 두 옵션 중 선택. **Exporter는 read-only이므로 옵션 B(완전 제거)는 신규 Lua Action Dispatcher 구현이 필수**.
   - 오류/재시도 계약: transport/protocol/RPC 오류 구분, transient UI 오류 제한 재시도, circuit breaker 유지 (`balatrobot_adapter.py:1045-1082,2005-2153`; `action_barrier.py:953-991`; `run_balatrobot_agent.py:7885-7905`).
3. **Action Barrier 계약**:
   - FSM `IDLE_READY → DISPATCHING → AWAITING_COMMIT → AWAITING_SETTLE → IDLE_READY`, timeout 시 `RECOVERING` (`action_barrier.py:1-17,57-64`).
   - 일반 액션 debounce **0.0s**, blind 경계(`SelectBlind`/`SkipBlind`)만 60ms/최대 80ms, pre-dispatch hold 최대 1.5s, 동일 epoch/phase/blind refusal 3회 circuit breaker + 0.15s backoff (`action_barrier.py:36-53,703-713,953-991`).
   - `LiveStateSource`가 barrier 소유·in-flight 추적·timeout bounded RPC resync (`live_state_source.py:686,753-790,1330-1475`); agent dispatch gate (`run_balatrobot_agent.py:4625-4631,7301-7311`).
   - **Standalone에서도 이 FSM/debounce/거부 카운터를 동일하게 적용**해야 0ms 카지노 템포/refused 0 회귀를 막을 수 있다.

---

## 3. Python/런타임 추론 경량화 가능성

### 3.1 현재 라이브 추론 호출 체인

1. `scripts/run_balatrobot_agent.py:8777-8795` → `run_agent()` → `_run_agent_locked` (`:3094,3258`).
2. `BalatroBotRPCClient` 생성 및 health check (`:3263-3280`), exporter면 LiveStateSource 초기화 (`:4611-4623`).
3. `TokenTransformerPolicy` lazy import (`:3293-3301`) → `src/balatro_fsd/strategy/rl_policy.py:15-20,49-74` import.
4. `load_token_checkpoint` → `torch.load(..., weights_only=True)` (`checkpoint.py:1592`), config 검증/모델 생성/state_dict load (`:1662-1685,1799,1924,1980-1982`), bf16 autocast OFF (`rl_policy.py:532-534`).
5. 상태 fetch: Exporter TCP/atomic → `PlayerViewAdapter.translate` (`live_state_source.py:937-1065,1099-1166`; `player_view_adapter.py:1292-1315`), 또는 BalatroBot `gamestate` → `StateTranslator.translate` (`live_state_source.py:1067-1097`; `balatrobot_adapter.py:2242-2268`).
6. 물리/전처리: `compute_physics_probe_py`, `encode_hybrid_obs_and_mask`, `encode_entity_tokens`, `_physics_summary_tensor` (`scripts/run_balatrobot_agent.py:6779`; `rl_policy.py:862-910`; `training/encoder.py:160-210`; `training/token_encoder.py:1397-1640`).
7. `torch.no_grad()`: `torch.tensor`로 B=1 입력 → `self.model(...)` (`rl_policy.py:937-1015`) → pointer type/entity logits, pointer card target(5-step argmax), subset logits, value/p_win outputs → action 선택 (`rl_policy.py:1060-1084`).
8. `ActionTranslator.translate` → `client.call` (`scripts/run_balatrobot_agent.py:3021,3043,7621-7645,7858-7884`).

### 3.2 런타임 의존성 매트릭스

| 의존성 | 필수 여부(현재 live) | 근거 / 비고 |
|---|---|---|
| **torch** | **필수** | `strategy/rl_policy.py:15` top-level import; `training/token_model.py:8-10`; `training/policy_math.py:9-11`; `training/checkpoint.py:20-22`; `checkpoint.py:1592` torch.load; 모델 forward/softmax |
| **numpy** | **필수** | `training/policy_math.py:10`; `training/checkpoint.py:20`; `training/metrics.py:14`; `training/rollout_buffer.py:14` (facade로 유입) |
| **stdlib** | 필수(경량) | `bridge/balatrobot_adapter.py:20-28` (`http.client`/`socket`/JSON), `companion_stream.py:16-28`, `live_state_source.py:19-25`, `live_log_rotator.py:37-46` |
| **balatrobot Python package** | **불필요(에이전트)** | repo 내 `import balatrobot` 0건. `scripts/win11/start_balatrobot_server.ps1:68-80`에서 외부 서버 프로세스로만 실행 |
| **`_native`** | **사실상 필수** | `joker_reorder_json` (`joker_reorder.py:64-88`), `estimate_boss_impact_json` fallback (`rl_policy.py:120-126`), `physics_summary_version` probe (`token_model.py:89-115`; v2에서 버전 불일치 시 hard RuntimeError), `AnytimePimcSession`/`NativeClosedLoopPool` overlap PIMC (`run_balatrobot_agent.py:1566-1592,3371-3392`; `overlap_scheduler.py:985-1000`; `live_pimc.py:260-288`). Python fallback이 있지만 Windows 기본 overlap/native 경로는 없으면 비활성화 |
| **`_native.pyd` export 목록** | 참고 | `crates/balatro-py/src/lib.rs:55-73` (AnytimePimcSession, NativeHybridVecEnv, NativeEvalArena, NativeClosedLoopPool, encode_*_json, estimate_boss_impact_json, joker_reorder_json, physics_summary_json/version 등) |
| ONNX Runtime/TensorRT | 현재 **없음** | `rg -i onnx` 0건; export 스크립트 0건 |
| 체크포인트 `.pt` | 필수 | EMA 우선, online fallback (`rl_policy.py:519-534`; `checkpoint.py:1662-1685`) |

### 3.3 PyTorch 제거(ONNX Runtime/Rust 추론) 장애물 목록

| # | 장애물 | 현재 코드 근거 | ONNX export | Rust inference | 비고/리스크 |
|---|---|---|---|---|---|
| 1 | 체크포인트 `.pt`/EMA/config 검증 | `checkpoint.py:1592,1662-1685,1799,1924,1980-1982`; `rl_policy.py:519-606` | export-time 1회 변환 필요(런타임은 불요) | `.pt` 파서/변환 포맷 필요 | config flag ~45~60개 (`token_model.py:3133-3292`) manifest 고정 필수 |
| 2 | 4L Pre-LN MHA/LayerNorm/GELU + padding/context mask | `token_model.py:734-746,1558-1571,1846-1890` | 보통~어려움: bool mask/2D mask/layer tap loop를 explicit graph로 rewrite | 어려움: fp32 parity 검증 대규모 | `src_key_padding_mask` canonicalization/fp32 mask 재현 |
| 3 | 고정 batch bucket / 동적 shape | `token_model.py:46-76` (`FIXED_BUCKETS`); `:2244,2280,2447,2507,2803` | live B=1/seq49/subset M=256 고정 export로 완화 가능 | 쉬움~보통 | MPS bucket 전용 분기 제거/정적 래퍼 |
| 4 | Pointer card 5-step autoregressive + bitwise/scatter/index_copy/nonzero | `token_model.py:2028-2079,2124-2208,2400-2627` (`torch.nonzero` `:2502`, loop `:2565-2610`, `index_copy_` `:2622-2626`); live 호출 `rl_policy.py:1060-1084` | **어려움**: 5-step unroll + dynamic nonzero 제거 rewrite | **보통~어려움** | 최고 난이도; deterministic argmax-only로 범위 축소 필요 |
| 5 | pointer entity/type heads + split phase + physics skip MLP | `token_model.py:908-983,1955-2027,2788-2855`; `PhysicsSkipResidualMLP:479-518` | 쉬움~보통 | 쉬움~보통 | phase `global_feats[:,1]>0.5` 분기, FiLM context |
| 6 | SubsetScorerHead (Play/Discard 256 subset) | `token_model.py:261-476`; `rl_policy.py:444-477` | 보통: fixed M=256, bit mask/bmm/masked_fill export | 보통 | `precompute_static_phys`는 live 미호출; forward 내부 계산 확인 |
| 7 | v41/v42 readout (4-level mean/max, replace/balance_gate, context fuse, post queries) | `token_model.py:1330-1398,1605-1692,1906-1940` | 보통 | 보통~어려움 | 체크포인트별 `v42_readout_mode` specialize 필요 |
| 8 | HL-Gauss value/dual critic/p_win_calib/aux heads | `token_model.py:1089-1144,1401-1408,2945-3061`; live `privileged=None` (`rl_policy.py:948-951`) | 쉬움~보통(private critic prune 가능) | 쉬움~보통 | live 공개 추론은 public value만 사용 |
| 9 | Sampling/Gumbel/multinomial vs argmax | `policy_math.py:176-195`; live baseline argmax `rl_policy.py:978-1014,1060-1084`; `sample_pointer_policy` `policy_math.py:198-594` | argmax-only 쉬움; stochastic는 그래프 복잡 | argmax 쉬움; native rollout 이미 Rust에 존재 | 일반 유저 기본은 deterministic argmax |
| 10 | fp32 정밀도 계약 | `rl_policy.py:532-534` bf16 OFF; `policy_math.py:883-898` `.float()`; `token_model.py:2376,2568,3010-3023` | fp32 ONNX graph 고정, fp16 금지 | f32/parity 벤치 필요 | softmax/HL-Gauss/LayerNorm 누적순서까지 검증 |
| 11 | Python 전처리(tokenizer/subset/physics) | `training/encoder.py:160-210`; `training/token_encoder.py:1397-1640`; `strategy/combat_physics.py:550,755,1125,1585,1721`; `rl_policy.py:862-910` | 모델만 ONNX로 해도 Python/numpy는 유지 | Rust로 이전 가능하나 Rust core/JSON parity 필요 | Rust JSON API 이미 존재 (`crates/balatro-py/src/json_api.rs:133-225`; `lib.rs:64-68`) |
| 12 | `_native`/Windows preflight·bootstrap torch 고정 | `scripts/win11/preflight_win11.py:48-56,646-665`; `bootstrap_win11.py:1036-1054,1104-1123` | Standalone 프로필 별도 필요 | 동일 | preflight가 torch/numpy 미설치를 blocking fail 처리 |
| 13 | 장치/가속 | `run_balatrobot_agent.py:1255-1270` (MPS fallback env `rl_policy.py:13`) | ONNX CPU/CUDA EP; MPS 미지원 | CPU 쉬움/CUDA 어려움 | 일반 Windows 사용자 CPU/CUDA 기준이면 MPS 손실 영향 낮음 |
| 14 | Rust 신경망 런타임 부재 | `crates/balatro-py/src/lib.rs:55-73`에 transformer forward export 없음; Cargo에 onnx/candle/ort 없음 | — | **최상위 난이도(신규 구현)** | 장기 과제; 먼저 `_native` tokenizer/필요 JSON 함수 채택으로 Python 표면 축소 가능 |

### 3.4 단기(토치 유지) 경량화 기회

1. **`token_online` facade 제거(저위험)**: `rl_policy.py:74`를 `training.policy_math:788`의 `slice_token_inputs_for_model` 직접 import로 변경하면 `token_online.py:12-28`이 star-import하는 `metrics.py`(536줄)+`rollout_buffer.py`(1,470줄) 로드가 사라진다.
2. **`bridge/__init__.py` lazy화 + 공용 helper 승격**: `player_view_adapter.py:18-22`의 3 함수와 `rl_policy.py:17-20`의 2 guard를 `bridge/public_rules.py`로 이동하면 exporter-only 경로에서 `balatrobot_adapter.py` 5,220줄 eager import를 끊을 수 있다.
3. **선택 기능 제외**: `--live-pimc`(Python torch controller)는 기본 OFF. 일반 유저 기본 번들은 exporter+native overlap(PIMC)만 유지하고 `live_pimc.py` 886줄 + `native_pool.py` 380줄 + lazy `review/postgame_review.py` 11,235줄 유입을 제거 가능. 단 native overlap을 쓰려면 `_native.pyd`가 필요하다.
4. **torch lazy/optional import**: `rl_policy.py:15` top-level `import torch`를 `TokenTransformerPolicy.__init__` 내부로 이동하면 `--dump-gamestate`, receiver/진단 CLI는 torch 없이 동작. 추론 자체는 여전히 torch 필요.
5. **CPU-only torch 고정 옵션**: Windows bootstrap은 GPU 감지 시 CUDA wheel을 설치한다 (`bootstrap_win11.py:872-890,1036-1064`). 일반 사용자에게 CUDA가 불필요하면 CPU wheel 고정으로 설치 용량/실패 표면을 줄일 수 있다(단 latency 재측정 필요).
6. **native tokenizer/physics JSON 채택**: `_native.encode_entity_tokens_json`/`physics_summary_json`이 이미 존재하므로(`crates/balatro-py/src/json_api.rs:133-225`) Python 전처리 의존을 줄일 수 있으나 JSON 직렬화 비용/bit-exact parity 검증 필요.
7. **중기 ONNX**: 체크포인트별 B=1/seq49/subset256 정적 그래프로 export. pointer card 5-step `nonzero`/bitwise/loop와 Transformer mask/tap 재작성 필요.
8. **장기 Rust inference**: 기존 Rust core에 토크나이저/물리/서브셋 기능이 있어 자연스럽지만 Transformer+head 신규 구현 및 fp32 parity 검증이 대규모(`[추론]` 15–30d+).

---

## 4. 안정성 불변식·기존 계획 교차 확인

### 4.1 기존 문서 라벨과 Standalone 단계 라벨 충돌

- `docs/experiment-plan.md:53-57`, `docs/EXPERIMENT_LOG.md:590-595`, `docs/architecture.md:74`의 `Step 0~4`는 **RL 학습 로드맵**(토큰 파이프라인→PPO→teacher→아키텍처)이며 Standalone 패키징 단계가 아니다. `Step 2-1`도 Rust PGO 통합 단계다 (`docs/BACKLOG.md:66`; `MASTER_PLAN.md:261`).
- `docs/WINDOWS11_BALATROBOT_ADAPTER.md:492-549`의 1~4단계는 실게임 연결 검증 절차다.
- Standalone/decoupling 관련 문서 용어는 `docs/BACKLOG.md:96-98`의 Phase 4/Wave 4(원클릭 배포·패키징 미완료 체크박스)와 `MASTER_PLAN.md:251-254`의 “확정 방향”뿐이다.
- 따라서 이 문서의 “Step 2→3→4”는 **제안용 가칭**이며, 문서에 기존 `Step` 라벨과 혼동하지 않도록 “S2/S3/S4”로 표기한다.

### 4.2 청구/게이트 코드 vs 문서 상태

| 항목 | 판정 | 근거 |
|---|---|---|
| Exporter overhead `0.38ms` | **NOT FOUND** | 저장소 전체 검색 0건(`docs`, `scripts`, `src`, `mods`, `tests`, artifacts 등). 관련 문서는 `min_push_interval_s=0.25`, urgent 0.1s, 256KB cap만 기술 (`docs/PHASE4_LUA_COMPANION_EXPORTER.md:86-94`). 릴리스 전 실측 필요 |
| `0ms casino tempo` | **설계/코드 상수, end-to-end 실측 아님** | `action_barrier.py:39-53,703-713` (normal debounce 0.0, blind 60–80ms). 관련 테스트 `tests/unit/test_action_barrier_fsm.py:641-769`; 문서 `docs/archive/plans/LIVE_RUN_SIGNALS_DESIGN.md:14,328`. Exporter push throttle 0.25s/urgent 0.1s와 구분 |
| `refused_actions == 0` | **SLA 목표/테스트 지표** | Eval SLA `scripts/eval_token_transformer.py:229-267`; `promotion_gate.py:570-635`; 런타임 거부는 barrier circuit breaker(`action_barrier.py:953-991`)와 로그로 처리. 정적으로 0 보장되지 않음 |
| `softlocks == 0` | **eval/promotion gate 목표** | `eval_token_transformer.py:229-267,633-636`; `promotion_gate.py:580-581`; `MASTER_PLAN.md:35,140` |
| Action-Barrier | **구현/배선 확인** | `action_barrier.py:1-18,57-65,616-651,799-991,1046-1165`; `live_state_source.py:686,753-790,1458-1475`; `run_balatrobot_agent.py:4625-4631,7301-7311`; `tests/unit/test_action_barrier_fsm.py:104-991` |
| State source fallback | **구현 확인** | Exporter 우선/failure fallback `live_state_source.py:1195-1257`; ETF/TTL/cache replay 가드 `:1330-1373`; 기본 ON (`run_balatrobot_agent.py:1017-1019`). `--no-exporter-fallback-balatrobot`로 fail-closed 가능 |
| Connection health FSM | **구현 확인** | `src/balatro_fsd/bridge/connection_state_machine.py:1-32,42-88,212-232,280-381`; 테스트 `tests/test_connection_state_machine.py` |
| Launcher lock/중복 프로세스 방지 | **구현 확인** | `sync_and_launch_live.ps1:12-14,599-921,962-1036`; agent `run_balatrobot_agent.py:1993-2115,3229-3243`; 테스트 `tests/unit/test_win11_launcher_lock_health.py` |
| Schema/zero-drop parity | **구현/테스트 확인** | canonical `SCHEMA_VERSION="1.0.0"` 3자: `crates/balatro-core/src/schema.rs:8`; `src/balatro_fsd/schema.py:9`; `mods/balatro_fsd_bridge/BalatroFSD.lua:9`; PlayerView `jackdaw.player_view/1`은 별도 2계층 계약 (`PlayerViewAdapter`/Exporter/`player_view.rs:33,373`). parity 테스트 `tests/unit/test_lua_schema_parity.py`, `test_schema_fixtures.py`, `test_live_player_view_zero_drop.py` |
| Windows release 실기 검증 | **문서상 미완료** | `docs/RELEASE.md:253-271`에 Windows runner 미실행 명시; release-native는 native extension/SHA만 게시하고 모드 번들 없음 (`docs/RELEASE.md:225-226`; `.github/workflows/release-native.yml`) |
| Preflight obs_version | **기본값 드리프트** | `scripts/win11/preflight_win11.py:44,115,574-610`은 기본 `v9_all_deck` 고정 → v10/v11 체크포인트는 manifest/CLI 미지정 시 mismatch 위험 |
| `auto_restart` 문서/코드 | **불일치** | `docs/WINDOWS11_BALATROBOT_ADAPTER.md:234-236` vs `setup_zero_shell.py:76,423-427` |
| `verify_sim2sim_diff` 상태 | **문서 불일치** | `MASTER_PLAN.md:259` 대기 vs `docs/PHASE4_LUA_COMPANION_EXPORTER.md:263-290` 동작 기술 vs `docs/BACKLOG.md:67` 미완료 |
| BalatroBot manifest version | **사소한 불일치** | vendored `balatrobot.json:18`은 1.5.1 표기, pinned commit/PyPI는 v1.5.2 (`install.ps1:48-51`; `preflight_win11.py:48-56,994-1047`). commit marker가 authority |

### 4.3 하드 제약 (깨면 안 되는 것)

- Vendor bytes immutable (`vendor/jackdaw-balatro/UPSTREAM.md:7-17`); Rust `panic="unwind"` 유지 (`Cargo.toml`).
- Training/eval/replay/dev CLI·fixtures·schema·`_native.abi3.so` 경로 보존; 학습 중 `_native.abi3.so` 재빌드/교체 금지.
- Public-State-Only / fp32 / no-heuristic; inference `privileged=None` (`rl_policy.py:948-951`; `MASTER_PLAN.md:24-30`).
- ActionBarrier 일반 액션 0ms debounce/blind ≤80ms 및 refusal breaker 회귀 금지.
- schema 1.0.0 3자 parity + PlayerView format 계약 유지.
- Windows 설치/업데이트 실패 시 기존 검증 파일 보존, `restart_required` 규칙 유지 (`docs/WINDOWS11_BALATROBOT_ADAPTER.md:285-300`; `docs/RELEASE.md:198-251`).
- Sealed holdout seed prefix 접근 금지 (`README.md:19`; `MASTER_PLAN.md:36-38`).

---

## 5. 단계별 디커플링 실행 계획 (제안: S2 → S3 → S4)

> 아래 S2/S3/S4는 제안용 라벨이며 기존 RL `Step 0~4`와 충돌하지 않도록 `S` 접두를 사용한다. 현재 코드가 기준선이며, 아래 “검증”은 향후 별도 실행 사이클에서 수행할 게이트다(본 감사에서는 실행하지 않음).

### S2 — 패키지 경계·SMODS/Lovely 격리·dead-weight trim (legacy 동작 100% 보존)

**선행 조건**
1. 기준선 고정: current commit, 사용 중 체크포인트/EMA, `_native` SHA, `mods` 파일 SHA, `artifacts/live_logs` 기준 telemetry(Exporter/Agent version, `state_source`, latency, refused/fallback) 기록.
2. Legacy 경로(`sync_and_launch_live.ps1`, `start_balatrobot_agent.ps1`, `start_balatrobot_server.ps1`, JSON manifests)는 **삭제하지 않고 그대로 유지**.
3. 새 import/패키지 경로는 기본 OFF, legacy 기본값 유지.

**작업 순서**
1. `src/balatro_fsd/bridge/public_rules.py`(가칭)로 공용 심볼 승격:
   - `balatrobot_adapter.py`에서 `REROLL_BOSS_RPC_SUPPORTED`, `can_reroll_boss_public`, `pack_skip_legal`, `SHOP_REROLL_CAP`, `apply_shop_reroll_guard` 등 exporter/policy가 필요로 하는 순수 규칙을 분리.
   - `player_view_adapter.py:18-22`, `rl_policy.py:17-20` import를 새 모듈로 전환.
2. `bridge/__init__.py:3-21` eager re-export를 lazy import로 바꿔 exporter-only import graph에서 `balatrobot_adapter.py` 5,220줄 자동 로드를 차단.
3. `rl_policy.py:74`의 `token_online` facade import를 `policy_math.py:788` 직접 import로 변경 → `metrics.py`+`rollout_buffer.py` 2,006줄 유입 제거.
4. SMODS/Lovely 이중 트랙 준비:
   - 순수 Lovely 경로를 목표로 `lovely.toml`(manifest + patch) 초안 작성(현재 없음). Lovely v0.10.0 TOML 스키마/vanilla `main.lua` anchor는 Windows 실기에서 검증.
   - `SMODS.current_mod.path` 대체: `_mod_dir`/fallback_path를 Lovely bootstrap이 명시 설정. `SMODS_BOOSTER_OPENED`는 optional로 둠.
   - 같은 폴더에 `lovely.toml`과 JSON을 동시 배포하지 않는 **단일 로더 채널** 원칙 확정. SMODS 사용자용 변형은 기존 JSON 유지 가능.
   - Exporter 전역 누출 7개(`local` 누락)와 HUD F5–F10 키 소비/충돌 정책은 별도 안전 패치로 검토(단, 기존 단축키 동작을 바꾸는 변경은 명시적 동의/테스트 필요).
5. Standalone 배포 manifest/preflight 프로필 초안:
   - 포함: Exporter/HUD(옵션 trim), bridge core, 정책 런타임, 체크포인트, `_native.pyd`(또는 Step 4 대체 자산).
   - 제외: legacy `mods/balatro_fsd_bridge`, vendor/crates 소스, 개발/학습/평가/리뷰 스크립트/fixtures.
   - `install.ps1`/`preflight_win11.py`가 standalone에 대해 SMODS/Lovely 선택, BalatroBot 선택을 지원하도록 프로필 분기(기존 dev 프로필 값 불변).
   - HUD `fsd_hud_config.json`을 모드 폴더 업데이트 시 보존하도록 설치 로직 점검(현재 `install.ps1:704`+`setup_zero_shell.py:346-350` 위험).
6. HUD launcher/repo coupling 정리: `maybe_launch_auto_sync`/`launch_agent`의 repo·PS 스크립트·`--wait-for-server` 의존(`HUD.lua:2562-2730`; `setup_zero_shell.py:255-320`)을 standalone 설정에서 비활성/대체 가능하도록 flag화.

**검증 게이트(향후 실행)**
- CPU-only 단위 테스트: `test_lua_companion_exporter`, `test_lua_tcp_bus_and_hud_fsm`, `test_live_state_source`, `test_action_barrier_fsm`, `test_live_pipe_e2e`, `test_live_run_lifecycle_signals`, `test_connection_state_machine`, `test_sim2sim_diff`, `test_lua_schema_parity`, `test_live_player_view_zero_drop`, `test_policy_math_fp32`.
- `bridge/__init__`/`player_view_adapter` import graph 검증: exporter-only에서 `StateTranslator`/provider adapter 심볼이 로드되지 않음(정적 assert). `rl_policy` import 시 `rollout_buffer`/`metrics` 미로드 assert.
- `WITHOUT_SMODS` Windows 실기 스모크: `lovely.toml` 로드 → Exporter `E.install_hooks()` 성공, TCP/atomic 상태 유효, HUD 렌더/키 동작.
- SMODS 설치 환경 공존 스모크: JSON-only 변형으로 중복 로드 없음, F5–F10/Space/훅 체인 정상.
- 성능/안정성: exporter tick latency를 신규 측정해 기준치 확정(기존 `0.38ms` 미검증 명시), `refused=0`, `softlocks=0`, ActionBarrier debounce 테스트 통과.

**롤백**: runner/import 리팩터링 커밋 단위 revert로 legacy eager import/SMODS JSON 경로 복원. 신규 `lovely.toml` 경로는 opt-in flag로만 활성화해 legacy 영향 0.

**리스크**: `bridge.__init__` re-export에 의존하는 테스트/스크립트 있으면 깨짐; lazy import로 circular import 가능; Lovely anchor/스키마 미검증; SMODS 사용자 환경에서 JSON/Lovely 중복 로드; Exporter hook 설치 타이밍.

### S3 — 최소 Action Dispatcher 전환(BalatroBot 제거 선택지, dev 백엔드 유지)

**선행 조건**
- S2 PASS 및 import graph/패키지 경계 확정.
- 백엔드 플래그 추가: `--action-backend balatrobot|lua`(또는 `--control-backend`), 기본값은 legacy `balatrobot`; Standalone 프로필에서만 `lua`.
- 액션 의미론/마스크 계약 동결: canonical action → phase/action mask/forced selection/refusal 처리.

**작업 순서**
1. **신규 Action Dispatcher 인터페이스**:
   - Versioned duplex action command envelope 추가: `type: action_command`, `seq`, `frame_id`, `state_epoch`, `action`, `params`, `expected_state_fingerprint`; 응답 `action_ack`/`action_refusal`/`action_result`. 기존 `companion_stream.py:174-271` envelope 규칙을 확장하되 state/HUD 메시지와 분리.
   - Dispatcher는 Python 측 mask/phase 검증(`ActionTranslator` 검증 로직 이관 또는 공유)과 `ActionBarrierFSM`을 통과한 명령만 전송. Exporter/HUD/Lua 또는 별도 최소 Lua action 모듈은 `G.FUNCS`/게임 API로 실행.
   - 16 RPC method에 해당하는 액션과 `menu`/`start` 재시작을 모두 커버. `RerollBoss` 정책 제약(현재 미지원 경고/차단)을 동일하게 유지하거나 새 경로에서 명시 지원.
2. **Python agent 분리**:
   - `run_balatrobot_agent.py` 8,795줄에서 Standalone용 `live_runner.py`(가칭 1,500–2,000줄 추정) 추출: startup/state fetch/policy decide/barrier/dispatch/HUD state/lifecycle. Dev 전용 RPC/restart/health/auto-joker/overlap 옵션은 기존 파일에 잔류.
   - `BalatroBotRPCClient`/`StateTranslator`/HUD `viewed_back` shim/health check를 Standalone 경로에서 제거하거나 지연 로드. `--exporter-fallback-balatrobot`은 Standalone 기본 OFF/fail-closed로 설정 가능하게 함.
   - `balatrobot_adapter.py`의 `ActionTranslator` 797줄은 Standalone에서 새 dispatcher로 대체하고, `StateTranslator` 2,145줄+gamestate helper ~760줄은 dev/legacy fallback 빌드에만 포함.
3. **Lua/Exporter/HUD 최소화**:
   - Exporter는 계속 read-only 상태 export 담당(또는 액션 채널을 별도 최소 모듈로 분리해 read-only 불변식 유지).
   - HUD는 `fsd_hud_state` 표시/승인/control만 유지. `fsd_hud_control` 기반 FSD/HINT 보안 경계(advisor vs autopilot vs fsd) 유지.
   - 현재 HUD `G.FUNCS.setup_run`/`viewed_back` shim(`HUD.lua:5595-5686`)은 BalatroBot 제거 후 불필요해지므로 standalone flag로 제거 검토.
4. **설치/런처/preflight 프로필**:
   - Standalone 프로필에서 BalatroBot 모드/PyPI 서버/port 12346 health 요구 제거.
   - `start_balatrobot_server.ps1`/`--wait-for-server`/BalatroBot preflight 검증은 dev/legacy 프로필에만 유지.
   - HUD 자동 실행이 repo/`sync_and_launch_live.ps1` 대신 standalone `live_runner`를 호출하도록 갱신.

**검증 게이트**
- Canonical action equivalence corpus: recording된 상태(공개 상태만)에서 16 action + restart에 대해 BalatroBot RPC 결과와 새 Lua dispatcher 결과의 post-state/phase/score/mask parity; Animation/commit timeout/refusal/retry/forced selection/보스/팩/소모품 대상 타겟팅 포함.
- `ActionBarrierFSM` 회귀: normal 0ms, blind 60–80ms, same-epoch refusal 3회 breaker, `AWAITING_SETTLE`/recovery, in-flight TTL/RPC resync 제거 후 안전 복구.
- State freshness/race: TCP frame loss, atomic fallback stale, state_epoch/action in-flight 중 새 프레임, game over/overlay/settings/restart.
- Real live smoke (Windows): 1게임 이상 FSD/HINT, refused/illegal action 0, softlock 0, duplicate agent 0, HUD control 승인 정상, `--action-backend balatrobot` rollback 즉시 동작.
- 기존 단위/E2E: `test_action_barrier_fsm`, `test_live_state_source`, `test_live_pipe_e2e`, `test_connection_state_machine`, `test_win11_*`.

**롤백**: `--action-backend balatrobot`로 즉시 기존 경로 복귀(둘 다 배포물에 유지). 새 Lua action envelope는 flag OFF면 미사용.

**리스크**: 레거시 bridge가 6 action만 구현하고 대상 지정/재시작이 없으므로 **신규 구현 범위가 큼**; Lua `G.FUNCS` 직접 호출의 UI 타이밍/애니메이션/선택 상태 차이; refusal/ack race; 보안(loopback 명령 위조) 및 HUD 승인 우회; BalatroBot 제거 후 fallback safety net 상실(대신 freshness/epoch guard 강화 필요).

### S4 — 추론 런타임 경량화(ONNX/Rust) 및 Standalone 최종 릴리스

**선행 조건**
- S2/S3 PASS, Action Dispatcher 안정성/latency 검증.
- 추론 백엔드 플래그: `--inference-backend torch|onnx|rust`(기본 torch 유지; Standalone만 전환).
- 체크포인트별 export manifest(config, obs_version, EMA/online weight, feature/schema version) 확정.

**작업 순서**
1. **저위험 선행**: `token_online` 제거, lazy torch, native tokenizer/physics JSON 채택 검토, CPU-only torch 옵션 제공(S2에서 이미 일부).
2. **ONNX export(중기)**: live B=1/seq49/subset256/v42 readout/pointer argmax 경로를 정적 fp32 graph로 export. 우선 deterministic argmax(현재 baseline)만 지원하고 stochastic 샘플링/PIMC는 dev/Rust 전용으로 분리. pointer card 5-step loop/nonzero/bitwise/scatter/index_copy는 wrapper 재작성 또는 Rust kernel 대체.
3. **Rust inference(장기)**: `_native`에 tokenizer+model forward/session을 확장하거나 ONNX Runtime Rust embedding. `_native.pyd` export/ABI/Windows baseline x86-64 정책 유지 (`docs/RELEASE.md:40-73`).
4. **패키징/preflight**: bootstrap의 pinned torch/numpy 설치를 Standalone 프로필에서 조건부 제거(`bootstrap_win11.py:1036-1054`), preflight torch/numpy blocking을 backend별로 분기(`preflight_win11.py:646-665`). 체크포인트 `.pt`는 dev에 유지하고 Standalone에는 ONNX/변환 자산+manifest+`_native.pyd` 동봉.
5. **릴리스 게이트**: exporter tick latency(신규 실측), inference p95, step_total, 0ms ActionBarrier, refused/softlocks 0, `max_logit_diff`, action/logit/value/p_win fp32 parity, Windows runner 실제 검증(`docs/RELEASE.md:253-271`), release asset SHA256/크기 기록.
6. **문서/기본값 정합화**: `state_source` 기본값, `auto_restart`, preflight obs_version, `verify_sim2sim_diff` 상태, BalatroBot manifest version을 단일 소스로 정리.

**롤백**: `--inference-backend torch` 즉시 복귀; `.pt`/기존 `_native`/release 자산 보존; ONNX 자산 검증 실패 시 fail-closed 후 torch or legacy profile로 안내.

**리스크**: ONNX op 미지원/nonzero·bitwise·loop; fp32 softmax/HL-Gauss/tie/argmax drift; calibration head/pwin 변화; subset/feature 전처리 Python 유지로 완전한 torch-free가 아닐 수 있음; Rust 신규 구현 기간/유지보수; Windows package size/anti-virus/ABI; preflight false block.

---

## 6. 상호검증 결과 및 잔여 불확실성

### 6.1 상호검증에서 확정/보정된 사항

- SMODS 실제 API 사용은 `SMODS.current_mod.path` 2곳뿐이며 JSON manifest dependency와 상태명 문자열이 나머지라는 점 **CONFIRMED**.
- `lovely.toml`/`lovely.*` 부재 **CONFIRMED**.
- Vendor Rust 의존은 `jackdaw-core`/`jackdaw-data` path crate 두 개이며 `third_party/balatrobot`/`jackdaw-bot` 등은 workspace 빌드 비의존 **CONFIRMED**.
- `player_view_adapter.py:18`의 `balatrobot_adapter` import 및 `rl_policy.py:17,74`의 adapter/token_online import **CONFIRMED**.
- `player_view_centers.py`가 vendor `centers.json`에서 생성됨 **CONFIRMED**.
- updater의 `HEAD:vendor/jackdaw-balatro/crates` 해시 검증 **CONFIRMED**.
- Legacy `mods/balatro_fsd_bridge`의 실행/설치 경로 참조 0건 **CONFIRMED**. 단 참조 문서 범위는 docs/README/tests뿐 아니라 **`reports/panic_audit_20261226.md:10,256`, `AGENTS.md:14`**도 포함하므로 “docs/tests only”가 아니라 “docs/README/tests/reports/AGENTS.md, 실행 경로 0”으로 보정.
- `0.38ms` exporter overhead **NOT FOUND**; `0ms casino tempo`는 ActionBarrier 설계 상수/test이며 실측 로그 미확인 **CONFIRMED**.
- 현재 live 추론 torch/numpy 필수, balatrobot Python package 미import, ONNX 코드 부재 **CONFIRMED**.
- `bridge/__init__.py` eager adapter import 및 `token_online` facade가 불필요 모듈을 끌어오는 사실 **CONFIRMED**.

### 6.2 잔여 Unknown (실기/추가 검증 필요)

1. Lovely v0.10.0 정확한 `lovely.toml` 스키마와 Balatro 1.0.1 vanilla `main.lua` anchor 문자열(저장소에 미존재).
2. 같은 폴더에 Lovely+SMODS JSON 공존 시 실제 이중 로드 여부와 SMODS priority 정렬 의미(SMODS 소스 미포함).
3. SMODS 중복 id/구버전 폴더 공존 정책.
4. 제3자 모드와의 전역/키바인드 실제 충돌(저장소 외 모드 미포함).
5. non-Windows/비표준 경로에서 APPDATA fallback 동작.
6. Windows 실기에서의 exporter tick latency/0ms tempo/refused 0 실측.
7. Onnx/Rust inference의 실제 fp32 parity/성능/패키지 크기 — 현재 미구현이므로 전부 미검증.

---

## 7. 최종 판정

- **(A) 개발·학습·검증·실플레이 궤적/환원 측 `jackdaw-balatro` 의존성**: **100% 유지 필수**. `vendor/jackdaw-balatro/crates/{jackdaw-core,jackdaw-data}`와 이를 감싼 Rust crates/`_native`/PlayerView·public_reseed 계약을 패키징 편의로 절대 제거/변경하지 않는다. 유저 배포 번들에서는 **빌드 소스가 아니라 컴파일 산출물(`_native.pyd`)과 체크포인트/ONNX 자산만** 포함하면 된다.
- **(B) 일반 유저 Standalone 라이브**:
  - SMODS: 실사용 API는 경로 조회 2곳뿐이라 **Lua 로직 치환 난이도는 낮음**, 그러나 `lovely.toml`/loader·preflight/설치 JSON 강제를 해결해야 하므로 **패키징 난이도는 중간**.
  - 최소 경계: `BalatroFSD_Exporter.lua`(상태) + `BalatroFSD_HUD.lua`(HUD/제어) + Python `bridge core` + 정책/모델 런타임 + `_native.pyd` + 체크포인트. 레거시 `mods/balatro_fsd_bridge`와 vendored Rust/Python 빌드 소스/학습·평가·리뷰 스크립트는 제외.
  - BalatroBot을 완전히 떼어내려면 **Action Dispatcher 신규 구현(16-action 의미론 + ack/refusal + ActionBarrier 보존)** 이 핵심 선행 조건이며, 그때까지는 “Exporter 상태 + BalatroBot 제어” 이중 경계가 불가피하다.
  - PyTorch 제거는 단기에는 비권장(토치 유지 + import/facade/lazy/optional 정리로 즉시 축소 가능). ONNX/Rust 추론은 pointer card 5-step/bitwise/nonzero 및 fp32 parity 때문에 중·장기 과제다.
- **실행 순서 요약**: **S2** 패키지 경계/SMODS·Lovely 격리/import trim → **S3** 최소 Action Dispatcher 전환 및 BalatroBot 유저 런타임 제거(dev 백엔드 보존) → **S4** ONNX/Rust 추론 전환 및 최종 Standalone 릴리스. 각 단계는 opt-in flag·즉시 rollback·기존 dev 경로 무변경을 전제로 하며, `0.38ms`/`0ms tempo` 등 현재 미검증 수치는 S2/S3에서 실측 게이트로 재정립해야 한다.


---

## 부록 A. Lovely / SMODS 실현 가능성 & 원클릭 배포 설계 (`LOVELY-SMODS-FEASIBILITY`)

- **검증 기준**: 저장소 정적 코드/문서 읽기 전용 (코드/빌드/학습/GPU 변경 0건). `third_party/balatrobot`은 루트가 아니라 `vendor/jackdaw-balatro/third_party/balatrobot/v1.5.2/`에 위치.

### A.1 BalatroBot v1.5.2의 Steamodded (`SMODS`) 의존성 판정 — **강결합 (필수)**

| 의존 유형 | 근거 (`file:line`) | 내용 |
|---|---|---|
| Manifest 의존 선언 | `vendor/jackdaw-balatro/third_party/balatrobot/v1.5.2/balatrobot.json:19-21` | `"dependencies": ["Steamodded (>=1.~)"]` (`version: "1.5.1"` 표기 vs pinned v1.5.2 드리프트) |
| 로더 API (`SMODS.load_file`) | `balatrobot.lua:2,48,53-54,57-58`; `src/lua/core/dispatcher.lua:8,10,90`; `src/lua/endpoints/{discard,play,use,pack}.lua:4` | 모든 핵심 모듈·엔드포인트 로딩을 `SMODS.load_file`로 수행 |
| 모드 메타 (`SMODS.current_mod`) | `balatrobot.lua:80` (`version`); `src/lua/core/server.lua:122` (`path`) | OpenRPC spec 로딩 및 부팅 로그 |
| 로깅 전역 (`send*Message`) | `balatrobot.lua:80`, `src/lua/core/server.lua:98-469`, `src/lua/core/dispatcher.lua:78-197`, 엔드포인트 전반 | Steamodded 제공 로깅 헬퍼 직접 호출 |
| SMODS 전용 상태 상수 | `buy.lua:246`, `pack.lua:81,255`, `rearrange.lua:44,71,88-89,213,218,224`, `save.lua:50`, `load.lua:151`, `enums.lua:50` | `G.STATES.SMODS_BOOSTER_OPENED` 하드코딩 (바닐라는 `TAROT_PACK`/`PLANET_PACK`/`SPECTRAL_PACK`/`STANDARD_PACK`/`BUFFOON_PACK`) |
| SMODS 게임플레이 API | `src/lua/endpoints/add.lua:431,434` | `SMODS.add_booster_to_shop`, `SMODS.add_card` (`add`는 FSD 미사용) |
| `lovely.toml` 유무 | `vendor/jackdaw-balatro/third_party/balatrobot/v1.5.2/` | **없음** |

> **판정: (B) S2 + S3 모두 완료해야 SMODS와 BalatroBot을 동시에 제거할 수 있다.**
> S2 단독으로는 `BalatroFSD_Exporter`/`BalatroFSD_HUD`의 `SMODS.current_mod.path` 2곳만 제거되지만, 제어 경로가 BalatroBot v1.5.2에 묶여 있는 한 SMODS 설치가 필수다.

### A.2 실사용 16개 표준 JSON-RPC 메서드 전수 매핑

Lua 구현 경로 prefix: `vendor/jackdaw-balatro/third_party/balatrobot/v1.5.2/src/lua/endpoints/`.

| Method | Caller (`file:line`) | Lua Internal Impl (`G.FUNCS` / API) | Key Params | Ack / Refusal Contract | `ActionBarrierFSM` Interaction |
|---|---|---|---|---|---|
| `health` | `balatrobot_adapter.py:1356-1362`; `run_balatrobot_agent.py:3274-3280` | `health.lua` (`status: "ok"`) | `{}` | `status!="ok"` 시 프로토콜 오류 | Barrier 외부 (헬스체크) |
| `gamestate` | `balatrobot_adapter.py:1364-1365`; `run_balatrobot_agent.py:2316,3082,4284,4806,6158,8030,8529` | `gamestate.lua` (`BB_GAMESTATE`) | `{}` | 상태 JSON 반환 | `action_backend=lua` 시 대체/제거 대상 |
| `start` | `balatrobot_adapter.py:1367-1377`; `run_balatrobot_agent.py:2421` | `start.lua:106-156` (`setup_run`, `exit_overlay_menu`, `change_to`, `start_run`) | `{deck, stake, seed?}` | `blind_on_deck~=nil` 대기 | Auto-restart/Barrier reset |
| `menu` | `balatrobot_adapter.py:1469-1470`; `run_balatrobot_agent.py:2299` | `menu.lua:28-38` (`go_to_menu`) | `{}` | `G.STATE==MENU` 대기 | Auto-restart/Barrier reset |
| `select` | `balatrobot_adapter.py:1379-1380`; `run_balatrobot_agent.py:7880-7884` | `select.lua:29-53` (`select_blind`) | `{}` | 미준비 시 refusal | `BLIND_BOUNDARY`: 60–80ms debounce, refusal breaker |
| `skip` | `balatrobot_adapter.py:1382-1383`; `run_balatrobot_agent.py:7880-7884` | `skip.lua:30-65` (`skip_blind`) | `{}` | 미준비 시 refusal | `BLIND_BOUNDARY`: 60–80ms debounce, refusal breaker |
| `play` | `balatrobot_adapter.py:1385-1387`; `run_balatrobot_agent.py:7880-7884` | `play.lua:68-154` (`play_cards_from_highlighted`) | `{cards:[int]}` | 인덱스/상태 검증 | 일반: 0.0ms debounce, FSM commit/settle |
| `discard` | `balatrobot_adapter.py:1389-1391`; `run_balatrobot_agent.py:7880-7884` | `discard.lua:47-97` (`discard_cards_from_highlighted`) | `{cards:[int]}` | `discards_left<=0` refusal | 일반: 0.0ms debounce |
| `cash_out` | `balatrobot_adapter.py:1393-1394`; `run_balatrobot_agent.py:7871-7884` | `cash_out.lua:28-51` (`cash_out`) | `{}` | `-32001..-32003` 시 key discard | 일반: 0.0ms debounce |
| `buy` | `balatrobot_adapter.py:1396-1418`; `run_balatrobot_agent.py:7880-7884` | `buy.lua:180-262` (`use_card` / `buy_from_shop`) | `{card?\|voucher?\|pack?}` | 잔액/슬롯 refusal | 일반: 0.0ms debounce |
| `reroll` | `balatrobot_adapter.py:1420-1421`; `run_balatrobot_agent.py:7880-7884` | `reroll.lua:41-48` (`reroll_shop`) | `{}` | 비용/상태 refusal | 일반: 0.0ms debounce |
| `next_round` | `balatrobot_adapter.py:1423-1424`; `run_balatrobot_agent.py:7880-7884` | `next_round.lua:28-36` (`toggle_shop`) | `{}` | 상태 불일치 refusal | 일반: 0.0ms debounce |
| `sell` | `balatrobot_adapter.py:1426-1437`; `run_balatrobot_agent.py:7880-7884` | `sell.lua:109-147` (`sell_card`) | `{joker?\|consumable?}` | 대상/Eternal refusal | 일반: 0.0ms debounce |
| `use` | `balatrobot_adapter.py:1439-1445`; `run_balatrobot_agent.py:7880-7884` | `use.lua:154-207` (`use_card`) | `{consumable, cards?}` | 대상 수/상태 refusal | 일반: 0.0ms debounce |
| `pack` | `balatrobot_adapter.py:1447-1461`; `run_balatrobot_agent.py:7873-7884` | `pack.lua:114-323` (`use_card` / `skip_booster`) | `{card?, targets?, skip?}` | `pack_skip_timeout` 적용 | 일반: 0.0ms debounce |
| `rearrange` | `balatrobot_adapter.py:1463-1467`; `run_balatrobot_agent.py:7666,7880-7884` | `rearrange.lua:44-229` (순열 재정렬) | `{hand\|jokers\|consumables:[int]}` | 1개 타입만 허용 | 일반: 0.0ms debounce |

- **S3 구현 난이도 (추정)**: 기존 loopback TCP(`127.0.0.1:47830`, `BalatroFSD_Exporter.lua:4390-4505`)를 확장해 `action_command`/`action_ack`/`action_refusal`을 추가하면 신규 `BalatroFSD_ActionDispatcher.lua` **약 700–1,000 Lua LOC**, `action_dispatcher.py` **250–350줄**, `run_balatrobot_agent.py` **150–250줄** 수정으로 대체 가능 `[추론]`.
- **핵심 기술 리스크**: `G.E_MANAGER` 비동기 타이밍(`GAME_OVER` 시 큐 정지), 바닐라 부스터 상태 분기(`is_pack_state()`), `start`/`menu` 초기화 순서, UI mock 객체, Fallback safety net 단일화.

### A.3 표준 Lovely 원클릭 자동 설치 / 공존 / 제거 설계 스펙

- **현행 파일명 불일치 발견 (`winmm.dll` vs `version.dll`)**: 현재 `scripts/win11/install.ps1:41-47,309-379`와 `scripts/win11/preflight_win11.py:49-56,867-913`는 모두 Lovely `v0.10.0` **`winmm.dll`** (SHA-256 `6f707d32...`) 기준 고정. 실제 배포할 Lovely 버전의 DLL 명칭은 `LOVELY_LOADER_DLL` 매니페스트 상수로 추상화 권장 (`version.dll` 여부 `[확인 필요]`).
- **(a) Steam `libraryfolders.vdf` 탐지**: 레지스트리(`SteamPath`/`InstallPath`) → 신형(`"path"`) + 구형(`"\d+"`) VDF 정규식 병행 파싱 → `steamapps\common\Balatro\Balatro.exe` 실존 검증 → 실패 시 대화형 폴더 선택 prompt(비대화형은 fail-closed).
- **(b) 공식 릴리스 자동 다운로드(+이중 SHA-256) 권장**: 재배포 이슈 회피(저장소 내 Lovely LICENSE 미존재, `[확인 필요]`), 기존 `install.ps1:345-362` zip+DLL SHA-256 검증 재사용, 오프라인 사용자용 `-LovelyZipPath` 옵션 제공.
- **(c) 공존 · 비파괴 · 클린 제거**:
  - 기존 Lovely DLL 해시가 다르면 **무음 덮어쓰기 금지** → 사용자 명시 동의(`-ReplaceLovely`) 시에만 `<dll>.fsd_backup.<timestamp>` 백업 후 atomic 교체.
  - 동일 모드 폴더에 `lovely.toml`과 SMODS `*.json` 동시 배포 금지 (Standalone=`lovely.toml`-only, Legacy=`*.json`-only). `fsd_hud_config.json` 병합 보존(`install_hud_mod.ps1:54-100`).
  - `%APPDATA%\Balatro\Mods\.balatro_fsd_install_manifest.json`에 `installed_by_fsd` 기록 → `uninstall.ps1`이 FSD 설치분만 삭제 + 백업 DLL 복원.

### A.4 일반 사용자 설치 UX Before vs After (S2/S3/S4)

| 단계 | Before (현행) | After (S2+S3 완료) |
|---|---|---|
| 게임 경로 탐색 | 미탐지 시 경고 후 중단 | `libraryfolders.vdf` 신/구형 자동 탐지 + 폴더 선택 prompt |
| 모드로더 | Lovely + Steamodded 강제 설치/교체 | **Lovely 단독** 자동 다운로드(+SHA-256) 또는 비파괴 공존 |
| 제어 모드 | BalatroBot 모드 + 별도 서버 기동 | **제거** (내장 Action Dispatcher + TCP `47830`) |
| FSD 모드 | SMODS `*.json` 필수 | `lovely.toml`-only (SMODS 불필요) |
| 제거/롤백 | 수동 삭제, 원본 DLL 복원 불가 | 매니페스트 기반 `uninstall.ps1` 자동 원복 |
| **사용자 체감** | **git + Python + PyTorch + Lovely + SMODS + BalatroBot 6종** | **단일 인스톨러 실행 → Balatro 실행 즉시 사용** *(이후 S4에서 ONNX/Rust 추론 경량화 연결)* |

### A.5 `[확인 필요]` 항목
1. 대상 Lovely 릴리스 실제 DLL 파일명(`winmm.dll` vs `version.dll`).
2. Lovely Injector 라이선스 유형 및 재배포 조항 (저장소 내 LICENSE/언급 0건).
3. Lovely `v0.10.0` `lovely.toml` 정확한 스키마 및 Balatro 1.0.1 vanilla `main.lua` patch anchor 문자열.
4. 기존 `winmm.dll` + SMODS 공존 실기 스모크 테스트.
