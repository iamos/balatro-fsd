# Windows 11 BalatroBot Adapter (coder/balatrobot JSON-RPC 2.0)

이 문서는 Windows 11의 실제 Steam Balatro(`Lovely Injector` + `Steamodded` +
오픈소스 `coder/balatrobot` 모드)와 Balatro FSD RL 체크포인트(v34 / v35a /
v35a_ext / v36a)를 **순수 Python JSON-RPC 2.0 Pull 클라이언트**로 연결하는 방법을
설명합니다.

- 기존 자체 Steamodded 브리지 `mods/balatro_fsd_bridge/BalatroFSD.lua`와
  `balatro-infer --serve` / `external_server.py` / `sidecar_client.py`는 삭제하지
  않았으며 하위 호환을 위해 그대로 보존됩니다.
- 새 어댑터는 공개 상태만 사용합니다. 추론 시 `privileged=None`이며,
  `gamestate`의 `seed`와 덱 순서는 관측/로그/스냅샷에 사용하지 않습니다.
- 모든 모델 추론은 `device="cpu" / "cuda" / "mps"` 선택이 가능하지만, 검증 테스트는
  **CPU-only (`device="cpu"`)** 로만 수행합니다.
- 문서/코드에는 개인 절대경로, 사용자명, 호스트명, 실제 IP를 기록하지 않습니다.
  아래 예시의 `<...>` 자리표시자를 실제 환경 값으로 바꿔 사용하세요.

관련 파일:

- `src/balatro_fsd/bridge/balatrobot_adapter.py`
  (`BalatroBotRPCClient`, `StateTranslator`, `ActionTranslator`)
- `scripts/run_balatrobot_agent.py` (실행 CLI; `--state-source exporter|balatrobot`)
- `src/balatro_fsd/bridge/live_state_source.py` (공개 상태 소스 선택 + Lua Exporter 실패 시 BalatroBot RPC 안전 fallback)
- `scripts/win11/preflight_win11.py` (Windows 11 원클릭 사전 점검: native/checkpoint SHA-256, checkpoint load/obs_version, torch/numpy/CUDA 보고, 모드 버전 정렬, loopback TCP 포트, JSON/표 요약)
- `scripts/win11/install.ps1` (Windows 11 멱등 원라인 설치 스크립트; pinned Lovely/Steamodded/BalatroBot + Lua Exporter/HUD 설치·버전 검증)
- `scripts/win11/bootstrap_win11.py` (Python 3.14 `.venv` / pinned `torch==2.16.0` + `numpy==2.5.4` / Release prebuilt `_native.pyd` SHA-256 검증·원자적 설치 / checkpoint `.pt`+`.sha256` / Zero-Shell HUD 부트스트랩)
- `scripts/win11/start_balatrobot_server.ps1` (pinned `balatrobot==1.5.2` 서버 시작 + JSON-RPC `health` 대기)
- `scripts/win11/start_balatrobot_agent.ps1` (Windows 11 PowerShell 래퍼)
- `scripts/win11/sync_and_launch_live.ps1` (Windows 11 백그라운드 자동 동기화 / Release prebuilt `_native.pyd`+`SHA256SUMS.txt` 우선 설치 / 최신 Release 체크포인트 / 조건부 로컬 `_native.pyd` 재빌드 / pinned BalatroBot 서버 healthcheck 후 에이전트 실행)
- `scripts/win11/install_hud_mod.ps1` (`BalatroFSD_HUD` 동반 모드 원클릭 설치 + repo-root 설정/메타데이터 기록)
- `scripts/win11/setup_zero_shell.py` (Zero-Shell HUD 설정 생성)
- `mods/BalatroFSD_HUD/` (`BalatroFSD_HUD.json`, `BalatroFSD_HUD.lua` — 게임 내부 통합 HUD + Windows 자동 동기화 훅)
- `tests/unit/test_balatrobot_adapter.py` (CPU-only 단위/Mock E2E/한국어 로케일/HUD/auto-restart 테스트)
- `tests/unit/test_win11_live_autolaunch.py` (자동 동기화/런처 DryRun·오프라인 fallback·재빌드 게이트·단일 인스턴스 락·Lua 훅 테스트)
- `tests/unit/test_rl_policy_parity.py` (CPU-only 0-ULP 패리티 및 Red Deck White Stake 롤아웃 테스트)
- `tests/unit/test_win11_bootstrap.py` (설치 스크립트 정적 검증 / SHA-256 동기화 / dry-run·check-only 테스트)
- `tests/unit/test_win11_preflight.py` (preflight pass/fail, SHA lone-CR 거부, manifest/sidecar, 모드 버전 불일치, 포트, JSON/표/exit code)
- `tests/unit/test_live_state_source.py` (exporter 상태 소스 번역 + BalatroBot fallback + agent `--state-source` 배선)

---

## Windows 11 Quick Start

Windows 11에서는 멱등 PowerShell 설치 스크립트 하나로 CLI 도구, 저장소 동기화,
Balatro 모드(Lovely Injector / Steamodded / BalatroBot), Python 3.14 `.venv`,
PyTorch(CUDA/CPU 자동), `_native.pyd`, GitHub Release 체크포인트 SHA-256 검증,
Zero-Shell HUD까지 구성합니다.

```powershell
# 공개 저장소: clone 후 저장소 루트에서 실행
git clone https://github.com/iamos/balatro-fsd.git
cd balatro-fsd
powershell -ExecutionPolicy Bypass -File .\scripts\win11\install.ps1 -Repo iamos/balatro-fsd -DryRun
powershell -ExecutionPolicy Bypass -File .\scripts\win11\install.ps1 -Repo iamos/balatro-fsd

# 공개 one-liner (기본 저장소 iamos/balatro-fsd)
powershell -ExecutionPolicy Bypass -c "irm https://raw.githubusercontent.com/iamos/balatro-fsd/main/scripts/win11/install.ps1 | iex"

# 변경 없이 실행 계획만 확인 (-DryRun)
powershell -ExecutionPolicy Bypass -File .\scripts\win11\install.ps1 -DryRun
```

- `-Repo`는 `iamos/balatro-fsd` 축약형 또는 `https://github.com/iamos/balatro-fsd.git`를 모두 받습니다.
- `-Profile dev`(기본)는 Lovely + Steamodded + BalatroBot + Exporter + HUD를 설치하고, `-Profile standalone`은 Lovely + Exporter + HUD만 설치합니다.
- `BalatroFSD_ActionDispatcher`는 `install.ps1`이 설치하지 않습니다. S3 TCP Lua 백엔드를 쓸 때만 `mods/BalatroFSD_ActionDispatcher`를 수동으로 복사하세요.

Windows 11 시작 순서(고정): **pinned 모드 설치(Lovely v0.10.0 → Steamodded 26.1223.0 →
BalatroBot v1.5.2 → BalatroFSD_Exporter + BalatroFSD_HUD) → Balatro 실행 →
pinned BalatroBot 서버 시작 및 `POST /` `health` 확인 → FSD 에이전트/HUD 실행**.
`sync_and_launch_live.ps1`도 에이전트 실행 전에 같은 healthcheck를 수행하고,
서버가 없을 때만 pinned `balatrobot==1.5.2`를 시작합니다.

- 옵션: `-Repo iamos/balatro-fsd`, `-InstallDir C:\dev\balatro-fsd`, `-ReleaseTag <tag>`,
  `-Profile dev|standalone`, `-LovelyLoaderDll`, `-LovelyZipPath`, `-ReplaceLovely`,
  `-SkipMods`, `-RebuildNative`.
- 체크아웃 밖에서 실행할 때는 `-Repo iamos/balatro-fsd`를 함께 전달하세요
  (기본 클론 경로 `C:\dev\balatro-fsd`; 공개 릴리스 체크포인트는 HTTPS로 다운로드).
- 이미 유효한 설치가 존재하는 레이어는 `if` 가드로 건너뛰며, `git pull --ff-only`는
  작업 트리가 깨끗할 때만 수행합니다.

| 확인/설치 항목 | 동작 |
|---|---|
| CLI 도구 | `git`, `uv`, `cargo`/`rustc` 누락 시 `winget install` 실행 (`-DryRun`은 명령만 출력). `gh`는 선택 사항이며 없어도 Release API는 HTTPS REST로 동작 |
| 저장소 | 체크아웃 내부면 clean 시 `git pull --ff-only`, 아니면 `-Repo`를 `-InstallDir`로 clone |
| Balatro 경로 | `HKCU:\Software\Valve\Steam` + `libraryfolders.vdf` 스캔, fallback `C:\Program Files (x86)\Steam\steamapps\common\Balatro` |
| Lovely Injector | `ethangreen-dev/lovely-injector` **v0.10.0** 고정 asset(`lovely-x86_64-pc-windows-msvc.zip`, SHA-256 `7f48…07ab`)과 `winmm.dll` SHA-256(`6f70…fea2`)을 검증 후 원자적 temp+replace로 설치(기존 파일 hash 불일치 시 pinned 재설치) |
| Steamodded | `Steamodded/smods` 태그 **26.1223.0**(commit `980e5264ca22200bc219856d082e51656c1230be`) clone + HEAD commit/version 검증 후 `%APPDATA%\Balatro\Mods\smods` 설치 |
| BalatroBot | `coder/balatrobot` 태그 **v1.5.2**(commit `9052d76f14723293f6c6b2cecaa791a5c4ae68f3`) clone + HEAD commit 검증 후 `%APPDATA%\Balatro\Mods\balatrobot` 설치, pinned commit 마커 검증 |
| BalatroFSD Exporter/HUD | `mods/BalatroFSD_Exporter`, `mods/BalatroFSD_HUD`를 `%APPDATA%\Balatro\Mods\`에 설치; manifest id/version 검증 + 소스 파일 크기/SHA-256 비교로 같은 manifest 버전에서도 변경된 Lua/파일을 갱신하고 동일 파일은 skip |
| Python / PyTorch | `bootstrap_win11.py`가 `uv venv --python 3.14` + pinned `torch==2.16.0`(nvidia-smi 감지 시 CUDA `cu132`, 아니면 CPU) + `numpy==2.5.4` 설치, 설치 후 버전 재검증(불일치 즉시 실패) |
| `_native.pyd` | Release prebuilt `_native.pyd` + `SHA256SUMS.txt`를 우선 다운로드해 SHA-256/PE x86_64/`PyInit__native` 검증 후 temp+replace 원자적 설치. 로컬 `cargo build`는 `-RebuildNative`/`--native-source local` 명시 또는 Release prebuilt 경로가 없거나 검증 실패(`ok/up_to_date` 아님)하고 로컬 소스가 Release보다 새로우며 `cargo`가 있을 때만 fallback |
| Release `.pt` + `.sha256` | git `origin`에서 해석한 저장소의 GitHub REST API(`releases/latest`/`releases/tags/<tag>`)로 `<ckpt>.pt`와 `<ckpt>.pt.sha256`을 사용해 non-empty SHA-256 검증·temp+replace 원자적 설치(companion `.sha256` 우선, release asset digest 지원); 검증된 `.pt.sha256` sidecar를 함께 저장하며 누락/불일치 시 해당 경로 ERROR 거부, fallback은 companion `.pt.sha256`으로 검증된 로컬 `.pt`만 허용 |
| Zero-Shell HUD | 검증된 체크포인트 경로로 `scripts/win11/setup_zero_shell.py` 실행. 생성 `fsd_hud_config.json`/`launch_agent.vbs`는 `state_source`(기본 `exporter`)·`exporter_port`(기본 `47830`)를 포함해 `--state-source exporter --exporter-port 47830`을 전달하며 `--state-source balatrobot`으로 변경 가능 |

게임 내 HUD 핫키: `F7` Compact/Full 패널 전환, `F8` AI 일시정지/재개,
`F9` 자동 새 런 ON/OFF, `F10` Zero-Shell 에이전트 수동 재기동, 패널 헤더를
마우스로 드래그해 위치 이동.

### Windows 11 원클릭 사전 점검 (preflight)

설치와 pinned BalatroBot 서버 시작 후, 라이브 에이전트를 띄우기 전에
`scripts\win11\preflight_win11.py`로 `_native.pyd` import/SHA-256, 체크포인트
로드/`obs_version`/SHA-256, torch/numpy/CUDA 버전, 모드 버전 정렬, loopback TCP
포트를 한 번에 점검합니다.

```powershell
python scripts\win11\preflight_win11.py --json-out artifacts\preflight.json
# 표 요약 대신 JSON만 stdout으로 출력
python scripts\win11\preflight_win11.py --json
# 진단 전용: blocking 실패가 있어도 exit 0 (리포트에는 FAIL 유지)
python scripts\win11\preflight_win11.py --allow-blocking-failures --json-out artifacts\preflight.json
```

점검 항목:

- **`_native.pyd`**: 존재 여부 → byte-strict SHA-256 검증(`SHA256SUMS.txt`,
  `--native-sums`, `--native-sha256`, 또는 `--manifest`의 `native_sha256`) →
  해시 통과 후에만 `balatro_fsd._native` import smoke. 해시 파일은 lone CR을
  거부하고 LF/CRLF만 허용합니다. Release prebuilt 설치 경로는 검증된 canonical
  `artifacts\SHA256SUMS.txt`를 남기며 preflight는 `SHA256SUMS.txt`(저장소 루트/
  native 디렉터리/`artifacts\`)와 native 옆 `.sha256`을 자동 탐색합니다. 로컬
  `cargo build` 산출물은 `--native-sha256` 또는 `--manifest`로 해시를 공급하세요.
- **체크포인트**: 최신 `artifacts\*.pt` 자동 탐지 또는 `--checkpoint`; companion
  `<ckpt>.pt.sha256`(또는 `--checkpoint-sha256`/`--manifest`) byte-strict SHA-256 →
  통과 후에만 PyTorch 로드 → `obs_version` 정렬(`--expected-obs-version`, 기본
  `v11_zero_drop_p2`, 빈 문자열로 생략 가능).
- **런타임**: Python/torch/numpy 버전 보고(pinned `2.16.0`/`2.5.4`와 다르면
  non-blocking warn), CUDA 가용 여부/버전 보고(`--require-cuda`면 CUDA 부재 시
  blocking fail), `balatrobot` 패키지가 현재 인터프리터에 설치된 경우 `1.5.2`
  정렬 검사(없으면 uvx pinned 서버 사용을 전제로 warn).
- **모드/스택**: Lovely Injector `v0.10.0`의 `winmm.dll` SHA-256, Steamodded
  `26.1223.0` 선언 버전, BalatroBot mod `fsd_pinned_commit.txt` pinned commit
  `9052d76…`, `BalatroFSD_Exporter`/`BalatroFSD_HUD` 설치 manifest id/version이
  저장소 `mods/` manifest와 일치하는지, main Lua 파일 존재 여부.
- **loopback TCP 포트**: `http://127.0.0.1:12346`(BalatroBot JSON-RPC) 연결 가능
  여부(blocking), exporter receiver 기본 포트 `127.0.0.1:47830` 바인드 가능 여부
  (사용 중이면 stale receiver 경고 warn).
- **출력/종료 코드**: 기본은 표 요약, `--json-out PATH`는 JSON 리포트를 원자적으로
  기록(`--json`은 JSON을 stdout으로 출력). 통과/경고는 exit `0`, blocking 실패는
  exit `1`(명시적 `--allow-blocking-failures` 시에만 `0`), 잘못된 CLI는 exit `2`.
  리포트에는 환경변수/토큰/시크릿 값을 기록하지 않습니다.

`--manifest` JSON 예시(필요한 키만 선택):

```json
{
  "native_sha256": "<64자리 lowercase sha256>",
  "checkpoint_sha256": "<64자리 lowercase sha256>",
  "obs_version": "v11_zero_drop_p2"
}
```

---

## (a) Windows 11 사전 준비

### 1. Balatro + Lovely Injector + Steamodded

1. Steam에서 Balatro(1.0.1+)를 설치합니다.
2. [Lovely Injector](https://github.com/ethangreen-dev/lovely-injector) **v0.10.0** 고정
   asset(`lovely-x86_64-pc-windows-msvc.zip`, SHA-256 `7f48…07ab`)의 `winmm.dll`
   (SHA-256 `6f70…fea2`)을 Balatro 설치 폴더(예: `C:\Program Files (x86)\Steam\steamapps\common\Balatro\`)
   에 둡니다. `install.ps1`이 해시 검증 후 원자적으로 설치합니다.
3. [Steamodded](https://github.com/Steamodded/smods) **26.1223.0**
   (commit `980e5264ca22200bc219856d082e51656c1230be`)을 설치합니다.
   Balatro 모드 폴더는 `%APPDATA%\Balatro\Mods\` 이며, 그 안에 `smods\`가 있어야 합니다.

### 2. coder/balatrobot 모드 설치

[coder/balatrobot releases](https://github.com/coder/balatrobot/releases)의 pinned
**v1.5.2** (commit `9052d76f14723293f6c6b2cecaa791a5c4ae68f3`)를 받아 아래 구조가
되도록 복사합니다(`install.ps1`은 태그 clone + HEAD commit 검증 수행).

```text
%APPDATA%\Balatro\Mods\
├── smods\
└── balatrobot\
    ├── balatrobot.json
    ├── balatrobot.lua
    └── src\lua\...
```

`uv`가 없다면 설치한 뒤, pinned `balatrobot==1.5.2`로 서버를 시작합니다.
BalatroBot 서버는 항상 pinned 패키지로 실행하고, 시작 순서는 **(1) pinned 모드 설치 →
(2) Balatro 실행 → (3) pinned BalatroBot 서버 시작 + JSON-RPC `health` 확인 →
(4) FSD 에이전트/HUD 런처**입니다.

```powershell
# 로컬(Windows 11 단독) 실행: 기본 127.0.0.1:12346, pinned balatrobot==1.5.2
.\scripts\win11\start_balatrobot_server.ps1 -Url http://127.0.0.1:12346
# 내부적으로: uv run --no-project --with balatrobot==1.5.2 balatrobot serve --host 127.0.0.1 --port 12346 --fast
# 시작 후 POST / method=health 가 ok 일 때까지 대기합니다.

# 직접 실행하는 경우에도 반드시 pinned spec을 사용합니다.
uvx --from balatrobot==1.5.2 balatrobot serve --fast

# LAN 원격 추론을 받으려면 모든 인터페이스에 바인딩 (신뢰된 사설 LAN에서만 사용)
uvx --from balatrobot==1.5.2 balatrobot serve --host 0.0.0.0 --port 12346 --fast
```

연결 확인(PowerShell):

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:12346/ `
  -ContentType "application/json" `
  -Body '{"jsonrpc":"2.0","method":"health","params":{},"id":1}'
# 기대 결과: status = ok
```

### 2.5 BalatroFSD_HUD 동반 모드 설치 (선택, 권장)

`coder/balatrobot`과 충돌 없이 함께 로드되어 게임 화면 우상단에 AI 상태
(`RUNNING` / `PAUSED` / `DISCONNECTED`), 실시간 예상 승률(`p_win %`), 마지막
선택 액션, 세션 전적(`W/L`), 추론 지연(`ms`)을 표시하고 핫키(`F7` Compact/Full
전환, `F8` 일시정지/재개, `F9` 자동 새 런 ON/OFF, `F10` 수동 재기동)와 헤더
마우스 드래그 이동을 지원합니다.

```powershell
# PowerShell 실행 정책 무관 원클릭 Zero-Shell 설정 (모드 복사 + fsd_hud_config.json 자동 생성)
python scripts\win11\setup_zero_shell.py

# 또는 수동 PowerShell 설치 스크립트 (HUD 파일만 복사)
.\scripts\win11\install_hud_mod.ps1
# -> %APPDATA%\Balatro\Mods\BalatroFSD_HUD\ 로 복사됨
```

설치 후 Balatro를 재시작하면 자동 로드됩니다. `fsd_hud_config.json`의
`auto_launch: true`(기본)면 게임 로드 후 콘솔 창 없이 `scripts/run_balatrobot_agent.py`가
백그라운드(`--wait-for-server --exit-on-disconnect --single-instance-lock`)로 자동 실행됩니다.
`F6`(Normal/Turbo 페이싱 전환, `fsd_hud_control.json`의 `pacing` 기록),
`F7`(Compact/Full 전환), `F8`(일시정지/재개), `F9`(자동 새 런 ON/OFF),
`F10`(수동 재기동) 핫키와 헤더 드래그 이동을 지원합니다.
`F10` 수동 실행은 repo에 `scripts\win11\sync_and_launch_live.ps1`가 있으면 detached WMI helper로
그 런처를 호출해 최신 Release `.pt` 검증 다운로드/`SHA256SUMS.txt` sidecar 검증과 native/mod
동기화를 거친 뒤 에이전트를 실행합니다. 런처는 HUD 설정의 `state_source`/`exporter_port`/
`auto_restart`/`repeat_last_run`(또는 `no_repeat_last_run`)/`device`/`url`/`delay_ms`/`deck`/
`stake`/`start_paused`/`auto_log_rotate`를 backward-compatible 선택 인자로 받아 에이전트
명령에 동일하게 전달합니다. 런처 스크립트가 없는 경우에만 `launch_agent.vbs`/직접
detached VBS fallback을 사용합니다. 자동 동기화 경로도 같은 런처를 사용합니다.
`fsd_hud_config.json`의 `state_source`(미지정 시 `exporter`), `exporter_port`(미지정 시
`47830`), `auto_restart`(미지정 시 `false`)는 직접 실행 경로와 자동 동기화 경로 모두에서
`--state-source <value> --exporter-port <value>` 및 `--auto-restart`/`--no-auto-restart`
인자로 명시 전달됩니다. `launch_agent.vbs`가 이미 있어도 현재 설정으로 재생성됩니다.
HUD는 `fsd_meta`(`phase_ready`, `anim_idle`, `state_fingerprint`, `pacing_mode_override`
등 공개 준비 상태)를 최소한으로 표시하며 ghost recent-action 피드는 렌더링하지 않습니다.

### 2.6 Windows 11 자동 동기화/런처 (HUD 로드 훅, 기본 ON)

Windows에서 `BalatroFSD_HUD` 모드가 로드되면 메인 스레드를 막지 않도록 숨김 백그라운드로
`start /b "" powershell -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File <repo>\scripts\win11\sync_and_launch_live.ps1 -RepoRoot <repo> -HudDir <mod> -StateSource <exporter|balatrobot> -ExporterPort <port> -AutoRestart|-NoAutoRestart`
를 실행합니다(비 Windows 환경에서는 no-op). HUD는 설정의 `state_source`(기본 `exporter`),
`exporter_port`(기본 `47830`), `auto_restart`(기본 `false`)를 전달해 exporter 상태 소스와
재시작 정책이 일관되게 사용되도록 합니다.
동작 순서:

1. `artifacts\live_autolaunch.log`에 진행/오류를 기록하고 `artifacts\live_autolaunch.lock` PID 락으로
   Balatro 재시작/Lua 모드 리로드 시 중복 `run_balatrobot_agent.py` 실행을 방지합니다(죽은 PID는 경고 로그 후 안전하게 회수, 살아있는 PID는 거부).
   락 소유 PID는 `Win32_Process` 명령줄(`sync_and_launch_live.ps1`/`run_balatrobot_agent.py`)로 검증해
   PID 재사용을 구분하며, 재사용된 무관 프로세스는 종료하지 않고 stale 락 파일만 회수합니다.
2. 추적 중인 변경 파일이 없을 때만(`git diff --quiet` + `git diff --cached --quiet`) `git pull --ff-only origin main`을 시도하고,
   untracked 임시 파일은 허용하며 충돌하는 untracked 파일은 보존한 채 경고 후 계속 진행합니다.
3. 기존 `src\balatro_fsd\_native.pyd`가 빠른 로컬 검증(PE/심볼/체크섬/버전)을 통과하면
   `native_updater.py`를 백그라운드로 시작하고, 에이전트 실행 전 최대 30초(기본 유한 대기) 완료를 기다립니다.
   - 상태 JSON이 새 `seq`로 갱신되면 그 `native_ready`/`restart_required`를 반영하고, 시간 초과 시
     updater를 중지한 뒤 검증된 기존 native로 안전하게 계속 진행합니다(무한 대기 없음, 실패/정체도
     경고 로그 후 기존 native 유지). 에이전트는 updater 완료/중지 이후에만 시작해 native 교체와 경쟁하지 않습니다.
   - 기존 native가 없거나 로컬 검증 실패 시 동기 `native_updater.py`를 실행하고, updater가
     `Handled && NativeReady`를 증명하지 못하면 legacy native gate(`Sync-ReleaseNative` + 조건부 로컬 빌드)로 fallback합니다.
   - `native_updater.py`는 mod 변경 파일을 원자적으로 동기화하고, Release에 `_native.pyd` +
     `SHA256SUMS.txt`가 있으면 다운로드해 SHA-256, PE x86_64, `PyInit__native`(금지
     `heuristic-v3` 부재)를 검증한 뒤 temp 파일 -> `src\balatro_fsd\_native.pyd` 원자적 교체로 설치합니다.
     Release prebuilt가 없거나 검증 실패(`ok/up_to_date` 아님)한 경우에만, 그리고 로컬 소스가
     Release보다 새로우며 `cargo`가 있을 때만 `git rev-parse HEAD:crates`와
     `git rev-parse HEAD:vendor/jackdaw-balatro/crates` 트리 해시를 결합한 SHA-256 해시를
     `artifacts\.native_crates_tree` 스탬프와 비교해 crates 또는 vendored jackdaw crates가 변경되었거나
     스탬프/`_native.pyd`가 누락된 경우 `cargo build --locked --release -p balatro-py --features pyo3/extension-module`을
     실행해 `target\release\_native.dll`을 임시 파일 후 atomic 교체합니다. 변경이 없으면 빌드를 건너뜁니다.
     빌드/검증 실패는 경고만 기록하고 기존 `_native.pyd`를 유지합니다.
4. git `origin` 원격에서 `owner/repo`를 해석해 GitHub REST API(`/releases/latest` 또는 `/releases/tags/<tag>`)로
   최신 Release 태그를 찾고 `<ckpt>.pt` + `<ckpt>.pt.sha256`(또는 release asset digest) 자산으로
   **비어 있지 않은 SHA-256을 반드시 확보**해 검증한 뒤 `artifacts\`에 없거나 불일치하면 HTTPS로
   `artifacts\.tmp`에 다운로드 후 검증된 `.pt.sha256` sidecar와 함께 atomic backup-swap으로 배치합니다.
   `gh` CLI는 필요하지 않으며 `GH_TOKEN`/`GITHUB_TOKEN`이 있으면 Authorization 헤더로 사용합니다.
   digest 메타데이터와 `.sha256` 자산이 모두 없거나 다운로드/파싱/검증에 실패하면 해당 체크포인트 경로를
   ERROR로 거부하고 unverified `.pt`를 설치·이동·수용하지 않습니다. fallback은 companion
   `<ckpt>.pt.sha256`으로 SHA-256이 검증된 로컬 `.pt`만 허용하며(검증 없는 로컬 파일은 경고 후 거부),
   검증 실패/offline(오프라인)/rate-limit 시 경고 로그와 HUD 업데이트 안내를 남기고 그 검증된 로컬 `.pt`로 fallback합니다.
5. 에이전트 실행 전 `POST /` JSON-RPC `health`로 BalatroBot 서버를 확인합니다. healthy가 아니면
   pinned `uv run --no-project --with balatrobot==1.5.2 balatrobot serve --host 127.0.0.1 --port 12346 --fast`를
   시작하고 health=ok까지 대기한 뒤에만 다음 단계로 진행합니다(실패 시 경고 후 에이전트의 `--wait-for-server`에 위임).
6. 실행/재실행 프리플라이트에서 `fsd_agent.lock`과 BalatroBot RPC health를 함께 확인합니다.
   살아있는 유효 에이전트가 락을 보유하고 RPC가 healthy면 중복 에이전트를 띄우지 않고 launcher 락을 유지한 채
   기존 에이전트에 합류(adopt)합니다. 에이전트가 살아있지만 RPC가 bounded 재시도 후에도 무응답이고
   명령줄로 `run_balatrobot_agent.py`가 강하게 검증된 경우에만 해당 exact PID를 종료하고 stale 락을 회수한 뒤
   새 에이전트를 시작합니다(검증 불가 시 종료하지 않고 중복 실행을 차단).
7. `scripts/run_balatrobot_agent.py --checkpoint <latest.pt> --device cuda --auto-joker-reorder`
   (추가로 `--mode auto --wait-for-server --exit-on-disconnect --state-source exporter --exporter-port 47830 --single-instance-lock ... --log-file artifacts\live_agent.log`)를
   백그라운드로 실행합니다(`-StateSource balatrobot`으로 변경 가능).
7. `native_updater.py`는 `fsd_update_status.json`을 원자적으로 작성합니다. Lua 변경(`lua_changed`) 또는
   native 바이너리 실제 갱신(`native_updated`) 시 `restart_required=true`와 restart 안내
   (`Mod updated - applies on next restart` / `Native binary updated - applies on next restart` /
   결합 시 `Native binary + mods updated - applies on next restart`)를 기록하고 HUD는 restart 색상/900s TTL로
   표시합니다. HUD는 `phase=error` 메시지를 항상 우선 표시해 restart 안내가 오류를 가리지 않게 하며,
   launcher의 offline fallback 알림은 이전 상태의 `restart_required`를 물려받지 않습니다. updater 무변경/실패(실제 갱신 없음)는
   `restart_required=false`입니다. **대기하거나 HUD TTL이 지나는 것만으로는 적용되지 않으며, Lua/native 변경 적용에는
   Balatro 재시작이 필요합니다.**

- 저장소 루트 해석: `BALATRO_FSD_REPO` / `BALATRO_FSD_REPO_DIR` 환경변수 -> `fsd_hud_config.json`의
  `repo_dir` -> 모드 폴더의 `fsd_repo_root.txt` -> `%LOCALAPPDATA%\balatro-fsd\repo_root.txt`.
  `install.ps1`/`setup_zero_shell.py`와 `install_hud_mod.ps1`이 설치 시 `repo_dir`와 메타데이터를 기록합니다.
- 비활성화(opt-out): `fsd_hud_config.json`에 `"auto_sync_launch": false`를 설정하거나
  `python scripts\win11\setup_zero_shell.py --no-auto-sync-launch`를 사용합니다. `auto_launch: false`도
  자동 실행을 비활성화하며, 동기화 훅이 비활성/미설정이면 기존 `launch_agent.vbs` 경로가 그대로 동작합니다.
- DryRun(네트워크/빌드/락/실행 없음):
  `powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\win11\sync_and_launch_live.ps1 -DryRun`
  -> repo root, 최신 Release/체크포인트 계획, resolved `.pt`, rebuild needed/skipped, lock status, agent command 출력 후 exit 0.
- 로그: `artifacts\live_autolaunch.log`, 에이전트 로그 `artifacts\live_agent.log`, HUD 훅 로그 `fsd_hud_launch.log`.
- 참고: 저장소/계정 이름은 git `origin` 원격에서 해석하므로 스크립트에 하드코딩하지 않습니다(`gh`는 선택적 fallback일 뿐 필수가 아닙니다).

### 3. Python + PyTorch + 저장소/체크포인트

- Windows 11 CUDA 추론: CUDA 지원 PyTorch wheel이 설치된 Python 가상환경을 준비합니다.
- CUDA가 없거나 CPU만 쓸 경우 CPU wheel로 동작합니다(래퍼가 자동 감지).
- 저장소와 체크포인트(`entity_token_v34_seg6.pt`, `entity_token_v35a_seg6.pt`,
  `entity_token_v35a_ext_seg6.pt`, `entity_token_v36a_seg*.pt` 등)를 준비합니다.
  체크포인트는 읽기 전용으로만 참조합니다.
- PowerShell 래퍼는 기본적으로 저장소 루트의 `.venv\Scripts\python.exe`를 찾고,
  없으면 PATH의 `python`을 사용합니다(`-Python`으로 명시 가능).

---

## (b) 실행 예시

### 모드 A — Windows 11 단독 실행 (CUDA 자동 감지, 없으면 CPU)

터미널 1에서 pinned BalatroBot 서버 실행(또는 `scripts\win11\start_balatrobot_server.ps1`):

```powershell
uvx --from balatrobot==1.5.2 balatrobot serve --fast
```

터미널 2에서 래퍼 실행:

```powershell
.\scripts\win11\start_balatrobot_agent.ps1 `
  -Checkpoint artifacts\entity_token_v43_p3_psp_seg1.pt `
  -Url http://127.0.0.1:12346 `
  -Mode step
```

- `-Device auto`(기본)는 Python으로 `torch.cuda.is_available()`를 확인해 CUDA가
  있으면 `cuda`, 없으면 `cpu`로 실행합니다. 명시하려면 `-Device cpu` 또는
  `-Device cuda`를 사용합니다.
- 기본은 EMA 가중치 우선(`--use-ema`)입니다. 원본 `state_dict`를 쓰려면
  `-NoUseEma`를 넘깁니다.
- 단일 실행이 기본값입니다(`-AutoRestart` 미지정 시 `--auto-restart`를 전달하지 않음; `-NoAutoRestart` 호환 유지). 자동 연속 실행은 `-AutoRestart`를 명시합니다:

```powershell
.\scripts\win11\start_balatrobot_agent.ps1 `
  -Checkpoint artifacts\entity_token_v43_p3_psp_seg1.pt `
  -Url http://127.0.0.1:12346 `
  -Mode auto -DelayMs 300 -AutoRestart -Deck RED -Stake WHITE -LogJsonl logs\v36a_live.jsonl
```

### 상태 소스 선택 — `--state-source exporter|balatrobot`

기본값은 `--state-source balatrobot`이며 기존처럼 BalatroBot JSON-RPC `gamestate`를
상태 소스로 사용합니다. `--state-source exporter`를 지정하면 에이전트가 loopback
receiver(`127.0.0.1:47830`)를 열어 `BalatroFSD_Exporter`가 보내는 공개
`jackdaw.player_view/1` NDJSON을 `PlayerViewAdapter`로 변환해 사용하고, TCP가
없으면 exporter의 atomic JSON fallback
(`%APPDATA%\Balatro\Mods\BalatroFSD_Exporter\fsd_player_view.json`)을 읽습니다.
두 모드 모두 **액션/제어 RPC는 pinned BalatroBot v1.5.2가 그대로 담당**하며,
공개 상태만 사용합니다.

- Lua Exporter가 없거나 바인드/수신 타임아웃/파싱/변환에 실패하면 기본적으로
  경고 로그를 남기고 **BalatroBot `gamestate` RPC 상태 소스로 안전 fallback**합니다
  (`--exporter-fallback-balatrobot` 기본 ON). 복구되면 다음 스텝에서 exporter로
  자동 전환합니다.
- fallback을 금지하려면 `--no-exporter-fallback-balatrobot`을 사용합니다. 이 경우
  exporter 상태 소스 실패 시 `state source unavailable` 오류로 exit `1`합니다.
- 관련 옵션: `--exporter-host`(기본 `127.0.0.1`, loopback만 허용),
  `--exporter-port`(기본 `47830`), `--exporter-fallback-path`,
  `--exporter-receive-timeout-s`(기본 `1.0`).
- PowerShell 래퍼: `-StateSource exporter -ExporterPort 47830` 옵션을 전달할 수
  있으며 `-NoExporterFallbackBalatrobot`으로 fallback을 끕니다. HUD/Zero-Shell
  자동 실행은 기본적으로 `--state-source exporter --exporter-port 47830`을 전달하고
  (`fsd_hud_config.json`의 `state_source`/`exporter_port`로 변경 가능), exporter가
  없으면 기본 fallback 정책으로 BalatroBot RPC 상태 소스를 사용합니다.

```powershell
.\scripts\win11\start_balatrobot_agent.ps1 `
  -Checkpoint artifacts\entity_token_v43_p3_psp_seg1.pt `
  -Url http://127.0.0.1:12346 `
  -Mode auto -StateSource exporter -ExporterPort 47830
```

### 모드 B — Windows 11 Balatro + Mac Studio LAN 원격 추론

Windows 11에서 BalatroBot 서버를 LAN에 열고(신뢰된 사설 LAN + 방화벽에서 TCP 12346
인바운드 허용; 공용 네트워크에는 노출하지 마세요):

```powershell
# 관리자 PowerShell 예시 (사설 프로필만 허용)
New-NetFirewallRule -DisplayName "Balatrobot LAN 12346" `
  -Direction Inbound -Protocol TCP -LocalPort 12346 `
  -Profile Private -Action Allow

uvx --from balatrobot==1.5.2 balatrobot serve --host 0.0.0.0 --port 12346 --fast
```

Mac Studio(또는 GPU 머신)에서 저장소를 두고, BalatroBot URL만 Windows 11 호스트로
지정해 추론 프로세스를 실행합니다. macOS에서는 `--device mps`가 가능하며,
강제 CPU 검증은 `--device cpu`를 사용합니다. `<WIN11_HOST>`는 Windows 11의 LAN
호스트명 또는 IP로 바꿉니다.

```bash
PYTHONPATH=src python scripts/run_balatrobot_agent.py \
  --checkpoint artifacts/entity_token_v43_p3_psp_seg1.pt \
  --url http://<WIN11_HOST>:12346 \
  --device mps \
  --use-ema \
  --mode step \
  --timeout-s 30.0
```

자동 모드 + JSONL 로그:

```bash
PYTHONPATH=src python scripts/run_balatrobot_agent.py \
  --checkpoint artifacts/entity_token_v35a_ext_seg6.pt \
  --url http://<WIN11_HOST>:12346 \
  --device cpu \
  --mode auto --delay-ms 300 --max-steps 0 \
  --log-jsonl logs/remote_live.jsonl
```

### CLI 옵션 요약 (`scripts/run_balatrobot_agent.py`)

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--checkpoint <path>` | (필수) | 토큰 트랜스포머 체크포인트 경로(읽기 전용) |
| `--url <url>` | `http://127.0.0.1:12346` | BalatroBot JSON-RPC 엔드포인트 |
| `--device {auto,cpu,cuda,mps}` | `auto` | `auto`는 CUDA → MPS → CPU 순 |
| `--use-ema` / `--no-use-ema` | `--use-ema` | EMA 가중치 우선(없으면 `state_dict`로 안전 폴백) |
| `--mode {auto,step}` | `step` | `step`: Enter마다 1수 실행, `auto`: 연속 실행 |
| `--delay-ms <ms>` | `300` | `auto` 모드 스텝 간격 (`auto`에서는 `gamestate` 폴링 최소 0.15s 하한 적용, `0`이어도 tight spin 없음; `step` 모드 보존) |
| `--timeout-s <s>` | `30.0` | RPC 연결/읽기 타임아웃 (점수 애니메이션 대응) |
| `--max-steps <n>` | `0` | 최대 스텝 수(0=무제한) |
| `--auto-restart` / `--no-auto-restart` | 꺼짐 | `game_over`/승리 시 세션 W/L 갱신 후 `start` RPC로 새 런 자동 시작 |
| `--restart-delay-s <s>` | `2.0` | 자동 새 런 대기 시간(초) |
| `--deck <name>` | `RED` | `--auto-restart` 시 사용할 덱 이름 |
| `--stake <name>` | `WHITE` | `--auto-restart` 시 사용할 스테이크 이름 |
| `--seed <seed>` | 없음 | `--auto-restart` 시 선택적 고정 시드 |
| `--hud-dir <dir>` | 자동 감지 | `BalatroFSD_HUD` JSON 디렉터리(기본 `%APPDATA%\Balatro\Mods\BalatroFSD_HUD`) |
| `--hud-state-path <json>` | 없음 | `fsd_hud_state.json` 명시 경로 |
| `--auto-joker-reorder` / `--no-auto-joker-reorder` | 켜짐 | PlayHand 직전에 Rust 물리 solver와 동일한 `sol.joker_swaps`로 조커를 자동 정렬(`rearrange {"jokers": [...]}` 1회). 최적 순서/조커 0~1장이면 RPC 0회 no-op; RPC 실패/타임아웃은 경고 후 PlayHand 계속 |
| `--dump-gamestate <json>` | 없음 | 원본 `gamestate` JSON 1회 저장 후 종료 |
| `--dry-run` | 꺼짐 | 실제 액션 RPC 없이 선택 액션/지연시간(ms)만 출력 |
| `--log-jsonl <path>` | 없음 | 타임스탬프/상태 요약/액션/추론 ms/RPC ms JSONL 기록 (명시 시 자동 회전 로거는 비활성) |
| `--auto-log-rotate` / `--no-auto-log-rotate` | 켜짐 | `--log-jsonl` 미지정 시 `artifacts/live_logs/YYYYMMDD_HHMMSS-{deck}-{stake}.jsonl`(같은 초 충돌 시 `-2`, `-3` 접미사)에 런(게임)별로 스텝/거부/최종 WIN-LOSS JSONL 자동 기록·회전(파일 20개, 총 50MB 상한, 오래된 파일부터 삭제; Zero-Shell `launch_agent.vbs`도 기본 전달). 첫 줄은 `event="session_start"` 헤더(`git_sha`, basename `checkpoint`, `obs_version`, `weights`, `device`, `state_source`, `deck`, `stake`, `auto_restart`)이며 첫 gamestate에서 deck/stake가 확인될 때 lazy 생성됩니다. 런 종료 또는 새 런(`ante=1`,`round=0`) 시작 시 파일을 닫고 다음 런은 새 파일을 엽니다. |
| `--state-source {balatrobot,exporter}` | `balatrobot` | 공개 상태 소스: BalatroBot `gamestate` RPC 또는 `BalatroFSD_Exporter` loopback PlayerView NDJSON/atomic JSON. 제어 RPC는 항상 BalatroBot |
| `--exporter-host <host>` | `127.0.0.1` | exporter receiver loopback host |
| `--exporter-port <port>` | `47830` | exporter receiver loopback TCP port |
| `--exporter-fallback-path <json>` | `%APPDATA%` 기본 경로 | exporter atomic JSON fallback 경로 |
| `--exporter-receive-timeout-s <s>` | `1.0` | 새 PlayerView 대기 시간(초), 초과 시 fallback |
| `--exporter-fallback-balatrobot` / `--no-exporter-fallback-balatrobot` | 켜짐 | exporter 실패 시 BalatroBot `gamestate` RPC로 안전 fallback |
| `--pacing {normal,turbo}` | `normal` | 라이브 overlap PIMC/텔레메트리 페이싱. 우선순위: HUD/exporter override(`fsd_meta.pacing_mode_override` 또는 `fsd_hud_control.json`의 `pacing`) > CLI > 기본 `normal`. Normal은 위상별 최소 dwell까지 패딩하고 최대 dwell 예산 내 백그라운드 탐색, Turbo는 완료 시 0ms 추가 대기이며 pack/crisis에만 ≤80ms grace 사용 |
| `--turbo` | 꺼짐 | `--pacing turbo` 편의 별칭(명시적 `--pacing`이 우선) |
| `--live-overlap-pimc` / `--no-live-overlap-pimc` | 꺼짐 | opt-in 애니메이션 오버랩 anytime PIMC. exporter `fsd_meta`의 `phase_ready`에서 백그라운드 시작, `anim_idle`에서 완료/부분 결과 채택, fingerprint 불일치 시 stale 결과 폐기 후 bounded fallback. native `AnytimePimcSession` 심볼 부재, balatrobot-only/`fsd_meta` 부재, 스케줄러 오류 시 legacy 경로로 안전 fallback(기존 `--live-pimc` 동기 경로는 그대로 유지) |
| `--live-overlap-chunk-size` / `--live-overlap-max-chunks` | `4` / `32` | anytime 백그라운드 청크 크기/최대 청크 수 |
| `--live-overlap-candidates-m` / `--live-overlap-worlds-k` | `24` / `16` | 정책 후보 수 / 후보별 paired-CRN 월드 수 |
| `--live-overlap-early-stop-margin` | `0.02` | anytime top1-top2 early-stop margin |
| `--live-overlap-normal-dwell-min-ms` / `--live-overlap-normal-dwell-max-ms` | 위상별 기본(0.5–0.8s, pack 0.8–1.2s) | Normal dwell 최소/최대 명시 override(ms) |
| `--live-overlap-turbo-grace-ms` | `60.0` | Turbo crisis/pack grace 상한(ms, 하드 캡 80ms) |
| `--live-overlap-fallback-timeout-ms` | `40.0` | fingerprint mismatch 시 bounded short fallback 타임아웃(ms) |

- 자동 회전 로그는 `artifacts/live_logs/`에 런마다 새 파일로 기록되며, 파일 수가
  20개를 초과하거나 총 크기가 50MB를 넘으면 오래된 파일부터 삭제합니다(삭제 실패는
  경고만 남기고 게임 플레이를 중단하지 않음). 활성 파일 단독으로 50MB를 넘기면 해당
  파일을 비운 뒤 최신 레코드를 기록합니다. `--no-auto-log-rotate` 또는 명시적
  `--log-jsonl`로 비활성/기존 동작을 선택할 수 있습니다.
- `--use-ema`로 요청했지만 체크포인트에 `ema_state_dict`가 없으면 원본 `state_dict`로
  폴백하고 시작 로그에 `weights=weights`로 표시합니다.
- v34 / v35a / v35a_ext / v36a의 `use_nonlinear_physics_skip=True`,
  `use_dual_privileged_critic=True`, `use_physics_skip=True`, `enable_subset_scorer=True`,
  `policy_head_mode=pointer_v1` 등은 체크포인트 `config`에서 자동 감지/검증됩니다.
- 추론은 fp32이며 bf16 autocast를 끕니다(`model.use_bf16_autocast = False`).
- `ActionDecision`은 항상 `privileged=None` 공개 상태 경로로 계산됩니다.
- `Ctrl+C`, 연결 끊김, 잘못된 JSON/JSON-RPC 오류 시 스택트레이스 없이 안전 종료합니다.

---

## (c) 첫 연결 검증 절차

실제 게임에서 스키마와 액션 매핑을 단계적으로 검증합니다.

### 1단계 — 원본 gamestate 덤프

```powershell
.\scripts\win11\start_balatrobot_agent.ps1 `
  -Checkpoint artifacts\entity_token_v43_p3_psp_seg1.pt `
  -Url http://127.0.0.1:12346 `
  -DumpGamestate logs\gamestate_first.json
```

또는 직접:

```bash
PYTHONPATH=src python scripts/run_balatrobot_agent.py \
  --checkpoint artifacts/entity_token_v43_p3_psp_seg1.pt \
  --url http://127.0.0.1:12346 \
  --dump-gamestate logs/gamestate_first.json
```

- 이 모드는 모델을 로드하지 않고 `gamestate`만 1회 요청해 결과 JSON을 저장한 뒤
  종료합니다. 액션 RPC는 전혀 보내지 않습니다.
- 덤프 파일은 원본이므로 `seed` 등이 포함될 수 있습니다. 로컬 디버깅용으로만
  사용하고 모델 입력/공유 로그로 사용하지 마세요.
- 아래 (d) 매핑표와 비교해 실제 balatrobot 버전의 키 이름/구조를 확인합니다.

### 2단계 — Dry-run

```powershell
.\scripts\win11\start_balatrobot_agent.ps1 `
  -Checkpoint artifacts\entity_token_v43_p3_psp_seg1.pt `
  -Url http://127.0.0.1:12346 `
  -DryRun -LogJsonl logs\dry_run.jsonl
```

- `health` → `gamestate` → 모델 추론 → 액션 변환/검증 → 예상 액션과 추론 ms만 출력하고
  종료합니다. 실제 액션 RPC는 보내지 않습니다.
- 출력 예: `[step 1] selecting_hand ... action=["PlayHand",[0]] rpc=play({"cards":[0]}) infer=12.3ms ...`

### 3단계 — Step 모드

```powershell
.\scripts\win11\start_balatrobot_agent.ps1 `
  -Checkpoint artifacts\entity_token_v43_p3_psp_seg1.pt `
  -Url http://127.0.0.1:12346 `
  -Mode step -LogJsonl logs\step.jsonl
```

- 매 스텝 상태 요약/선택 액션/RPC 호출을 보여주고 Enter 입력을 기다린 뒤 1수 실행합니다.
- `q` + Enter 또는 `Ctrl+C`로 안전 종료합니다.
- 모델 액션이 마스크/엔드포인트 게이트에서 거부되면 proposals → 결정론적 mask fallback
  순으로 안전한 합법 액션을 선택하며, 거부된 액션은 RPC로 전송되지 않습니다.

### 4단계 — Auto 모드

```powershell
.\scripts\win11\start_balatrobot_agent.ps1 `
  -Checkpoint artifacts\entity_token_v43_p3_psp_seg1.pt `
  -Url http://127.0.0.1:12346 `
  -Mode auto -DelayMs 300 -MaxSteps 50 -LogJsonl logs\auto.jsonl
```

- 각 스텝은 `health`(시작 시 1회) → `gamestate` → 추론 → 액션 RPC → `delay-ms` 대기
  순서로 진행됩니다. `auto` 모드에서는 disconnect 재시도·재시작 직후 `continue`를
  포함해 `gamestate` 폴링 간격이 최소 0.15s 이상으로 유지됩니다. HUD/lock/control
  파일 갱신은 ~1Hz heartbeat로 제한되고, control 파일은 `(mtime_ns, size)`가 같으면
  재읽기를 생략하며, HUD payload가 변하지 않으면 불필요한 재기록(`updated_at` 제외
  비교)을 건너뜁니다. exporter fallback 파일은 `(mtime_ns, size)` 캐시로 변경 시에만
  읽고, 파일 fallback 신선도 검증 RPC는 최대 2초 캐시를 재사용합니다(fallback 폴링
  기본 0.25s).
- `pack({"skip":true})`(SkipPack)은 기존 RPC 타임아웃이 5초보다 클 때만 5초 전용
  타임아웃을 사용합니다(일반 팩 픽은 기존 타임아웃 유지). 모든 액션 RPC의
  `BalatroBotTransportError`(타임아웃 포함)는 즉시 종료하지 않고 `gamestate`를
  최대 3회(0.5초 간격) 재조회해 상태 진행/`pack_opening` 이탈/유효 위상 복귀를
  확인하면 경고만 남기고 자동 복구합니다. 연속 복구 실패 시에만 안전 종료합니다.
- Ante 8 Boss 격파 후 Endless(Ante 9+)로 진입하면 `live_logs`에 `result="WIN"`
  outcome을 해당 런당 정확히 1회 기록합니다(반복 스냅샷/Endless 계속 플레이/추후
  `GAME_WON`에서 중복 기록하지 않음). 일반 `GAME_WON` WIN 및 `GAME_OVER` LOSS 기록은
  그대로 유지됩니다.
- 단일 인스턴스 락은 종료/예외 시 항상 해제되며, 시작 시 기록된 PID가 실제로
  종료된 stale lock은 경고 로그 후 자동 회수합니다(살아있는 PID 중복 실행은 계속
  거부, Windows OpenProcess 권한 오류는 살아있는 것으로 보수 처리).
- JSONL 레코드에는 `timestamp`, `step`, `state` 요약(`phase`, `ante`, `round`,
  `dollars`, `hands_left`, `discards_left`, 손/조커/소모품/상점/팩 수), `action`,
  `method`, `params`, `inference_ms`, `rpc_ms`(총 RPC), `infer_ms`,
  `gamestate_rpc_ms`, `action_rpc_ms`, `step_total_ms`(2자리 반올림, 미측정 `null`),
  `dry_run`, `fallback`, `p_win`이 기록됩니다.
- CashOut은 exporter 상태 소스에서 `PlayerView.round_eval_ready`가 제공되면 그 값이
  `true`일 때만 허용하고, raw BalatroBot fallback에서는 `ROUND_EVAL` 진입 후 0.8초
  이상 안정적으로 유지된 경우에만 전송합니다. 같은 `(ante, round)`에서 CashOut RPC가
  타임아웃 등 모호한 결과를 낸 경우 요청이 전송되었을 가능성을 보수적으로 간주해 해당
  `round_eval`을 벗어나거나 새 라운드가 시작될 때까지 중복 CashOut을 보내지 않습니다.
- Ante 8 보스 실패는 raw `G.GAME.won=true`를 가지므로 `GAME_OVER`의 raw `won`을
  승리로 신뢰하지 않습니다. Exporter `run.won`/`win_verified`는 실제 승리(활성 중
  확인된 승리 또는 Endless ante≥9)만 노출하고, `GAME_OVER`+raw `won=true`는
  `RUN_LOSS`/`LOSS`로 분류합니다. (모델 `p_win` 보정은 `crates/balatro-infer`의
  true-win latch 및 재학습이 필요한 별도 후속 작업입니다.)

---

## (d) balatrobot gamestate ↔ v11_zero_drop_p2 스키마 매핑표

기준: `coder/balatrobot` v1.5.2의 `src/lua/utils/gamestate.lua` 뷰(0-based 인덱스,
카드 `index`는 배열 위치에서 생성). `StateTranslator`는 방어적 별칭과 명확한 검증을
갖추고, 표준 gamestate에 없는 필드는 아래에 명시된 대로 기본값/공개 규칙 유도/선택적
확장 별칭을 사용합니다.

### 1. 최상위 gamestate → `StateSnapshot`

| balatrobot gamestate | StateSnapshot | 변환 규칙 / 비고 |
|---|---|---|
| `state` (별칭 `phase`) | `phase` | `BLIND_SELECT`→`blind_select`, `SELECTING_HAND`→`selecting_hand`, `ROUND_EVAL`→`round_eval`, `SHOP`→`shop`, `SMODS_BOOSTER_OPENED`/`BOOSTER_OPENED`/`PACK_OPENING`→`pack_opening`, `GAME_OVER`/`MENU`/`UNKNOWN`→`game_over`. 누락 시 `game_over`, 알 수 없는 문자열은 `StateTranslationError`. |
| `deck` (별칭 `back`, `deck_key`) | `back` | 표시명 `RED`..`ERRATIC` → `b_red`..`b_erratic` (이미 `b_*`면 유지). |
| `stake` | `stake` | `WHITE`..`GOLD` → 1..8, 숫자도 허용. |
| `ante_num` (별칭 `ante`) | `ante` | 최소 1. |
| `round_num` (별칭 `round` 숫자/`round.round_num`) | `round` | `round` 객체와 `round_num`이 둘 다 있으면 `round_num` 우선. |
| `money` (별칭 `dollars`) | `dollars` | 반올림 정수. |
| `won` | `won` | bool. |
| `used_vouchers` | `used_vouchers` | 객체 키 목록을 정렬해 키 문자열(`v_*`)로 변환; 리스트도 허용. |
| `hands` | `poker_hands`, `round_played_hands`, `hands_played`, `most_played_hand` | 12개 정규 순서(`Flush Five`..`High Card`)로 매핑. `round_played_hands[i] = played_this_round > 0`(Eye/Mouth 특수 규칙은 근사). `hands_played`는 `sum(played)`(선택적 최상위 별칭 우선). `most_played_hand`는 최다 `played`(모두 0이면 `High Card`, 선택적 별칭 우선). |
| `round.{hands_left,discards_left,reroll_cost,chips}` | 동일 필드 | `chips`는 `round.chips`에서 읽음. `hands_played`(라운드 값)은 `hands_played`(런 누적 추정)와 별개. |
| `blinds.{small,big,boss}` | `blind`, `blind_chips`, `blind_on_deck`, `upcoming_boss_key`, `blind_tags` | `status=CURRENT`(없으면 `SELECT`)인 슬롯을 활성 blind로 선택. `selecting_hand`일 때만 `blind` dict 생성(`key`는 표시명/키 매핑표로 `bl_*` 변환, `score`→`chips_required`/`blind_chips`, `type=BOSS`→`is_boss`). 활성/선택 슬롯이 없으면 마지막 `DEFEATED`/`SKIPPED` 슬롯을 `blind_on_deck`으로 보존. `blinds.boss.{key,name}`→`upcoming_boss_key`. `small/big.tag_name`→`blind_tags[i]`(표시명을 `tag_*` 키로 매핑). `disabled`, `mouth_hand`, `eye_hands`는 표준 gamestate에 없음(별칭 없으면 `false`/`null`/`[]`). |
| `seed` | **(사용 안 함)** | Public-State-Only: 스냅샷/로그/관측에 절대 포함하지 않음. |
| `jokers` Area | `jokers`, `joker_limit` | `limit`→`joker_limit`. 카드 배열 순서대로 `index=0..`. |
| `consumables` (별칭 `consumeables`) Area | `consumables`, `consumable_limit` | `limit`→`consumable_limit`(기본 2). |
| `hand` Area | `hand`, `hand_size` | `limit`→`hand_size`(기본 8). `hand_size`(mask)는 실제 손패 카드 수. |
| `cards` Area (별칭 `deck_area`, `draw_pile`, `deck` 객체) | `deck_remaining`, `deck_total`, `deck_summary` | `deck_remaining=len(cards.cards)`(없으면 `count`), `deck_total=cards.limit`(선택적 최상위 별칭 우선). 카드 순서는 저장하지 않고 **집계 카운트만** 사용해 `remaining_*`를 계산. 표준 gamestate가 draw pile만 주므로 full-deck 집계는 공개 덱 시작 구성(Red/White 등 표준 52, Checkered 26S+26H, Abandoned no-face 40) 기준선 + 관측된 enhancement/edition/seal에서 복원한다(선택적 `deck_summary`/`full_deck_cards` 별칭 우선). |
| `shop` Area | `shop_items` | 각 카드의 `cost.buy`→`cost`, `set`/`key`/`label`/`value.effect`/`modifier`/`state` 매핑. |
| `vouchers` Area | `shop_vouchers` | 동일. |
| `packs` Area | `shop_boosters` | 동일. |
| `pack` Area | `pack_cards` | 동일. `pack` 카드가 `DEFAULT`/`ENHANCED` 또는 `[HDCS]_[rank]` 키면 `is_playing_card=true`, `rank`/`suit`/`base_chips`/`enhancement`/`seal` 채움. |
| (없음) | `pack_choices_left` | 표준 gamestate에 없음. 별칭 없으면 0. |
| (없음) | `free_rerolls`, `held_tags`, `shop_free`, `last_tarot_planet`, `skips`, `unused_discards` | 표준 gamestate에 없음. 별칭 없으면 각각 0, `[]`, `false`, `null`, `skipped` blind 수, 0. |
| (없음) | `round_idol_suit`, `round_idol_rank`, `round_mail_rank`, `round_ancient_suit`, `round_castle_suit` | 표준 gamestate에 없음. 별칭 없으면 `null`(해당 조커 효과의 물리 요약 피처는 0/무효 처리). |
| (없음) | `bankrupt_at`, `interest_cap`, `interest_amount`, `rental_rate` | 공개 규칙으로 유도(아래 3절) 및 기본값. 선택적 최상위 별칭 우선. |
| (없음) | `no_blind_reward_small`, `stake_scaling`, `enable_eternals_in_shop`, `enable_perishables_in_shop`, `enable_rentals_in_shop`, `no_interest`, `ante_scaling`, `money_per_hand`, `money_per_discard`, `spectral_rate` | stake/deck 공개 규칙으로 유도(아래 3절), 선택적 별칭 우선. |

### 2. 카드/Area 필드 → `StateSnapshot` 카드 뷰

| balatrobot card 필드 | canonical 필드 | 변환 규칙 |
|---|---|---|
| 배열 위치 | `index` | 0-based (별칭 `index`가 있으면 우선). |
| `id` | `sort_id` | 정수; hidden hand/joker는 `0`. |
| `key` | `key` | `j_*`/`c_*`/`v_*`/`p_*`/`H_A` 등 그대로. |
| `label` / `value.effect` | `name` | 조커/소모품/상점/팩 카드 이름(별칭 `name` 우선). |
| `value.suit` (`H/D/C/S`) | `suit` | `Hearts/Diamonds/Clubs/Spades`; 키 `H_A` 형식도 fallback. |
| `value.rank` (`2..9/T/J/Q/K/A`) | `rank` | `2..9`, `10`, `Jack`, `Queen`, `King`, `Ace`; 키 fallback. |
| `set` (`JOKER/TAROT/PLANET/SPECTRAL/VOUCHER/BOOSTER/DEFAULT/ENHANCED`) | `set` | `Joker/Tarot/Planet/Spectral/Voucher/Booster/Default/Enhanced`; `key` 접두사 fallback. |
| `modifier.enhancement` (`BONUS/MULT/WILD/GLASS/STEEL/STONE/GOLD/LUCKY`) | `enhancement` | 플레이 카드에서만 `m_bonus`..`m_lucky`로 변환(조커/소모품의 `enhancement` 문자열은 무시). `m_stone`이면 `rank`/`suit` `null`; 공개 센터 기준 `base_chips=50`(m_bonus는 명목 칩+30). |
| `modifier.edition` (`FOIL/HOLO/POLYCHROME/NEGATIVE`) | `edition` | 소문자 `foil/holo/polychrome/negative`. |
| `modifier.seal` (`RED/BLUE/PURPLE/GOLD`) | `seal` | 소문자 `red/blue/purple/gold`. |
| `state.debuff` | `debuffed` | bool. |
| `state.hidden` | (hand/joker) | face-down hand card는 Public-State-Only에 따라 `rank/suit/enhancement/edition/seal=null`, `base_chips=0`, `sort_id=0`; face-down joker는 `key="hidden"`, `name="Hidden Joker"`, 판매가/스티커/스탯 기본값. 덱 Area에서는 집계용으로만 속성 사용. |
| `cost.sell` | `sell_cost` | 조커/소모품. |
| `cost.buy` | `cost` | 상점/팩 아이템. |
| `modifier.eternal`, `modifier.perishable`(정수 잔여 라운드), `modifier.rental` | `eternal`, `perishable`, `perish_tally`, `rental` | `perishable` 값이 숫자면 `perishable=true`, `perish_tally=값`. |
| (없음) | `base_chips` | 플레이 카드는 랭크 명목 칩(Ace=11, Jack/Queen/King/10=10, 2..9=값) + 공개 enhancement 보너스(`m_bonus` +30, `m_stone` 50); `bonus`/`perma_bonus` 별칭 `base_chips`가 있으면 우선. |
| (없음) | `forced_selection` | 표준 gamestate에 없음; 별칭 없으면 `false`. |
| `value.effect` + 공개 센터 메타 | `chips_val`, `mult_val`, `x_mult_val`, `is_scaling`, `scaling_counter`, ability 필드 | 표준 gamestate에는 `card.ability`가 없으므로 공개 바닐라 조커 센터 기본값(`mult`/`t_mult`/`t_chips`/`Xmult`/`extra` 등)과 `value.effect`의 공개 `Currently`/`현재` 수치(Hologram XMult, Green Joker Mult 등)를 사용해 Rust `extract_joker_functional_stats`와 동일하게 계산하고 edition arithmetic 보너스를 반영한다. `fsd`/`extra`/`ability` 명시 값이 있으면 항상 우선한다. |

**선택적 확장 별칭**: 표준 balatrobot에 아직 없는 카드 필드는 카드 객체의 최상위,
`fsd`, `extra`, `ability` 딕셔너리에 동일 이름이 있으면 자동으로 사용합니다
(`chips_val`, `mult_val`, `x_mult_val`, `is_scaling`, `scaling_counter`,
`base_chips`, `forced_selection`, `perishable`, `perish_tally`, `rank`,
`suit`, `enhancement`, `edition`, `seal`). 최상위 `deck_summary` 또는
`full_deck_cards`/`playing_cards`가 있으면 full-deck 통계도 채워집니다.

### 3. 표준 gamestate에 없지만 공개 규칙으로 결정론적 유도하는 필드

| 조건 | StateSnapshot 필드 |
|---|---|
| `stake >= 2` | `no_blind_reward_small = true` |
| `stake >= 3` / `stake >= 6` | `stake_scaling = 2.0` / `3.0` |
| `stake >= 4` / `>= 7` / `>= 8` | `enable_eternals_in_shop` / `enable_perishables_in_shop` / `enable_rentals_in_shop = true` |
| `deck == b_green` | `no_interest = true`, `money_per_hand = 2`, `money_per_discard = 1` |
| `deck == b_plasma` | `ante_scaling = 2.0` |
| `deck == b_ghost` | `spectral_rate = 2.0` |
| `v_seed_money` / `v_money_tree` in `used_vouchers` | `interest_cap = 50` / `100` (기본 25) |
| `j_to_the_moon` in jokers | `interest_amount = 1 + 개수` (기본 1) |
| `j_credit_card` in jokers | `bankrupt_at = -20 * 개수` (기본 0) |
| 기본값 | `rental_rate = 3`, `interest_cap = 25`, `interest_amount = 1`, `ante_scaling = 1.0`, `money_per_hand = 1`, `money_per_discard = 0`, `spectral_rate = 0.0`, `no_interest = false` |

### 4. `ActionMask` 매핑

| ActionMask 필드 | 생성 규칙 |
|---|---|
| `phase` | snapshot과 동일. |
| `can_select_blind` / `can_skip_blind` | `blind_select` / (`blind_select`이고 `blind_on_deck != "Boss"`). |
| `can_play_hand` / `can_discard` | `selecting_hand` + 손패 존재 + `hands_left>0` / `discards_left>0`. |
| `forced_hand_indices` | `forced_selection=true`인 hand index. |
| `can_cash_out` | `phase == round_eval` (exporter PlayerView에 `round_eval_ready`가 있으면 `true`일 때만; raw BalatroBot은 phase-only이며 agent가 0.8s settle/읽기 가드 적용). |
| `can_reroll` | `phase == shop` + `reroll_cost <= dollars - bankrupt_at`. |
| `can_next_round` | `phase == shop`. |
| `buyable_shop_indices` | `phase == shop` + 가격 <= spendable + (Joker 슬롯 여유 / 소모품 슬롯 여유). |
| `buy_and_use_choices` | 구매 가능한 Tarot/Planet/Spectral 중 SHOP에서 즉시 사용 가능한 항목 `{index, targets:null}`. |
| `redeemable_voucher_indices` | `phase == shop` + voucher 가격 <= spendable. |
| `openable_booster_indices` | `phase == shop` + booster 가격 <= spendable. |
| `sellable_joker_indices` | `eternal`이 아닌 조커 전체(phase 무관; canonical 스키마와 동일). |
| `sellable_consumable_indices` | 모든 소모품 index. |
| `usable_consumable_indices` / `usable_consumable_choices` | `selecting_hand`/`shop`에서 사용 가능한 소모품. 손패 타겟이 필요한 Tarot/Spectral(`max_highlighted` 보유 20종)은 `selecting_hand`에서만 가능하며 기본 타겟 목록(강제 카드 우선 + 낮은 index)을 채움. `c_ankh`는 조커 1개 이상 필요. Aura는 balatrobot `use`가 타겟을 못 잡으므로 미사용 처리. |
| `pickable_pack_indices` / `pickable_pack_choices` | `pack_opening`의 팩 카드(조커 슬롯 full이면 Negative 외 제외, 손패 타겟 요구 카드는 타겟 존재 시에만). Aura는 1장(에디션 없는 카드 우선) 타겟. |
| `can_skip_pack` | `phase == pack_opening`. |
| `legal_action_count` | canonical과 유사하게 base action + 구매/바우처/부스터/팩 픽 + 판매/사용 + SortHand/hand swap/joker swap 수를 합산(관측 텐서에는 포함되지 않는 메타데이터). |

### 5. 액션 → balatrobot JSON-RPC 매핑 및 안전 가드

`ActionTranslator`는 명령을 반환하기 전에 `ActionMask`와 balatrobot 상태 게이트를 모두
검증합니다. 검증 실패 시 예외를 발생시키며 **어떤 RPC도 전송되지 않습니다**. CLI는
모델 선택 액션 → proposals → 결정론적 mask fallback 순으로 안전한 액션을 고르므로
불법 액션 전송(`refused`)은 0입니다.

| canonical action | balatrobot (method, params) | 가드/비고 |
|---|---|---|
| `["SelectBlind"]` | `("select", {})` | `blind_select`, `can_select_blind` |
| `["SkipBlind"]` | `("skip", {})` | `blind_select`, `can_skip_blind`, Boss 불가 |
| `["PlayHand", [i...]]` | `("play", {"cards":[...]})` | `selecting_hand`, `can_play_hand`, 1..5장, 중복/범위 검증, `forced_hand_indices` 포함 필수 |
| `["Discard", [i...]]` | `("discard", {"cards":[...]})` | `selecting_hand`, `can_discard`, 동일 카드 검증 |
| `["CashOut"]` | `("cash_out", {})` | `round_eval`, `can_cash_out` |
| `["BuyCard", i]` | `("buy", {"card": i})` | `shop`, `buyable_shop_indices` |
| `["BuyAndUse", i, targets]` | `("buy", {"card": i})` → `("use", {"consumable": len(consumables)})` | `shop`, `buy_and_use_choices`; 손패 타겟이 필요한 카드는 balatrobot `use`가 SHOP에서 거부하므로 `UnsupportedActionError`(fallback) |
| `["RedeemVoucher", i]` | `("buy", {"voucher": i})` | `shop`, `redeemable_voucher_indices` |
| `["OpenBooster", i]` | `("buy", {"pack": i})` | `shop`, `openable_booster_indices` |
| `["Reroll"]` | `("reroll", {})` | `shop`, `can_reroll` |
| `["NextRound"]` | `("next_round", {})` | `shop`, `can_next_round` |
| `["PickPackCard", i, targets]` | `("pack", {"card": i, "targets": [...]?})` | `pack_opening`, `pickable_pack_indices`; 타겟 요구 카드는 타겟 필수(없으면 마스크/손패 기본 타겟, 부족 시 거부) |
| `["SkipPack"]` | `("pack", {"skip": true})` | `pack_opening`, `can_skip_pack` |
| `["SellCard", "jokers", i]` | `("sell", {"joker": i})` | `selecting_hand`/`shop` state gate, `sellable_joker_indices`, eternal 거부 |
| `["SellCard", "consumables", i]` | `("sell", {"consumable": i})` | `selecting_hand`/`shop`, `sellable_consumable_indices` |
| `["UseConsumable", i, targets]` | `("use", {"consumable": i, "cards":[...]?})` | `selecting_hand`/`shop`, `usable_consumable_choices`; 타겟 요구 카드는 타겟 검증/기본 채움 |
| `["SwapJokersRight"/"Left", i]` | `("rearrange", {"jokers": permutation})` | `selecting_hand`/`shop`/`pack_opening`, 조커 2개 이상; 모델 pointer 정책은 일반적으로 사용하지 않음 |
| (자동 PlayHand 전처리) | `("rearrange", {"jokers": target_order})` → `("play", {"cards": [...]})` | `--auto-joker-reorder` 기본 ON. Rust `joker_reorder_json` solver 결과 `target_order`(0-based old-index permutation)가 현재 순서와 다를 때만 1회 호출. 로그 `[JOKER_REORDER] before=[...] -> after=[...] (swaps=N, est_score=old->new)` 및 카운터 `joker_reorders_{attempted,succeeded,failed,noop}` 기록. Lua 프로토콜/HUD 수정 없음 |
| `["RerollBoss"]` | 없음 | balatrobot 엔드포인트 없음 → `UnsupportedActionError`, 절대 전송 안 함 |
| 모델 출력 dict | 위 표 참조 | `{"macro": "PlayHand", "subset_cards":[...]}`, `{"macro_id":4, "pointer_card_indices":[...]}`, `{"action":["Discard",...], "subset_mask": bitmask}` 등 지원 |

### 6. 실게임 `--dump-gamestate`로 반드시 확인이 필요한 필드

표준 balatrobot v1.5.2 gamestate에는 아래 정보가 없거나 버전/Steamodded에 따라 달라질
수 있으므로 첫 연결 덤프로 실제 키/값을 확인하고, 필요하면 후속 브리지/확장 별칭으로
보강하세요.

1. **조커 기능 수치**: `chips_val`, `mult_val`, `x_mult_val`, `is_scaling`,
   `scaling_counter` (현재 기본값 0/0/1/false/0; v9 관측/물리 요약 품질에 직접 영향).
2. **플레이 카드 `base_chips`의 bonus/perma_bonus**와 `forced_selection` (현재 랭크 명목 칩/`false`).
3. **full-deck 통계**: `deck_summary.suit_counts`, `face_cards`, `aces`,
   `enhanced_cards`, `steel/glass/gold_cards`, `edition_cards`, `seal_cards`,
   `full_deck_rank_counts`, `full_enhancement_counts`, `full_seal_counts`,
   `full_edition_counts` (현재 0; `cards` Area의 draw pile 집계만 remaining_*에 반영).
   `deck_total`이 `cards.limit`과 항상 같은지도 확인.
4. **라운드/조커 타겟 필드**: `round_idol_suit/rank`, `round_mail_rank`,
   `round_ancient_suit`, `round_castle_suit`, `blind.mouth_hand`, `blind.eye_hands`,
   `blind.disabled` (현재 `null`/`false`; 물리 요약의 Mouth/Eye/Idol/Mail/Ancient/Castle 피처가 0이 됨).
5. **메타/경제 필드**: `pack_choices_left`, `free_rerolls`, `held_tags`,
   `shop_free`, `last_tarot_planet`, `skips`, `unused_discards`,
   `no_interest`, `ante_scaling`, `spectral_rate`, `money_per_hand`,
   `money_per_discard`, `interest_cap`, `interest_amount`, `rental_rate`,
   `bankrupt_at`, stake modifier flags(대부분 공개 규칙으로 유도/기본값).
6. **표시명 매핑**: 보스/태그 `name`이 로컬라이즈 언어에 따라 달라지는지(현재 영어 표시명
   기준 매핑), `blind_tags`가 키(`tag_*`)를 제공하는 버전인지.
7. **Area/카드 구조**: `consumables` 오타 키(`consumeables`) 여부, `pack` 카드의
   `cost.buy` 의미(팩 내부 카드 비용 vs 상점 비용), `hand.limit`이 실제 손패 수가 아닌
   최대 손패 크기인지, `round.played_this_round`가 shop/round_eval에서 리셋되는 시점.
8. **소모품 사용 가능 판정**: `can_use_consumeable`이 gamestate에 없으므로 카드 키/타겟
   요구사항/페이즈 휴리스틱으로 마스크를 만듭니다. 실제 게임에서 `NOT_ALLOWED`가 나오는
   특수 카드(Aura 등)가 있으면 첫 스텝 로그/덤프로 확인하세요.
9. **상점/팩 슬롯 규칙**: Negative 조커의 슬롯 초과 구매 가능 여부, 풀 슬롯 Joker 구매/픽
   거부, eternal 조커 판매 불가 등 — 어댑터는 보수적으로 마스크를 만들고 서버 오류 시
   안전 종료합니다.
10. **`seed`/덱 순서**: `gamestate`에 포함되지만 모델 관측에는 절대 사용하지 않습니다.
    `--dump-gamestate`로 저장한 원본 파일에는 포함될 수 있으므로 로컬 디버깅 전용으로만
    취급하세요.

---

## (e) 트러블슈팅 체크리스트

- [ ] **Connection refused / cannot reach**: Balatro가 실행 중인지, Lovely + Steamodded +
      `balatrobot` 모드가 로드됐는지 확인. `health`를 curl/PowerShell로 호출.
- [ ] **LAN에서 연결 불가**: 서버가 `--host 0.0.0.0`으로 바인딩됐는지, Windows 방화벽
      인바운드 TCP 12346이 사설 프로필에 허용됐는지 확인. URL은 `http://<WIN11_HOST>:12346`.
- [ ] **HTTP 404/405**: balatrobot은 `POST /`만 받습니다. URL 끝 슬래시/경로를 확인하고
      일반 GET이 아닌 JSON-RPC POST를 사용하세요.
- [ ] **Timeout**: 게임이 메뉴/애니메이션/잠금 상태로 멈췄거나 액션이 상태 전환을 기다리는
      중일 수 있습니다. `--timeout-s`를 늘리거나 게임이 `BLIND_SELECT`/`SELECTING_HAND`/
      `SHOP` 등 결정 상태인지 확인.
- [ ] **JSON-RPC error**: `-32002 INVALID_STATE`는 현재 상태와 액션이 불일치, `-32001 BAD_REQUEST`는
      인덱스/파라미터 오류, `-32003 NOT_ALLOWED`는 게임 규칙 거부입니다. `--log-jsonl`의
      `state`/`action`/`params`와 첫 `--dump-gamestate`를 비교하세요.
- [ ] **Illegal action fallback**: 로그 `fallback=true`, `fallback_note` 확인. 이 경우에도
      거부된 액션은 전송되지 않으며 proposals/결정론적 fallback 액션이 실행됩니다.
- [ ] **체크포인트 로드 실패**: `--checkpoint` 경로, PyTorch 버전, 체크포인트의 `config`
      (`obs_version=v11_zero_drop_p2`, `policy_head_mode=pointer_v1`, physics-skip/dual critic 플래그)
      확인. EMA가 없는 체크포인트는 자동으로 `state_dict` 폴백(`weights=weights`).
- [ ] **CUDA 자동 감지 실패**: `python -c "import torch; print(torch.cuda.is_available())"`로
      확인. CUDA가 없으면 래퍼가 CPU로 실행합니다. 강제 지정은 `-Device cpu`.
- [ ] **MPS 오류(macOS)**: `--device mps` 대신 `--device cpu`로 검증하고, PyTorch 빌드의
      MPS 지원 여부를 확인하세요.
- [ ] **잘못된 JSON/빈 응답**: balatrobot 응답 인코딩/버전 문제 가능. 서버 로그와 함께
      `--dump-gamestate`로 응답 형식 확인.
- [ ] **게임이 MENU/GAME_OVER**: CLI는 해당 상태를 감지해 액션 없이 안전 종료합니다.
      Balatro에서 런을 시작한 뒤 다시 실행하세요.
- [ ] **Ctrl+C / 연결 끊김**: CLI는 `KeyboardInterrupt`/transport 오류를 잡아 안전하게
      종료합니다. 필요 시 `logs/*.jsonl`의 마지막 레코드로 원인 확인.
- [ ] **Exporter 상태 소스 fallback**: 로그 `[live-state] exporter state unavailable ... falling back to balatrobot RPC state source`가 보이면 `BalatroFSD_Exporter` 모드 로드 여부, `47830` 포트 경합, `preflight_win11.py`의 `tcp_exporter_port`/`mod_balatrofsd_exporter` 결과를 확인하세요. 상태 소스는 fallback되어도 액션 RPC는 계속 BalatroBot이 수행합니다.
