<div align="center">

# balatro-fsd

**로컬 Pure-RL Balatro AI — 4L Transformer (~40 ms), 100% Rust 물리 엔진 (`0.48 ms`), 실시간 인게임 HUD**

[English](README.md) | **한국어**

[[https://github.com/iamos/balatro-fsd/actions/workflows/ci.yml/badge.svg?branch=main]](https://github.com/iamos/balatro-fsd/actions/workflows/ci.yml)
[[https://img.shields.io/badge/License-MIT-yellow.svg]](LICENSE)
[[https://img.shields.io/badge/Python-3.14-blue.svg]](https://www.python.org/)
[[https://img.shields.io/badge/Rust-1.101-orange.svg]](https://www.rust-lang.org/)

[주요 성과](#주요-성과-및-pair-spam-봇이-아닌-이유) | [HUD 모드](#세-가지-인게임-hud-모드) | [아키텍처](#아키텍처) | [빠른 시작](#빠른-시작) | [벤치마크](#벤치마크-및-평가-규칙) | [로드맵](#로드맵-build-in-public)

</div>

> [!NOTE]
> 비공식 연구 프로젝트이며 Balatro 게임 에셋을 포함하지 않습니다.
> 실전(Live) 실행을 위해서는 정품 Balatro가 필요합니다.

[<!-- TODO: Add gameplay demo video/GIF -->](https://github.com/user-attachments/assets/dd8d8f35-d6c4-415c-9c92-526f5dd707d5)

클라우드 서비스, 숨겨진 RNG, 미래 덱 순서 유출 없이 로컬에서 완결되는 Balatro AI 연구 스택입니다.
Pure-RL 엔티티-토큰 Transformer 정책, 결정론적 Rust 시뮬레이터/솔버(`jackdaw-balatro`), 실시간 인게임 Lua HUD 및 Windows 11 라이브 에이전트로 구성되어 있습니다.

## 주요 성과 및 Pair-Spam 봇이 아닌 이유

| 벤치마크 | 결과 |
|---|---:|
| **Red Deck, Gold Stake (고정 500 시드)** | **28.6% (143/500)** |
| **Red Deck, White Stake (고정 100 시드)** | **91.0% (91/100)** |
| **전략 다양성** | **고유 조커 150/150종 사용 (승리 런 135종)**, 엔트로피 **0.9177** |
| **실시간 추론 / SLA** | **49.97 ms p95, SLA PASS** (소프트락 0건, 거절 액션 0건, NaN 0건) |
| **Rust `_native` 엔진 패리티** | **0.48 ms/step**, **4.35배 가속**, **120 스냅샷 `max_diff = 0.0`** |
| **관측 / 상태 계약** | **Public-State-Only** — 시드, 미래 드로우, 숨겨진 상점 리롤, 특권 입력 일체 미사용 |

- **Pair-Spam 봇이 아닌 이유:** 평가 런 전반에서 150/150종의 서로 다른 조커를 활용(승리 런 기준 135종)하며, 단일 족보나 특정 조커 패턴으로 붕괴하지 않고 높은 전략 엔트로피(`0.9177`)를 유지합니다.

- **단일 엔진, 드리프트 0:** 실시간 점수 계산, 218-서브셋 생성, 관측 인코딩이 Rust `_native` 엔진으로 통합되어 있으며, Python 경로 대비 120개 스냅샷 `max_diff = 0.0`과 4.35배 속도 향상(0.48 ms/step)을 검증했습니다.

- **설계 단계부터 라이브 안전성 보장:** 추론은 공개 상태만 사용(`privileged=None`)하며, 소프트락, 액션 거절, NaN 방지 게이트가 기본 적용되어 있습니다.

## 세 가지 인게임 HUD 모드

게임 중 <kbd>F5</kbd> 키로 모드를 즉시 순환할 수 있습니다: `FSD` -> `HINT` -> `AUTO-PILOT` -> `FSD`.

| 모드 | 역할 | 동작 방식 |
|---|---|---|
| **HINT** | 실시간 코칭 | 카드/상점 하이라이트와 확률 기반 Top-3 추천 액션을 표시하며, **절대 직접 실행하지 않음** |
| **AUTO-PILOT** | 승인 기반 반자동 | Top-1 액션을 준비하고 <kbd>Space</kbd> 키로 승인 시 실행 (유효한 승인에만 소비되며 게임 UI로 입력이 새지 않음) |
| **FSD** | 완전 자율 주행 | 페이싱/대기 게이트와 안전 가드를 통과하면 선택된 액션을 자동으로 실행 |

**HUD 단축키:** <kbd>F5</kbd> 모드 전환, <kbd>F6</kbd> 페이싱 속도, <kbd>F7</kbd> 컴팩트/전체 패널, <kbd>F8</kbd> 일시정지/재개, <kbd>F9</kbd> 자동 재시작, <kbd>F10</kbd> 에이전트 수동 실행.

> [!TIP]
> HUD는 선택형 오버레이입니다.
> AI에게 조작권을 넘기지 않고 실시간 코칭만 받고 싶다면 **HINT** 모드로 유지하세요.
> 전체 조작법은 [`docs/WIN11_HUD_UX_V2.md`](docs/WIN11_HUD_UX_V2.md)를 참고하세요.

## 아키텍처

- **정책 / 가치 네트워크:** 고정 시드 환경에서 Pure-RL PPO, S&P, L2-Init 정규화로 학습된 4레이어 `EntityTokenTransformer` (`d=256`, `pointer_v1`, `SubsetScorerHead`).

- **물리 / 솔버 엔진:** Rust `jackdaw-balatro` 스냅샷, `balatro-solver`, `balatro-infer` (218-서브셋 점수화, 순서 최적화, 덱 프로브, 룩어헤드, 폐루프 PIMC)를 PyO3 `_native` 및 `v11_zero_drop_p2` 계약 아래 통합.

- **라이브 브리지:** `BalatroFSD_Exporter`, `BalatroFSD_HUD` (Lua), 조커 및 플레이 카드 순서 최적화를 포함한 Python Windows 에이전트, BalatroBot JSON-RPC 실시간 상태 연동.
  <br>선택형 S3 TCP 백엔드용 `BalatroFSD_ActionDispatcher`도 제공됩니다 (기본 설치에는 미포함).

**상세 문서:** [`docs/BALATRO_DOMAIN_GUIDE.md`](docs/BALATRO_DOMAIN_GUIDE.md), [`docs/PHASE4_LUA_COMPANION_EXPORTER.md`](docs/PHASE4_LUA_COMPANION_EXPORTER.md), [`docs/ZERO_DROP_CONTRACT_NOTES.md`](docs/ZERO_DROP_CONTRACT_NOTES.md).

## 빠른 시작

### 트랙 A — Windows 11 빠른 시작 (라이브 에이전트 + HUD)

> [!IMPORTANT]
> **요구 사항:** Windows 11 x64, PowerShell 5+, Git, [uv](https://docs.astral.sh/uv/), Rust `1.101.0` (미설치 시 인스톨러가 `winget`으로 확인 및 설치), Steam Balatro, Python 3.14 x64 (`.venv`에 자동 생성).

**방법 1 — 클론 후 설치 (개발자 권장):**

```powershell
git clone [https://github.com/iamos/balatro-fsd.git](https://github.com/iamos/balatro-fsd.git)
cd balatro-fsd
powershell -ExecutionPolicy Bypass -File .\scripts\win11\install.ps1 -Repo iamos/balatro-fsd -DryRun
powershell -ExecutionPolicy Bypass -File .\scripts\win11\install.ps1 -Repo iamos/balatro-fsd
```

**방법 2 — 공개 원라이너 설치** (임의 폴더에서 실행 가능, 기본 레포 `iamos/balatro-fsd`):

```powershell
powershell -ExecutionPolicy Bypass -c "irm [https://raw.githubusercontent.com/iamos/balatro-fsd/main/scripts/win11/install.ps1](https://raw.githubusercontent.com/iamos/balatro-fsd/main/scripts/win11/install.ps1) | iex"
```

| 프로필 | `install.ps1` 설치 구성 요소 |
|---|---|
| `dev` (기본값) | Lovely Injector (`winmm.dll`), Steamodded (`%APPDATA%\Balatro\Mods\smods`), `coder/balatrobot` (`...\Mods\balatrobot`), `BalatroFSD_Exporter`, `BalatroFSD_HUD` |
| `standalone` | Lovely Injector (`winmm.dll`), `BalatroFSD_Exporter`, `BalatroFSD_HUD`만 설치 (Steamodded/BalatroBot 생략) |

- `BalatroFSD_ActionDispatcher` (`mods/BalatroFSD_ActionDispatcher`)는 `install.ps1`로 자동 복사되지 않습니다.
  <br>선택형 S3 TCP Lua 백엔드를 사용할 때만 수동으로 복사하세요.

- `winmm.dll` 충돌 시 `-LovelyLoaderDll version.dll` 옵션을 사용할 수 있으며, 버전이 다른 기존 로더를 교체하려면 `-ReplaceLovely`를 지정하세요.

- 인스톨러는 고정 SHA-256 체크섬을 검증하고, 릴리즈 체크포인트 다운로드, `_native.pyd` 설치, Zero-Shell HUD 설정 (`state_source=exporter`, 포트 `47830`), `.balatro_fsd_install_manifest.json` 생성을 자동으로 완료합니다.

**설치 후 기본 실행 순서:**

1. Steam Balatro를 실행합니다 (Lovely Injector가 자동 로드되며 `dev` 프로필에서는 Steamodded와 BalatroBot이 함께 로드됩니다).

2. 고정 버전 BalatroBot 서버를 시작합니다:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\scripts\win11\start_balatrobot_server.ps1
   ```

3. 가상환경 Python으로 사전 점검(preflight)을 실행합니다:
   ```powershell
   .\.venv\Scripts\python.exe scripts\win11\preflight_win11.py --profile dev --expected-obs-version v11_zero_drop_p2
   ```

4. 라이브 에이전트를 실행합니다 (체크포인트 경로는 다운로드한 릴리즈 파일에 맞게 조정):
   ```powershell
   .\.venv\Scripts\python.exe scripts\run_balatrobot_agent.py `
     --checkpoint artifacts\entity_token_v43_p3_psp_seg1.pt `
     --device auto --state-source exporter --mode auto
   ```

5. Zero-Shell HUD/런처로 실행하거나 게임 실행 전 에이전트를 띄운 뒤, <kbd>F5</kbd> 키로 `HINT`, `AUTO-PILOT`, `FSD` 모드를 전환하세요.

<details>
<summary><strong>Windows 자동 동기화, 업데이터 및 릴리즈 세부 사항</strong></summary>

- **자동 동기화 런처:** HUD/Zero-Shell은 `scripts/win11/sync_and_launch_live.ps1`을 사용하며 설정 키 `auto_sync_launch`, `auto_log_rotate`, `delay_ms`를 지원합니다.
  <br>로그는 `live_autolaunch.log`와 `fsd_hud_launch.log`에 기록됩니다.
  <br>`-DryRun` 옵션으로 실행 예정 작업을 미리 확인할 수 있습니다.

- **자동 동기화 동작:** 에이전트/서버 헬스 체크를 최대 30초까지 대기합니다.
  <br>네이티브 바이너리 업데이트 시 `restart_required`가 기록되며 HUD에 `"Native binary updated - applies on next restart"` 안내가 표시됩니다.
  <br>자동 실행 및 동기화를 끄려면 `--no-auto-sync-launch`를 사용하세요.

- **네이티브 크레이트 추적:** 런처는 `.native_crates_tree`로 `vendor/jackdaw-balatro/crates` 상태를 추적합니다.
  <br>릴리즈의 사전 빌드 `_native.pyd`와 `SHA256SUMS.txt`를 우선 사용하며, 로컬 `cargo` 빌드는 로그가 남는 폴백 경로로만 동작합니다.
  <br>체크포인트 무결성 검증을 위해 `.pt.sha256` 동반 파일도 함께 제공됩니다.

- **도구 및 헬스 체크:** `gh` CLI는 선택 사항입니다 (인증 없이 직접 HTTPS REST로 동작합니다).
  <br>`scripts/win11/start_balatrobot_server.ps1`로 고정 서버(`balatrobot==1.5.2`)를 띄우고 라이브 플레이 전 `scripts/win11/preflight_win11.py`를 실행하세요.

- Windows 문제 해결 및 수동 모드 설정은 [`docs/WINDOWS11_BALATROBOT_ADAPTER.md`](docs/WINDOWS11_BALATROBOT_ADAPTER.md)를 참고하세요.

</details>

### 트랙 B — macOS / Linux 벤치마크 재현

> [!NOTE]
> **요구 사항:** Python 3.14, Rust `1.101.0` (`rust-toolchain.toml`), Git, `uv` (또는 `venv` + `pip`).
> 벤치마크 재현은 CPU 환경만으로 충분합니다.

**1. 환경 구성 및 `_native` 확장 빌드:**

```bash
git clone [https://github.com/iamos/balatro-fsd.git](https://github.com/iamos/balatro-fsd.git)
cd balatro-fsd

uv venv --python 3.14
source .venv/bin/activate
export TORCH_PY="$PWD/.venv/bin/python"

# Linux CPU (CI와 동일한 고정 버전)
uv pip install -r requirements-ci.txt
# macOS (PyPI CPU/MPS 지원 휠)
# uv pip install "torch==2.16.0" "numpy==2.5.4" "gymnasium==1.4.0"
```

```bash
# macOS
PYO3_PYTHON="$TORCH_PY" RUSTFLAGS="-C link-arg=-undefined -C link-arg=dynamic_lookup" \
  cargo build --release --locked -p balatro-py --features pyo3/extension-module
cp target/release/lib_native.dylib src/balatro_fsd/_native.abi3.so

# Linux
PYO3_PYTHON="$TORCH_PY" cargo build --release --locked -p balatro-py --features pyo3/extension-module
cp target/release/lib_native.so src/balatro_fsd/_native.abi3.so
```

**2. 직접 HTTPS로 검증된 체크포인트 다운로드 (`gh` 로그인 불필요) 및 SHA-256 검증:**

```bash
mkdir -p artifacts
BASE="[https://github.com/iamos/balatro-fsd/releases/download/model-v43-best-gold](https://github.com/iamos/balatro-fsd/releases/download/model-v43-best-gold)"
curl -fL -o artifacts/entity_token_v43_p3_psp_seg1.pt \
  "$BASE/entity_token_v43_p3_psp_seg1.pt"
curl -fL -o artifacts/entity_token_v43_p3_psp_seg1.pt.sha256 \
  "$BASE/entity_token_v43_p3_psp_seg1.pt.sha256"
(cd artifacts && sha256sum -c entity_token_v43_p3_psp_seg1.pt.sha256)
# macOS: (cd artifacts && shasum -a 256 -c entity_token_v43_p3_psp_seg1.pt.sha256)
# 예상 해시: b5be173a192d83644fb9480d880663374d0e1d6b98a8e1edb603a111d44c7b7b
```

**3. 고정 시드 벤치마크 실행 (CPU 안전):**

```bash
# Gold Stake, Red Deck, 고정 500 시드
PYTHONPATH=src "$TORCH_PY" scripts/eval_token_transformer.py \
  --checkpoint artifacts/entity_token_v43_p3_psp_seg1.pt \
  --obs-version v11_zero_drop_p2 \
  --policy-head-mode pointer_v1 \
  --subset-select-mode --optimize-order --stop-on-win \
  --games 500 --seed-prefix GOLD_BENCH_ --seed-start 0 --stake 8 \
  --device cpu --out artifacts/eval_v43_gold500.json

# White Stake, Red Deck, 고정 100 시드
PYTHONPATH=src "$TORCH_PY" scripts/eval_token_transformer.py \
  --checkpoint artifacts/entity_token_v43_p3_psp_seg1.pt \
  --obs-version v11_zero_drop_p2 \
  --policy-head-mode pointer_v1 \
  --subset-select-mode --optimize-order --stop-on-win \
  --games 100 --seed-prefix DIAG_PROBE_W_ --seed-start 0 --stake 1 \
  --device cpu --out artifacts/eval_v43_white100.json
```

<details>
<summary><strong>선택 사항: 상점 탐색 A/B 및 학습 스모크 실행</strong></summary>

상점 탐색 A/B (`--device auto`는 스크립트 내부에서 CPU로 매핑됩니다):

```bash
PYTHONPATH=src "$TORCH_PY" scripts/eval_shop_search.py \
  --checkpoint artifacts/entity_token_v43_p3_psp_seg1.pt \
  --obs-version v11_zero_drop_p2 --device auto --mode both \
  --games 500 --seed-prefix GOLD_BENCH_ --seed-start 0 --stake 8 \
  --out artifacts/eval_v43_shop_search.json
```

학습 예시 (릴리즈 체크포인트에서 v43 스모크 런 시작, 결과는 gitignore 처리된 `artifacts/` 아래 저장):

```bash
PYTHONPATH=src "$TORCH_PY" scripts/run_v32a_converge.py \
  --preset v43-cpu --start-checkpoint artifacts/entity_token_v43_p3_psp_seg1.pt \
  --start-segment 1 --end-segment 1 --device cpu --eval-device cpu
```

</details>

## 벤치마크 및 평가 규칙

- **고정 시드 네임스페이스:** Gold-500은 `GOLD_BENCH_0..499`, White-100은 `DIAG_PROBE_W_0..99`를 사용합니다.
  <br>봉인된 홀드아웃 시드(`GOLD_HOLDOUT1_`, `SEALED_HOLDOUT*`)는 예약되어 있으며 평가 도구에서 자동 차단됩니다 (`docs/UNSEEN_SEED_REGISTRY.md`).

- **안전 게이트:** `softlocks == 0`, `refused_actions == 0`, `max_logit_diff == 0.0`, 유한(finite) 출력, 추론 레이턴시 SLA p95 <= 100 ms.

- **Public-State-Only:** 추론과 탐색 모두 숨겨진 RNG, 미래 드로우 순서, 미공개 리롤 정보, 특권 크리틱 입력(`privileged=None`)을 절대 받지 않습니다.

- **리포트 구성:** 평가 JSON에는 실패 유형 버킷, 전략 다양성, 원샷 미스 진단, 캘리브레이션, SLA 텔레메트리가 포함됩니다.

## 로드맵 (Build in Public)

- [x] **Phase 4B (L2-Init):** 분리형 L2-Init 앵커 정규화 및 Pure-RL 베이스라인 검증 완료.

- [ ] **Phase 5A (15개 덱 Gold 일반화):** 전체 15개 덱 멀티태스크 학습 (Base vs. FiLM 조건화 비교 진행 중).

- [ ] **표현력 및 커리큘럼 스케일링:** 표현 랭크 및 캘리브레이션 게이트 통과 후 고정 앵커 L2-Init, PLR 경계 시드 리플레이, 탐색 증류(Search Distillation), 대형 Transformer 스케일업 진행.

## 라이선스, 크레딧 및 면책 조항

- **코드 라이선스:** MIT — [`LICENSE`](LICENSE) 참고.

- **서드파티 고지:** [`NOTICE`](NOTICE) (jackdaw-balatro MIT, BalatroBot v1.5.2 MIT 및 외부 다운로드 도구).

- **Balatro 비제휴 고지:** Balatro는 LocalThunk가 제작하고 Playstack이 퍼블리싱한 게임입니다.
  <br>이 프로젝트는 비공식 커뮤니티 연구 프로젝트이며 제작사 및 퍼블리셔와 제휴하거나 공식 승인받은 프로젝트가 아닙니다.

- **게임 에셋 및 소스 미포함:** 이 저장소는 Balatro 실행 바이너리, 디컴파일된 Lua 소스, 카드 아트, 오디오 등 독점 에셋을 포함하지 않습니다.
  <br>라이브 모드를 사용하려면 정품 Balatro를 보유해야 합니다.
  <br>벤더링된 `jackdaw-balatro` 시뮬레이터는 MIT 라이선스 코드와 생성된 게임 규칙/데이터 테이블을 포함합니다 ([`NOTICE`](NOTICE) 참고).

- **기여 및 보안:** 기여 방법은 [`CONTRIBUTING.md`](CONTRIBUTING.md)를 참고하세요.
  <br>보안 취약점은 GitHub Private Security Advisory를 열거나 메인테이너에게 직접 연락해 주세요.
