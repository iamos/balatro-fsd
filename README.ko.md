# balatro-fsd

[English](README.md) | **한국어**

# 로컬 Pure-RL 발라트로 AI — 4L Transformer (~40ms) + 100% Rust 물리 엔진 (`0.48ms`) + 실시간 인게임 HUD

[![CI](https://github.com/iamos/balatro-fsd/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/iamos/balatro-fsd/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.14](https://img.shields.io/badge/Python-3.14-blue.svg)](https://www.python.org/)
[![Rust 1.101](https://img.shields.io/badge/Rust-1.101-orange.svg)](https://www.rust-lang.org/)

> **면책 고지:** 비공식 연구 프로젝트이며 Balatro 게임 에셋을 포함하지 않습니다. 정품 Balatro 사본이 필요합니다.

<!-- TODO: Add gameplay demo video/GIF -->

클라우드 서비스도, 숨겨진 RNG 사용도, 미래 덱 순서 열람도 없는 로컬 발라트로 AI 연구 스택입니다. Pure-RL 엔티티-토큰 Transformer 정책, 결정론적 Rust 시뮬레이터/솔버(`jackdaw-balatro`), 실시간 인게임 HUD와 Windows 11 라이브 에이전트를 한 저장소에서 실행할 수 있습니다.

---

## 핵심 성적과 “페어만 치는 봇”이 아닌 이유

| 벤치마크 | 결과 |
|---|---:|
| **Red Deck, Gold Stake (고정 500시드)** | **28.6% (143/500)** |
| **Red Deck, White Stake (고정 100시드)** | **91.0% (91/100)** |
| **전략적 다양성** | **고유 조커 150/150종 사용 (승리 런에서 135종)**, 엔트로피 **0.9177** |
| **라이브 추론 / SLA** | **p95 49.97ms, SLA PASS** (softlock 0, 거부 액션 0, NaN 0) |
| **Rust `_native` 엔진 패리티** | **0.48ms/step**, **4.35× 가속**, **120개 스냅샷 `max_diff = 0.0`** |
| **관측/상태 계약** | **Public-State-Only** — 시드, 미래 드로우, 숨겨진 상점 리롤, privileged 입력 미사용 |

- **페어 스팸 봇이 아닙니다:** 평가에서 고유 조커 150종을 모두 활용했고(승리 런 135종) 전략 엔트로피도 `0.9177`로 유지했습니다. 한 가지 핸드/조커 조합으로 붕괴하지 않습니다.
- **단일 엔진, 드리프트 없음:** 라이브 점수 계산·서브셋 생성·관측 인코딩을 Rust `_native`로 통일했고, Python 경로와 120개 스냅샷에서 `max_diff = 0.0`, 4.35× 가속(0.48ms/step)을 검증했습니다.
- **라이브 안전성:** 추론은 공개 상태만 사용하며(`privileged=None`), softlock/거부/NaN 차단 게이트를 통과해야 합니다.

---

## 인게임 HUD 3가지 모드

**F5**로 모드를 순환합니다: `FSD → HINT → AUTO-PILOT → FSD`.

| 모드 | 성격 | 동작 |
|---|---|---|
| **HINT** | 실시간 코칭 | 카드/상점 하이라이트와 추천 Top-3 및 확률을 보여주고, **액션은 절대 자동 실행하지 않습니다.** |
| **AUTO-PILOT** | 승인형 반자동 | Top-1 액션을 준비하고 **Space**로 승인하면 실행합니다. 유효한 승인에만 Space를 소비하며 게임 UI로 키가 새지 않습니다. |
| **FSD** | 완전 자율 | 페이싱/대기 게이트와 안전 가드를 통과한 뒤 선택된 액션을 자동 실행합니다. |

그 밖의 HUD 조작: **F6** 페이싱, **F7** 미니 패널, **F8** 일시정지, **F9** 자동 재시작, **F10** 에이전트 실행. AI에게 조작을 맡기고 싶지 않다면 **HINT**만 켜고 직접 플레이해도 됩니다. 자세한 내용은 [`docs/WIN11_HUD_UX_V2.md`](docs/WIN11_HUD_UX_V2.md)를 참고하세요.

---

## 아키텍처 한눈에 보기

- **정책/가치:** 4레이어 `EntityTokenTransformer` (`d=256`, `pointer_v1`, `SubsetScorerHead`)를 Pure-RL PPO / S&P / L2-Init 정규화로 고정 시드에서 학습.
- **물리/솔버:** Rust `jackdaw-balatro` 스냅샷 + `balatro-solver` / `balatro-infer`(218-서브셋 점수, 순서 최적화, 덱 프로브, 룩어헤드, closed-loop PIMC)를 PyO3 `_native` 뒤로 통일하고 `v11_zero_drop_p2` 관측 사용.
- **라이브:** Lua `BalatroFSD_Exporter` + `BalatroFSD_HUD`, Python Windows 에이전트와 BalatroBot JSON-RPC/라이브 상태 소스. 선택적 S3 TCP 백엔드용 `BalatroFSD_ActionDispatcher`는 기본 설치에 포함되지 않습니다.

세부 문서: [`docs/BALATRO_DOMAIN_GUIDE.md`](docs/BALATRO_DOMAIN_GUIDE.md), [`docs/PHASE4_LUA_COMPANION_EXPORTER.md`](docs/PHASE4_LUA_COMPANION_EXPORTER.md), [`docs/ZERO_DROP_CONTRACT_NOTES.md`](docs/ZERO_DROP_CONTRACT_NOTES.md).

---

## Quick Start

### 트랙 A — Windows 11 Quick Start (라이브 에이전트 + HUD)

**준비물:** Windows 11 x64, PowerShell 5+, Git, [uv](https://docs.astral.sh/uv/), Rust 1.101.0(없으면 설치 스크립트가 winget으로 설치 시도), Steam Balatro, Python 3.14 x64(설치 스크립트가 `.venv` 자동 생성).

**방법 1 — 클론 후 설치 (개발자 권장):**

```powershell
git clone https://github.com/iamos/balatro-fsd.git
cd balatro-fsd
powershell -ExecutionPolicy Bypass -File .\scripts\win11\install.ps1 -Repo iamos/balatro-fsd -DryRun
powershell -ExecutionPolicy Bypass -File .\scripts\win11\install.ps1 -Repo iamos/balatro-fsd
```

**방법 2 — 공개 원라이너** (아무 폴더에서 실행, 기본 저장소는 `iamos/balatro-fsd`):

```powershell
powershell -ExecutionPolicy Bypass -c "irm https://raw.githubusercontent.com/iamos/balatro-fsd/main/scripts/win11/install.ps1 | iex"
```

**프로필별 실제 설치 항목 (`install.ps1` 기준):**

| 프로필 | `install.ps1`이 설치하는 것 |
|---|---|
| `dev` (기본) | Lovely Injector(`winmm.dll`), Steamodded(`%APPDATA%\Balatro\Mods\smods`), `coder/balatrobot`(`...\Mods\balatrobot`), `BalatroFSD_Exporter`, `BalatroFSD_HUD` |
| `standalone` | Lovely Injector(`winmm.dll`), `BalatroFSD_Exporter`, `BalatroFSD_HUD`만 설치 (Steamodded/BalatroBot 생략) |

- `BalatroFSD_ActionDispatcher`(`mods/BalatroFSD_ActionDispatcher`)는 **`install.ps1`이 복사하지 않습니다.** 선택적 S3 TCP Lua 백엔드를 쓸 때만 수동으로 복사하세요.
- `winmm.dll` 충돌이 있으면 `-LovelyLoaderDll version.dll`을 사용하고, 기존 로더 교체는 `-ReplaceLovely`로 명시합니다.
- 설치 스크립트는 고정 SHA-256 검증, 릴리스 체크포인트 다운로드, `_native.pyd` 설치(가능한 경우), Zero-Shell HUD 설정(`state_source=exporter`, 47830 포트), `.balatro_fsd_install_manifest.json` 작성을 수행합니다.

설치 후 실행 순서:

1. Steam Balatro 실행 (Lovely Injector 자동 로드, dev 프로필은 Steamodded + BalatroBot 사용).
2. 고정 버전 BalatroBot 서버 시작: `powershell -ExecutionPolicy Bypass -File .\scripts\win11\start_balatrobot_server.ps1` (또는 에이전트 래퍼 사용).
3. venv Python으로 preflight 실행:
   ```powershell
   .\.venv\Scripts\python.exe scripts\win11\preflight_win11.py --profile dev --expected-obs-version v11_zero_drop_p2
   ```
4. 체크포인트 경로를 실제 다운로드 파일로 맞춰 에이전트 실행:
   ```powershell
   .\.venv\Scripts\python.exe scripts\run_balatrobot_agent.py `
     --checkpoint artifacts\entity_token_v43_p3_psp_seg1.pt `
     --device auto --state-source exporter --mode auto
   ```
5. Zero-Shell HUD/런처로 Balatro를 실행하거나 에이전트를 먼저 띄운 뒤 게임을 실행합니다. F5로 HINT / AUTO-PILOT / FSD를 전환하세요.

Windows 문제 해결과 수동 모드 설치는 [`docs/WINDOWS11_BALATROBOT_ADAPTER.md`](docs/WINDOWS11_BALATROBOT_ADAPTER.md)를 보세요.

### Windows 자동 동기화·업데이트·릴리스 참고

- **자동 동기화 런처:** HUD/Zero-Shell은 `scripts/win11/sync_and_launch_live.ps1`를 사용하며 `auto_sync_launch`, `auto_log_rotate`, `delay_ms` 설정을 지원합니다. 로그는 `live_autolaunch.log`(및 `fsd_hud_launch.log`)에 기록되고, `-DryRun`으로 실행 계획을 미리 확인할 수 있습니다.
- **자동 동기화 동작:** 에이전트/서버 health 대기를 **최대 30초**까지 수행하며, 네이티브 바이너리 갱신 시 `restart_required`를 기록하고 HUD에 "Native binary updated - applies on next restart"를 표시합니다(**Balatro 재시작** 필요). 자동 실행/동기화를 끄려면 `--no-auto-sync-launch`를 사용하세요.
- **네이티브 크레이트 추적:** `vendor/jackdaw-balatro/crates` 상태를 `.native_crates_tree`에 기록합니다. Release prebuilt `_native.pyd` + `SHA256SUMS.txt`를 우선 사용하고, 로컬 `cargo` 빌드는 기록된 fallback으로만 허용합니다. 체크포인트는 companion `.pt.sha256` 체크섬을 사용합니다.
- **도구·상태 점검:** `gh`는 선택 사항이며 HTTPS REST로 동작합니다. pinned 서버는 `scripts/win11/start_balatrobot_server.ps1`로 시작하고 `balatrobot==1.5.2`의 `health` 확인을 기다리세요. 라이브 플레이 전 `scripts/win11/preflight_win11.py`를 실행합니다. HUD 핫키: **F5** 모드, **F6** 페이싱, **F7** Compact/Full, **F8** 일시정지, **F9** 자동 재시작, **F10** 에이전트 수동 실행.

### 트랙 B — macOS / Linux 벤치마크 재현

**준비물:** Python 3.14, Rust `1.101.0`(`rust-toolchain.toml`), Git, `uv`(또는 venv+pip). CPU 벤치마크만으로 충분합니다.

```bash
git clone https://github.com/iamos/balatro-fsd.git
cd balatro-fsd

uv venv --python 3.14
source .venv/bin/activate
export TORCH_PY="$PWD/.venv/bin/python"

# Linux CPU (CI와 동일 고정 버전)
uv pip install -r requirements-ci.txt
# macOS (PyPI CPU/MPS 지원 휠)
# uv pip install "torch==2.16.0" "numpy==2.5.4" "gymnasium==1.4.0"
```

네이티브 확장 빌드:

```bash
# macOS
PYO3_PYTHON="$TORCH_PY" RUSTFLAGS="-C link-arg=-undefined -C link-arg=dynamic_lookup" \
  cargo build --release --locked -p balatro-py --features pyo3/extension-module
cp target/release/lib_native.dylib src/balatro_fsd/_native.abi3.so

# Linux
PYO3_PYTHON="$TORCH_PY" cargo build --release --locked -p balatro-py --features pyo3/extension-module
cp target/release/lib_native.so src/balatro_fsd/_native.abi3.so
```

GitHub Release에서 **HTTPS로 직접** 체크포인트를 받고 SHA-256을 검증합니다(`gh` 로그인 불필요):

```bash
mkdir -p artifacts
BASE="https://github.com/iamos/balatro-fsd/releases/download/model-v43-best-gold"
curl -fL -o artifacts/entity_token_v43_p3_psp_seg1.pt \
  "$BASE/entity_token_v43_p3_psp_seg1.pt"
curl -fL -o artifacts/entity_token_v43_p3_psp_seg1.pt.sha256 \
  "$BASE/entity_token_v43_p3_psp_seg1.pt.sha256"
(cd artifacts && sha256sum -c entity_token_v43_p3_psp_seg1.pt.sha256)
# macOS: (cd artifacts && shasum -a 256 -c entity_token_v43_p3_psp_seg1.pt.sha256)
# 기대값: b5be173a192d83644fb9480d880663374d0e1d6b98a8e1edb603a111d44c7b7b
```

고정 시드 평가 실행 (CPU 안전):

```bash
# Gold Stake, Red Deck, 고정 500시드
PYTHONPATH=src "$TORCH_PY" scripts/eval_token_transformer.py \
  --checkpoint artifacts/entity_token_v43_p3_psp_seg1.pt \
  --obs-version v11_zero_drop_p2 \
  --policy-head-mode pointer_v1 \
  --subset-select-mode --optimize-order --stop-on-win \
  --games 500 --seed-prefix GOLD_BENCH_ --seed-start 0 --stake 8 \
  --device cpu --out artifacts/eval_v43_gold500.json

# White Stake, Red Deck, 고정 100시드
PYTHONPATH=src "$TORCH_PY" scripts/eval_token_transformer.py \
  --checkpoint artifacts/entity_token_v43_p3_psp_seg1.pt \
  --obs-version v11_zero_drop_p2 \
  --policy-head-mode pointer_v1 \
  --subset-select-mode --optimize-order --stop-on-win \
  --games 100 --seed-prefix DIAG_PROBE_W_ --seed-start 0 --stake 1 \
  --device cpu --out artifacts/eval_v43_white100.json
```

선택: 상점 검색 A/B(`--device auto`는 CPU로 해석됩니다):

```bash
PYTHONPATH=src "$TORCH_PY" scripts/eval_shop_search.py \
  --checkpoint artifacts/entity_token_v43_p3_psp_seg1.pt \
  --obs-version v11_zero_drop_p2 --device auto --mode both \
  --games 500 --seed-prefix GOLD_BENCH_ --seed-start 0 --stake 8 \
  --out artifacts/eval_v43_shop_search.json
```

학습 예시(선택; 릴리스 체크포인트에서 v43 실행 시작):

```bash
PYTHONPATH=src "$TORCH_PY" scripts/run_v32a_converge.py \
  --preset v43-cpu --start-checkpoint artifacts/entity_token_v43_p3_psp_seg1.pt \
  --start-segment 1 --end-segment 1 --device cpu --eval-device cpu
```

> 학습 산출물은 `artifacts/`(gitignore 대상)에 기록됩니다. 로컬 스모크 테스트는 CPU로 실행하고, GPU 실행은 프리셋/디바이스 설정으로 명시적으로 선택하세요.

---

## 벤치마크 및 평가 규칙

- **고정 시드:** Gold-500은 `GOLD_BENCH_0..499`, White-100은 `DIAG_PROBE_W_0..99`를 사용합니다. 봉인 평가용 `GOLD_HOLDOUT1_`, `SEALED_HOLDOUT*`은 예약되어 있으며 평가 도구가 거부합니다(`docs/UNSEEN_SEED_REGISTRY.md`).
- **안전 게이트:** `softlocks == 0`, `refused_actions == 0`, `max_logit_diff == 0.0`, 유한 출력, 추론 p95 ≤ 100ms SLA.
- **Public-State-Only:** 추론과 탐색은 숨겨진 RNG, 미래 드로우 순서, 미공개 리롤 정보, privileged critic 입력을 받지 않습니다(`privileged=None`).
- **리포트:** 평가 JSON에는 사망 구간, 전략적 다양성, missed-oneshot 진단, 캘리브레이션, SLA 텔레메트리가 포함됩니다.

---

## 로드맵 (Build in Public)

- **Phase 4B (L2-Init):** 분리형 L2-Init 앵커 정규화와 Pure-RL 학습 지속.
- **15-Deck Gold Generalization (incl. Black Deck):** 덱 커버리지 확대와 PLR/FDR 커리큘럼.
- **PLR / 6L Scaling:** 표현/캘리브레이션 게이트 통과 후 우선순위 레벨 리플레이와 더 깊은 Transformer 스케일링.

---

## 라이선스·크레딧·면책

- **코드 라이선스:** MIT — [`LICENSE`](LICENSE)
- **서드파티 고지:** [`NOTICE`](NOTICE) (jackdaw-balatro MIT, BalatroBot v1.5.2 MIT, 외부에서 내려받는 도구 포함)
- **Balatro 비제휴:** Balatro는 LocalThunk가 만들고 Playstack이 배급합니다. 이 프로젝트는 비공식 커뮤니티 연구 프로젝트이며 두 회사와 제휴하거나 승인받지 않았습니다.
- **게임 에셋/소스 미포함:** 이 저장소에는 Balatro 게임 바이너리, 디컴파일된 Lua 소스, 카드 아트, 오디오 등 독점 에셋이 포함되지 않습니다. 라이브 모드를 쓰려면 정품 Balatro 사본이 필요합니다. 벤더링된 `jackdaw-balatro` 시뮬레이터에는 MIT 라이선스 코드와 생성된 게임 규칙/데이터 테이블이 포함됩니다([`NOTICE`](NOTICE) 참고).
- **기여:** [`CONTRIBUTING.md`](CONTRIBUTING.md)를 참고하세요. 보안 문제는 GitHub 비공개 보안 자문 또는 저장소 관리자에게 알려주세요.
