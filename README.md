# balatro-fsd

**Entity-Token Transformer**와 **순수 물리 기반 Rust 시뮬레이션·솔버·탐색(Lookahead) 엔진**으로 구축한 발라트로(Balatro) 강화학습 및 자율주행(FSD) 모노레포입니다.
전체 로드맵·기준선·실험 규격은 [`MASTER_PLAN.md`](MASTER_PLAN.md) (`v3.0`)를 참조하세요.

## Project Vision & Goals

1. **Pure-RL Gold Stake 마스터리**: 사람의 전략 휴리스틱이나 숨겨진 정보 없이 **공개 상태(Public-State-Only) + 순수 강화학습**만으로 **15개 덱 × 8개 스테이크 단일 체크포인트 Gold Stake 마스터리**(`50%+ → 70~80%+ → 90%+`)를 달성합니다. 사전 고정된 봉인 평가 시드, 재현 가능한 단일 진입점, 그리고 `softlock 0 / refused 0 / p95 ≤ 100ms` 안전 게이트를 엄수합니다.
2. **전략적 다양성의 즐거움**: 단일 메타 빌드에 고착되지 않고, 시드와 상황에 맞춰 **모든 조커 시너지 · 스펙트럴 · 행성 · 타로 카드**를 폭넓게 시도·구사해 매 판 새로운 빌드와 예상치 못한 콤보가 터지는 Balatro 본연의 로그라이크 재미를 추구합니다.
3. **켜놓고 보기 좋고, 재미있고, 플레이에 영감을 주는 라이브 경험**: 조커·소모품을 가리지 않는 **동적 3-Zone 상단 바**, 실시간으로 부드럽게 출렁이는 **승률 Eval Bar**(레드→골드→에메랄드 연속 색상, `±5%p` 급변 시 `Δ` 강조), `[F5]` **`FSD ↔ HINT ↔ AUTO-PILOT`** 전환, Balatro 고유 팔레트와 **Sticky Decision**(1·2순위 추천 깜빡임 없음)으로 관전의 재미와 직접 플레이에 영감을 주는 AI 파트너 경험을 제공합니다.
4. **투명한 과학적 자가 검증**: 입력(Zero-Drop) → 신경망 내부(Readout Collapse·신규 피처/H3 활용도 자동 염색) → 확률 보정(`val_ece_pwin_g`) → 라이브 실행(Real-Pipe E2E)까지 전 구간이 막히지 않고 실제로 학습·작동하는지 수치로 자동 검증합니다.

## Core Principles

1. **Pure Physics (솔버·RL 순수 경로 전략 휴리스틱 0건)**: `crates/balatro-solver`, `lookahead.rs`, `live_order.rs`, `hybrid_env/*`, `closed_loop*`는 점수 계산, `218-subset` 피처 추출, 조커·카드 순서 최적화(`optimize_order`), 결정론적 `K=4` 덱 프로브, 1~2-ply Lookahead 등 순수 물리·인프라만 담당하며 모든 전략 의사결정은 신경망이 수행합니다 (`scripts/verify_solver_signoff.py` `STATIC_GATE=PASS`, 위 RL/순수 경로까지 스캔 확장). 레거시 HTTP sidecar/CLI의 `heuristic.rs`(`HeuristicStrategy`)는 Cargo feature `legacy-heuristic`(기본 OFF, `_native` 빌드 제외, `fixtures_parity`/레거시 테스트는 ON) 뒤에 격리되어 있고, pointer_v1 물리 관측·lookahead가 쓰는 `action_helpers.rs`의 discard/target 헬퍼는 bit-exact 보존을 위해 상시 컴파일됩니다.
2. **Public-State-Only Contract**: 학습·평가·탐색 전 구간에서 실게임 공개 전역 상태(`G`)로 얻을 수 있는 정보만 사용합니다. face-down 카드/조커 및 Stone Card 숨김 속성은 마스킹되며, 미공개 드로우 순서·내부 RNG·미래 리롤/팩 결과 조회를 금지합니다.
3. **`jackdaw-balatro` 0-diff 의존 (내부 vendor 스냅샷)**: 루트 `Cargo.toml`이 `jackdaw-core` 및 `jackdaw-data`를 `vendor/jackdaw-balatro/crates/...` 경로 의존성으로 참조합니다. `vendor/jackdaw-balatro`는 고정 커밋(`8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975`)의 읽기 전용 upstream 스냅샷이며(상세 메타데이터는 `vendor/jackdaw-balatro/UPSTREAM.md`), upstream 바이트는 수정하지 않습니다. 향후 vendored crate 변경·업그레이드는 별도 기능별 커밋과 물리/bit-exact 검증을 함께 수행합니다.
4. **Safety / Panic Isolation**: `Cargo.toml` release profile은 `panic = "unwind"`를 유지합니다(worker `catch_unwind` panic 격리/`upstream_panic_resets` 필수). `softmax`/KL/HL-Gauss/GAE는 fp32를 유지하며 `policy_math` masked 헬퍼는 `.float()`를 내부 강제합니다.
5. **Sealed Holdout / Postmortem**: `SEALED_HOLDOUT*`/`GOLD_HOLDOUT*` 시드 prefix는 postmortem 사이드카 저장(`build_postmortem_record`/`write_postmortem_record`, `eval_token_transformer.py --save-postmortem`)에서 차단됩니다. Postmortem은 diagnostic-only이며 학습/탐색 입력으로 사용하지 않습니다.
6. **Lexicographic Optimization & Tie-Breaker**: 1순위 목적함수는 순수 Ante 8 승리(`+1.0`)로 탐사의 순수성을 유지합니다. 무한 탐사로도 유일해가 결정되지 않는 동률 구간(특히 `P(Win)=0` 패배 구간)에는 2순위 tie-breaker를 명시적으로 설계해 자폭/패닉 매도를 차단하며, 모든 tie-breaker는 (a) 지배성 불변(`ε << 1`), (b) 할인율(`gamma`) 방향 일치(조기 사망 유인 0인 음수 패널티 우선), (c) 비해킹성(분모 축소 착시 불가) 3조건을 충족해야 합니다. 학습 보상에는 `cSell` 페널티를 두지 않아(보상 항 0) Verdant Leaf/Luchador/Diet Cola/Invisible Joker 등 정당한 전투 매각을 억제하지 않습니다.
7. **Metric & Reward Red-Team Rule**: 새 보조 지표·보상을 도입하기 전에 직전 행동(조커 매도 등)으로 분모를 줄여 `1.0` 착시를 만들 수 있는지 먼저 검증합니다. 전투 노력 진단은 `effort_current` 단독 사용을 금지하고 블라인드 진입 스냅샷 기준 `final_hand_effort_retained` + `joker_count_drop` + `final_blind_score_ratio`를 함께 확인하며, 학습 보상은 라운드 전체 비율 기반 음수 패널티 `-coef * (1 - clamp(chips/required, 0, 1))`만 사용합니다. `cSell`/`dignity_guard`는 승격 차단기(일괄 `block`)가 아닌 **읽기 전용 진단 청진기(`warn` 권장)**로만 운용합니다.
8. **Theory-First & Safe Migration**: 기존 코드 제약(예: HL-Gauss `v_min=0.0`, 레거시 heuristic 혼재) 때문에 양수 패배 보너스·문서 스코프 축소 같은 우회안으로 타협하지 않습니다. 이론에 맞게 코드를 수정하되 체크포인트 메타데이터 명시, 안전 전환(`reproject_hl_gauss_value_head`, Cargo feature 격리), 수치 단위 테스트를 항상 세트로 구현합니다.
9. **Promote Validated Flags to Default**: 신규 실험 플래그는 1세대 실전 검증 전까지만 opt-in으로 두고, 우위가 증명되면 즉시 표준 기본값(`STANDARD_DEFAULTS`)으로 승격하며 사장된 구세대 플래그는 과감히 제거합니다.

> 라이브 브릿지(`mods/balatro_fsd_bridge` 레거시 및 standalone `mods/BalatroFSD_Exporter`·`BalatroFSD_HUD`·`BalatroFSD_ActionDispatcher`)는 단일 FSD 코어 위에서 `OperationMode`(`advisor` / `autopilot` / `fsd`)로 실행 권한만 제어합니다.

## System Architecture

```mermaid
flowchart TD
    subgraph PY["Python 계층 (학습 / 평가 / 운영)"]
        DRV["수렴 드라이버 (run_v32a_converge.py / run_v38_pipeline.py, segment_runner.py)"]
        TRN["PPO 학습 및 평가 (train_token_ppo.py, eval_token_transformer.py, eval_shop_search.py)"]
        MDL["PyTorch 모델 (token_model.py: EntityTokenTransformer, pointer_v1, SubsetScorerHead)"]
        DRV --> TRN
        TRN --> MDL
    end

    subgraph FFI["PyO3 FFI 경계 (balatro-py)"]
        SO["_native.abi3.so (GIL 해제, Zero-Copy NumPy 버퍼 교환)"]
    end

    subgraph RS["Rust 네이티브 계층 (crates/)"]
        INF["balatro-infer (HybridVecEnv, EvalArena, lookahead.rs, live_order.rs, action_helpers.rs; legacy server.rs/heuristic.rs behind legacy-heuristic feature)"]
        SLV["balatro-solver (types.rs, combat.rs, discard.rs, boss.rs, physics_probe.rs, fallback.rs)"]
        COR["balatro-core (rules.rs, action_map.rs, token_encoder.rs, extract.rs, pointer.rs, privileged.rs)"]
        INF --> SLV
        INF --> COR
        SLV --> COR
    end

    ENG["jackdaw-balatro (jackdaw-core, jackdaw-data, vendored path snapshot at vendor/jackdaw-balatro)"]

    TRN <--> SO
    SO <--> INF
    COR --> ENG
    SLV --> ENG
    INF --> ENG
```

**한 스텝 실행 흐름 요약**
- **학습 1-pass (Async PPO)**: `HybridVecEnv`가 GIL 밖에서 병렬 스텝·물리 피처·토큰을 Zero-Copy NumPy 버퍼(`shared_ring.py`)로 기록하면, Python이 `EntityTokenTransformer` 1-pass와 활성 행 슬라이싱 `SubsetScorerHead`로 PPO 업데이트를 수행합니다.
- **추론 Lookahead (배치 평가)**: `EvalArena`가 현재 공개 상태에서 `lookahead.rs`로 Combat Phase 0(`M=4, K=16 CRN`) 또는 1~2-ply 결정론적 Shop 후보들의 후계 토큰을 배치 생성하고, PyTorch가 공개 Critic `value_head`로 일괄 재랭킹합니다.
- **원본 엔진 분리**: `balatro-core`가 `vendor/jackdaw-balatro`의 고정 커밋 스냅샷(`jackdaw-core`, `jackdaw-data` path dependency)을 연결해 스코어·상태 전이를 비트 정확하게 실행합니다. Vendored upstream 바이트는 불변이며 변경 시 별도 기능별 커밋과 물리/bit-exact 검증이 필요합니다.

## Repository Layout

| 경로 | 역할 |
|---|---|
| `crates/balatro-core` | 스키마(`schema.rs`), 룰 단일 진실 공급원(`rules.rs`), 매크로/포인터 해석(`action_map.rs`), 공개 상태 추출·마스킹(`extract.rs`), 토큰 인코더(`token_encoder.rs`), 포인터 마스크(`pointer.rs`), 학습 전용 특권 Critic 피처(`privileged.rs`) |
| `crates/balatro-solver` | 얇은 facade `lib.rs` + 7개 순수 물리 모듈(`types.rs`, `combat.rs`, `discard.rs`, `boss.rs`, `physics_probe.rs`, `fallback.rs`, `order_opt.rs`), `oracle_signoff` 5/5 검증 |
| `crates/balatro-infer` | 병렬 `HybridVecEnv`(`hybrid_env/`), 배치 평가기 `EvalArena`(`eval_arena/`), Combat/Shop 탐색 엔진(`lookahead.rs`), 공개 상태 조커 순서(`live_order.rs`), RL/physics 공용 discard/target 헬퍼(`action_helpers.rs`), 레거시 HTTP 사이드카(`server.rs`)·`heuristic.rs`는 `legacy-heuristic` feature(기본 OFF) 뒤에 격리 |
| `crates/balatro-py` | PyO3 `cdylib` (`_native` → `src/balatro_fsd/_native.abi3.so`), Zero-Copy 버퍼 및 15개 표준 덱 `deck`/`back` 바인딩 |
| `vendor/jackdaw-balatro/` | 고정 커밋(`8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975`) `jackdaw-balatro` 읽기 전용 스냅샷(`jackdaw-core`, `jackdaw-data` 및 tests/docs/third_party 포함, `UPSTREAM.md` 참조). 업스트림 바이트 수정 금지 |
| `src/balatro_fsd/` | `training/` 하위 Python 미러 인코더(`token_encoder.py`), 모델(`token_model.py`), 온라인 PPO/체크포인트(`token_online.py`), 공용 수렴 드라이버(`segment_runner.py`), 2-slot 비동기 링 버퍼(`shared_ring.py`), 및 `eval/`·`bridge/`·`review/`·`strategy/` 모듈 |
| `scripts/` | 현행 30개 Python 스크립트: 학습/드라이버(`train_token_ppo.py`, `run_v32a_converge.py`, `run_v38_pipeline.py`, `run_v41.py`, `run_v42.py`, `run_v31c_converge.py` 레거시), GRVC/ExIt/Postmortem(`calibrate_pwin_grvc.py`, `review_lost_games.py`, `review_pure_rl.py`, `audit_exit_dataset.py`, `inspect_postmortem.py`, `probe_postmortem_solvability.py`, `eval_closed_loop_search.py`), 평가/감사(`eval_token_transformer.py`, `eval_shop_search.py`, `compare_checkpoints.py`, `audit_gold_losses.py`, `audit_csell_value_gap.py`, `audit_score_ratio_tie_tau.py`, `audit_resolver_ceiling_pointer.py`, `bench_closed_loop_pool.py`), 검증/CI(`verify_batch_a_physics.py`, `verify_r1_r2_audit.py`, `verify_solver_signoff.py`, `verify_bit_exact_256x128.py`, `verify_luajit_oracles.py`, `verify_sim2sim_diff.py`, `ci_lint_changed_lines.py`), 운영(`run_balatrobot_agent.py`, `run_companion_receiver.py`) |
| `tests/unit/` | 167개 단위 테스트 모듈 (스키마·Lua 패리티·인코더·포인터·Zero-Drop 계약·핫패스 동등성·fp32 boundary·R2 Lookahead·All-Deck·fighting-spirit·V42/V43·승격 게이트·Win11 standalone/S3 TCP/FSM 회귀 등) |
| `configs/` | 보상·하이퍼파라미터 설정 JSON (`v15*`, `v16*` 등 보존) |
| `mods/` | Windows 라이브 모드: 활성 `BalatroFSD_Exporter/`·`BalatroFSD_HUD/`·`BalatroFSD_ActionDispatcher/` (Pure Lovely `lovely.toml` + SMODS-free Lua) 및 레거시 `balatro_fsd_bridge/` (`advisor` / `autopilot` / `fsd`) |
| `docs/BACKLOG.md` | 우선순위·중요도·영향도 Top-16 마스터 로드맵, 기술부채 및 완료 커밋 추적 |
| `MASTER_PLAN.md` | 프로젝트 전체 로드맵(`Stage A–D`), 기준선, 불변 원칙 단일 진실 공급원(`v3.0`) |

## Observation & Model Summary

| 관측 버전 | `GLOBAL` 차원 | `group_flat` 차원 | 설명 |
|---|---:|---:|---|
| `v7` | `186` | `666` | 49토큰 기본 엔티티 레이아웃(레거시 호환) |
| `v8_physics` | `190` | `825` | 물리 관측 v2 (`K=4` 덱 프로브, 보스·핸드레벨·덱요약 확장, key-visible context) |
| `v9_all_deck` | `211` | `825` | `v8_physics` + 15개 표준 덱 one-hot(`[190..205]`) + 덱 물리 규칙 스칼라 6종(`[205..211]`) |
| `v10_zero_drop` | `211` | `1497` | `v9_all_deck` + F2 조커 공개 어빌리티(28d, `jokers`/`shop`/`pack`), F3 팩 조커 기능 스탯(5d), F8 Orbital Tag `orbital_hand`(3d) |
| `v11_zero_drop_p2` | `252` | `1497` | `v10_zero_drop` + F6 라운드/사용 스칼라(7d) + F10 `last_tarot_planet` one-hot(34d: 22 Tarot + 12 Planet) |

- **모델 (`src/balatro_fsd/training/token_model.py`)**: `4L d=256 EntityTokenTransformer` (legacy v31/v32 기준 `state_dict` 기본 `165`키, `play_score_prior` 포함 시 `166`키; `aux_survival_head`/`p_win_calib_head`/physics-skip 및 v42/v43 `use_v42_layer_fused_pma`/`use_v43_phase_routed_pma`/`v43_val_l3_grad_scale`/`use_v43_combat_macro_gate` 등 선택 모듈은 활성화 시 키/동작 추가, 상수 버퍼 `persistent=False`).
- **정책 헤드**: **`pointer_v1`** (17-way Action Type + 49-token Entity Pointer + Autoregressive Hand-Card Target Pointer) + **`SubsetScorerHead`** (`10-dim` 순수 물리 Play/Discard 서브셋 선택 + `play_score_prior`). Calibrated win 확률은 `p_win_calib_head`(`--use-p-win-head`, `p_win_prob`)가 담당하고 `p_win_head`(`p_win_logit`)와 구분합니다.
- **Fighting-spirit 기본값 (v38h 승격)**: v38h seg7 `PROMOTE` 판정에 따라 `FIGHTING_SPIRIT_DEFAULTS`가 표준 기본값으로 승격됨 — `--loss-terminal-score-coef=0.01`, `--value-v-min=-0.1`, `--critic-warmup-updates=2`, `--score-ratio-tie-tau=0.03`. 각 값은 명시적 CLI override로 조정 가능(`0.0`, `0.0`, `0`, `0.15` 등)하며 checkpoint support 전환은 metadata 검증을 거침.

## Quickstart

`TORCH_PY` 환경 변수는 PyTorch + `balatro_fsd._native`가 설치된 Python 인터프리터 경로를 가리킵니다(개인 절대경로를 문서/코드에 하드코딩하지 않음). 전체 `tests/unit` discovery는 `torch`/`numpy`가 필요하므로 `"$TORCH_PY"`를 사용합니다.

### Build (`_native.abi3.so`)

```bash
# Release 빌드 (학습 프로세스 0개 확인 후 실행)

# macOS (필수: Python.framework 하드링크 방지 및 dynamic_lookup 적용)
# _native 기본 빌드는 legacy-heuristic feature OFF (전략 휴리스틱 미포함)
PYO3_PYTHON="$TORCH_PY" \
RUSTFLAGS="-C link-arg=-undefined -C link-arg=dynamic_lookup" \
cargo build --release -p balatro-py --features pyo3/extension-module
cp target/release/lib_native.dylib src/balatro_fsd/_native.abi3.so

# Linux: target/release/lib_native.so -> src/balatro_fsd/_native.abi3.so
# cargo build --release -p balatro-py --features pyo3/extension-module
# cp target/release/lib_native.so src/balatro_fsd/_native.abi3.so

# PGO 빌드 스크립트 (학습 프로세스 0개일 때만; TORCH_PY 사용)
# scripts/build_native_pgo.sh
```

### Verify & Test

```bash
# Rust 정적 검사 · 전체 테스트 · 5계층 Oracle sign-off
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
# 레거시 heuristic feature ON (fixtures_parity, legacy sidecar/CLI)
cargo clippy --workspace --all-targets --features legacy-heuristic -- -D warnings
cargo test --workspace --features legacy-heuristic
cargo test -p balatro-solver --test oracle_signoff

# Python 단위 테스트 및 검증 스크립트 (CPU-only)
PYTHONPATH=src "$TORCH_PY" -m unittest discover -s tests/unit
PYTHONPATH=src "$TORCH_PY" scripts/verify_batch_a_physics.py
PYTHONPATH=src "$TORCH_PY" scripts/verify_r1_r2_audit.py
PYTHONPATH=src "$TORCH_PY" scripts/verify_solver_signoff.py
PYTHONPATH=src "$TORCH_PY" scripts/verify_bit_exact_256x128.py --so src/balatro_fsd/_native.abi3.so --out artifacts/bitexact.json
```

### Train (수렴 드라이버 / v38 파이프라인 예시)

```bash
# v38g 연장 등 세그먼트 수렴 (segment_runner 기반)
PYTHONPATH=src "$TORCH_PY" -u scripts/run_v32a_converge.py \
  --start-segment 13 --end-segment 18 --start-checkpoint artifacts/<checkpoint>.pt

# GRVC -> Pool Reanalyze -> GISE train 원샷 파이프라인 (시드 창/preset 일관 전달)
PYTHONPATH=src "$TORCH_PY" -u scripts/run_v38_pipeline.py \
  --checkpoint artifacts/<checkpoint>.pt --run-name v38g \
  --preset v38c-cpu --seeds-start 6000 --num-seeds 2000 \
  --exit-seed-max-index 7999 --audit-exit-dataset
```

### Evaluate & Postmortem

```bash
# Lookahead OFF 단일 평가 (pointer_v1; 선택적 postmortem sidecar)
PYTHONPATH=src "$TORCH_PY" scripts/eval_token_transformer.py \
  --checkpoint artifacts/<checkpoint>.pt \
  --obs-version v9_all_deck \
  --policy-head-mode pointer_v1 \
  --subset-select-mode \
  --optimize-order \
  --stop-on-win \
  --games 500 --seed-prefix GOLD_BENCH_ --stake 8 \
  --save-postmortem artifacts/postmortem.jsonl.gz

# 결정론적 1~2-ply Shop Lookahead A/B 평가
PYTHONPATH=src "$TORCH_PY" scripts/eval_shop_search.py \
  --checkpoint artifacts/<checkpoint>.pt \
  --obs-version v9_all_deck \
  --subset-select-mode \
  --optimize-order \
  --stop-on-win \
  --mode both \
  --games 500 --seed-prefix GOLD_BENCH_ --stake 8

# Postmortem 진단 (4종 물리 노력 지표: final_blind_score_ratio,
# final_hand_effort_current, final_hand_effort_retained, joker_count_drop)
PYTHONPATH=src "$TORCH_PY" scripts/inspect_postmortem.py artifacts/postmortem.jsonl.gz --verify-replay
PYTHONPATH=src "$TORCH_PY" scripts/probe_postmortem_solvability.py artifacts/postmortem.jsonl.gz \
  --checkpoint artifacts/<checkpoint>.pt --out artifacts/postmortem_probed.jsonl.gz
```

## Windows 11 Quick Start

Windows 11에서는 멱등(idempotent) PowerShell 설치 스크립트 하나로 CLI 도구, 저장소 동기화, Balatro 모드(Lovely Injector / Steamodded / BalatroBot), Python 3.14 `.venv`, PyTorch(CUDA/CPU 자동), `_native.pyd`, GitHub Release 체크포인트 SHA-256 검증, Zero-Shell HUD까지 구성합니다. 자세한 어댑터/트러블슈팅은 [`docs/WINDOWS11_BALATROBOT_ADAPTER.md`](docs/WINDOWS11_BALATROBOT_ADAPTER.md)를 참고하세요.

```powershell
# 비공개 저장소: 먼저 clone한 뒤 저장소 루트에서 실행
git clone https://github.com/<owner>/balatro-fsd.git
cd balatro-fsd
powershell -ExecutionPolicy Bypass -File .\scripts\win11\install.ps1

# 공개 저장소 one-liner 템플릿 (<owner>를 실제 소유자로 교체)
powershell -ExecutionPolicy Bypass -c "irm https://raw.githubusercontent.com/<owner>/balatro-fsd/main/scripts/win11/install.ps1 | iex"

# 변경 없이 실행 계획만 확인 (-DryRun)
powershell -ExecutionPolicy Bypass -File .\scripts\win11\install.ps1 -DryRun
```

- 옵션: `-Repo <git-url>`, `-InstallDir C:\dev\balatro-fsd`, `-ReleaseTag <tag>`, `-Profile <dev|standalone>`, `-LovelyLoaderDll`, `-ReplaceLovely`, `-SkipMods`, `-RebuildNative`.
- 체크아웃 밖에서 실행할 때는 `-Repo https://github.com/<owner>/balatro-fsd.git`를 함께 전달하세요(기본 클론 경로 `C:\dev\balatro-fsd`).
- 모든 설치 레이어는 이미 유효한 설치가 존재하면 건너뛰며, `git pull --ff-only`는 작업 트리가 깨끗할 때만 수행합니다.
- 시작 순서: pinned 모드 설치(Lovely v0.10.0 → dev 프로필 시 Steamodded 26.1223.0 → BalatroBot v1.5.2 → Lua Exporter/HUD/ActionDispatcher) → Balatro 실행 → (dev 프로필) `scripts\win11\start_balatrobot_server.ps1`로 pinned `balatrobot==1.5.2` 서버 시작 및 JSON-RPC `health` 확인 → `scripts\win11\preflight_win11.py --profile {dev,standalone}` 원클릭 사전 점검 → FSD 에이전트/HUD 실행.
- 원클릭 사전 점검: `python scripts\win11\preflight_win11.py --profile {dev,standalone} --json-out artifacts\preflight.json` (`_native.pyd`/체크포인트 SHA-256·로드/`obs_version`, torch/numpy/CUDA 보고, Steam 1.0.1 anchor 검증, BalatroBot/Steamodded/Lovely/Exporter/HUD 버전 정렬, loopback TCP 포트; blocking 실패 시 exit 1, 진단용 `--allow-blocking-failures`만 exit 0).
- 상태 소스 & 액션 백엔드: `scripts/run_balatrobot_agent.py --state-source exporter|balatrobot --action-backend balatrobot|lua` (CLI 기본 `balatrobot`; exporter 실패 시 `--exporter-fallback-balatrobot` 기본 ON으로 안전 fallback; S3 `--action-backend lua`는 `mods/BalatroFSD_ActionDispatcher/` + `src/balatro_fsd/bridge/action_dispatcher.py` + `live_runner.py` 기반 TCP NDJSON 16-action 디스패치 지원, `16a384c`). 양방향 TCP/Lua 버스(`_G.BALATRO_FSD_BUS` SPSC ring, duplex TCP pump)와 deadlock-free HUD/Agent FSM, Steam 잔존 프로세스/데드 소켓 정리 로직이 통합되어 있습니다(`2e2257c`). HUD/Zero-Shell 자동 실행(`launch_agent.vbs`, HUD `F10`/auto-sync)은 `fsd_hud_config.json`의 `state_source`(기본 `exporter`, `exporter_port` 기본 47830)를 일관되게 전달하며 `--state-source balatrobot`으로 명시 변경 가능합니다. `start_balatrobot_agent.ps1`은 기본 single-run(`auto_restart` 꺼짐)이며 자동 재시작은 `-AutoRestart` 명시 시에만 켜집니다(`-NoAutoRestart` 호환 유지).

| 확인/설치 항목 | 동작 |
|---|---|
| CLI 도구 | `git`, `uv`, `cargo`/`rustc` 누락 시 `winget install` 실행 (`-DryRun`에서는 정확한 명령만 출력). `gh`는 선택 사항이며 없어도 Release API는 HTTPS REST로 동작 |
| 저장소 | `balatro-fsd` 체크아웃 내부면 clean 시 `git pull --ff-only`, 아니면 `-Repo`를 `-InstallDir`로 clone |
| Balatro 경로 감지 | `HKCU:\Software\Valve\Steam` + `libraryfolders.vdf` 스캔, fallback `C:\Program Files (x86)\Steam\steamapps\common\Balatro` |
| Lovely Injector | `ethangreen-dev/lovely-injector` **v0.10.0** 고정 asset과 `winmm.dll` SHA-256 검증 후 원자적 설치(기존 hash 불일치 시 pinned 재설치) |
| Steamodded | `Steamodded/smods` **26.1223.0** (commit `980e526…`) clone 후 commit/version 검증해 설치 |
| BalatroBot | `coder/balatrobot` **v1.5.2** (commit `9052d76…`) clone 후 commit 검증해 설치, 서버는 pinned `balatrobot==1.5.2` + healthcheck |
| BalatroFSD 모드 | `mods/BalatroFSD_Exporter` + `mods/BalatroFSD_HUD`를 `%APPDATA%\Balatro\Mods\`에 설치; manifest id/version 검증에 더해 소스 파일 크기/SHA-256을 비교해 manifest 버전이 같아도 변경된 Lua/파일을 갱신하고 동일 파일은 건너뜀 |
| Python / PyTorch | `scripts/win11/bootstrap_win11.py`가 `uv venv --python 3.14` + pinned `torch==2.16.0`(CUDA `cu132`/CPU) + `numpy==2.5.4` 설치 후 버전 재검증 |
| `_native.pyd` | Release prebuilt `_native.pyd` + `SHA256SUMS.txt` 우선 다운로드/ SHA-256·PE 검증/ 원자적 설치. 로컬 `cargo build`는 명시적 선택 또는 Release prebuilt 경로가 없거나 검증 실패(`ok/up_to_date` 아님)하고 로컬 소스가 Release보다 새로우며 `cargo`가 있을 때만 fallback. 네이티브 갱신은 Balatro 재시작 후 적용 |
| Release `.pt` + `.sha256` | 최신(또는 `-ReleaseTag`) 릴리스를 조회해 `<ckpt>.pt`와 `<ckpt>.pt.sha256`을 검증·원자적 설치; non-empty SHA-256 없으면 해당 경로 ERROR 거부·미설치(launcher 로컬 fallback은 companion `.pt.sha256` 검증된 `.pt`만 허용) |
| Zero-Shell HUD | 검증된 체크포인트 경로로 `scripts/win11/setup_zero_shell.py` 실행 (`BalatroFSD_HUD` + 자동 실행 설정) |
| 자동 동기화/런처 | HUD 로드 시 `scripts/win11/sync_and_launch_live.ps1`를 숨김 백그라운드 실행(기본 ON, `auto_sync_launch: false`로 opt-out): clean 시 `git pull --ff-only`; 기존 `_native.pyd`가 빠른 로컬 검증을 통과하면 `native_updater.py`를 백그라운드로 시작하고 에이전트 실행 전 최대 30초(유한 대기) 완료를 기다리며, 초과/정체 시 updater를 중지하고 검증된 기존 native로 안전하게 계속; 기존 native가 없거나 검증 실패하면 동기 updater + legacy native gate. updater는 Release prebuilt `_native.pyd`+`SHA256SUMS.txt` 우선 검증·원자적 설치, mod 변경 파일 atomic sync, Release `.pt`+`.sha256` 동기화(오프라인/검증 실패 로그 시 companion `.pt.sha256`으로 검증된 로컬 `.pt`만 fallback), Release prebuilt 경로가 없거나 검증 실패하고 로컬 소스가 Release보다 새로우며 `cargo`가 있을 때만 `HEAD:crates` + `HEAD:vendor/jackdaw-balatro/crates` 결합 해시와 `artifacts\.native_crates_tree` 스탬프를 비교해 조건부 로컬 재빌드, pinned `balatrobot==1.5.2` 서버 healthcheck 후 에이전트 실행, 검증된 companion `.pt.sha256` 없는 로컬 `.pt`는 거부, `artifacts\live_autolaunch.log` 기록. Lua 또는 native가 갱신되면 HUD에 restart 필요 안내(`restart_required=true`)가 표시되며 대기/TTL 경과가 아니라 Balatro 재시작으로 적용됨. `-DryRun`으로 계획만 확인 가능 |

게임 내 HUD 핫키: `F7` Compact/Full 패널 전환, `F8` AI 일시정지/재개, `F9` 자동 새 런 ON/OFF, `F10` Zero-Shell 에이전트 수동 재기동, 패널 헤더를 마우스로 드래그해 위치 이동. `F10` 수동 실행도 repo의 `sync_and_launch_live.ps1`가 있으면 detached WMI로 해당 런처를 호출해 최신 검증 `.pt`/native/mod sync를 거치며, `state_source`/`exporter_port`/`auto_restart`/`repeat_last_run`/`device`/`url`/`delay_ms`/`deck`/`stake`/`start_paused`/`auto_log_rotate` 설정을 런처→에이전트 인자로 보존 전달합니다. 런처 스크립트가 없을 때만 직접/VBS fallback을 사용합니다.
