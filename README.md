<div align="center">

# balatro-fsd

**Local Pure-RL Balatro AI — 4L Transformer (~40 ms), 100% Rust Physics Engine (`0.48 ms`), and Real-Time In-Game HUD**

**English** | [한국어](README.ko.md)

[[https://github.com/iamos/balatro-fsd/actions/workflows/ci.yml/badge.svg?branch=main]](https://github.com/iamos/balatro-fsd/actions/workflows/ci.yml)
[[https://img.shields.io/badge/License-MIT-yellow.svg]](LICENSE)
[[https://img.shields.io/badge/Python-3.14-blue.svg]](https://www.python.org/)
[[https://img.shields.io/badge/Rust-1.101-orange.svg]](https://www.rust-lang.org/)

[Key Results](#key-results--why-it-is-not-a-pair-spam-bot) | [HUD Modes](#three-in-game-hud-modes) | [Architecture](#architecture) | [Quick Start](#quick-start) | [Benchmarks](#benchmarks--evaluation-rules) | [Roadmap](#roadmap-build-in-public)

</div>

> [!NOTE]
> Unofficial research project, no Balatro assets included, requires your own legal copy of Balatro.

[<!-- TODO: Add gameplay demo video/GIF -->](https://github.com/user-attachments/assets/dd8d8f35-d6c4-415c-9c92-526f5dd707d5)

A self-contained, local Balatro AI research stack: a Pure-RL entity-token Transformer policy, a deterministic Rust simulator/solver (`jackdaw-balatro`), and a real-time in-game HUD / Windows 11 live agent.
No cloud service, no hidden RNG, no future deck-order leaks.

## Key Results & Why It Is Not a Pair-Spam Bot

| Benchmark | Result |
|---|---:|
| **Red Deck, Gold Stake (500 fixed seeds)** | **28.6% (143/500)** |
| **Red Deck, White Stake (100 fixed seeds)** | **91.0% (91/100)** |
| **Strategic diversity** | **150/150 unique jokers held (135 in wins)**, entropy **0.9177** |
| **Live inference / SLA** | **49.97 ms p95, SLA PASS** (0 softlocks, 0 refused actions, 0 NaN) |
| **Rust `_native` engine parity** | **0.48 ms/step**, **4.35x speedup**, **120-snapshot `max_diff = 0.0`** |
| **Observation/state contract** | **Public-State-Only** — no seed, future draws, hidden shop rerolls, or privileged inputs |

- **Not a Pair-Spam Bot:** the agent uses 150/150 distinct jokers across evaluated runs (135 in winning runs), with high strategic entropy (`0.9177`) instead of collapsing to a single hand or joker pattern.

- **One engine, zero drift:** live scoring, subset generation, and observation encoding are unified on the Rust `_native` engine, and the Python path is validated to `max_diff = 0.0` across 120 snapshots with 4.35x speedup (0.48 ms/step).

- **Live-safe by construction:** inference is public-state only (`privileged=None`), guarded by explicit softlock, refusal, and NaN gates.

## Three In-Game HUD Modes

Cycle modes anytime with <kbd>F5</kbd>: `FSD` -> `HINT` -> `AUTO-PILOT` -> `FSD`.

| Mode | Role | Behavior |
|---|---|---|
| **HINT** | Real-time coaching | Shows card/shop highlights and Top-3 recommended actions with probabilities, **never executes** an action |
| **AUTO-PILOT** | Approval-gated automation | Prepares the Top-1 action, press <kbd>Space</kbd> to confirm (consumed only for valid confirmations, never leaks to the game UI) |
| **FSD** | Fully autonomous | Executes the selected action automatically after the pacing/dwell gate and safety guards pass |

**HUD Hotkeys:** <kbd>F5</kbd> Mode, <kbd>F6</kbd> Pacing, <kbd>F7</kbd> Compact/Full Panel, <kbd>F8</kbd> Pause/Resume, <kbd>F9</kbd> Auto-Restart, <kbd>F10</kbd> Launch Agent.

> [!TIP]
> The HUD is an optional overlay — stay in **HINT** mode if you only want real-time coaching without giving the AI control.
> See [`docs/WIN11_HUD_UX_V2.md`](docs/WIN11_HUD_UX_V2.md) for full controls.

## Architecture

- **Policy / Value:** 4-layer `EntityTokenTransformer` (`d=256`, `pointer_v1`, `SubsetScorerHead`) trained with Pure-RL PPO, S&P, and L2-Init regularization on fixed seeds.

- **Physics / Solver:** Rust `jackdaw-balatro` snapshot, `balatro-solver`, and `balatro-infer` (218-subset scoring, ordering, deck probe, lookahead, closed-loop PIMC), unified behind PyO3 `_native` with `v11_zero_drop_p2`.

- **Live Bridge:** `BalatroFSD_Exporter`, `BalatroFSD_HUD` (Lua), Python Windows agent with joker and played-card order optimization, and BalatroBot JSON-RPC live state.
  <br>Optional `BalatroFSD_ActionDispatcher` is available for the S3 TCP backend (not installed by default).

**Deep-dive docs:** [`docs/BALATRO_DOMAIN_GUIDE.md`](docs/BALATRO_DOMAIN_GUIDE.md), [`docs/PHASE4_LUA_COMPANION_EXPORTER.md`](docs/PHASE4_LUA_COMPANION_EXPORTER.md), [`docs/ZERO_DROP_CONTRACT_NOTES.md`](docs/ZERO_DROP_CONTRACT_NOTES.md).

## Quick Start

### Track A — Windows 11 Quick Start (Live Agent + HUD)

> [!IMPORTANT]
> **Requirements:** Windows 11 x64, PowerShell 5+, Git, [uv](https://docs.astral.sh/uv/), Rust `1.101.0` (installer checks and installs via `winget` if missing), Steam Balatro, and Python 3.14 x64 (created automatically in `.venv`).

**Option 1 — Clone and install (recommended for developers):**

```powershell
git clone [https://github.com/iamos/balatro-fsd.git](https://github.com/iamos/balatro-fsd.git)
cd balatro-fsd
powershell -ExecutionPolicy Bypass -File .\scripts\win11\install.ps1 -Repo iamos/balatro-fsd -DryRun
powershell -ExecutionPolicy Bypass -File .\scripts\win11\install.ps1 -Repo iamos/balatro-fsd
```

**Option 2 — Public one-liner** (run in any folder, defaults to `iamos/balatro-fsd`):

```powershell
powershell -ExecutionPolicy Bypass -c "irm [https://raw.githubusercontent.com/iamos/balatro-fsd/main/scripts/win11/install.ps1](https://raw.githubusercontent.com/iamos/balatro-fsd/main/scripts/win11/install.ps1) | iex"
```

| Profile | Installed by `install.ps1` |
|---|---|
| `dev` (default) | Lovely Injector (`winmm.dll`), Steamodded (`%APPDATA%\Balatro\Mods\smods`), `coder/balatrobot` (`...\Mods\balatrobot`), `BalatroFSD_Exporter`, `BalatroFSD_HUD` |
| `standalone` | Lovely Injector (`winmm.dll`), `BalatroFSD_Exporter`, `BalatroFSD_HUD` only (skips Steamodded/BalatroBot) |

- `BalatroFSD_ActionDispatcher` (`mods/BalatroFSD_ActionDispatcher`) is **not** copied by `install.ps1`.
  <br>Copy it manually only when using the optional S3 TCP Lua backend.

- Use `-LovelyLoaderDll version.dll` if `winmm.dll` conflicts, and `-ReplaceLovely` to replace an existing mismatched loader.

- The installer verifies pinned SHA-256 checksums, downloads the release checkpoint, installs `_native.pyd` when available, configures Zero-Shell HUD (`state_source=exporter`, port `47830`), and writes `.balatro_fsd_install_manifest.json`.

**Typical launch order after install:**

1. Launch Steam Balatro (Lovely Injector loads automatically, `dev` profile loads Steamodded and BalatroBot).

2. Start the pinned BalatroBot server:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\scripts\win11\start_balatrobot_server.ps1
   ```

3. Run preflight with the venv Python:
   ```powershell
   .\.venv\Scripts\python.exe scripts\win11\preflight_win11.py --profile dev --expected-obs-version v11_zero_drop_p2
   ```

4. Start the live agent (replace the checkpoint path with your downloaded release file):
   ```powershell
   .\.venv\Scripts\python.exe scripts\run_balatrobot_agent.py `
     --checkpoint artifacts\entity_token_v43_p3_psp_seg1.pt `
     --device auto --state-source exporter --mode auto
   ```

5. Use the Zero-Shell HUD/launcher or start the agent before the game, then press <kbd>F5</kbd> to cycle `HINT`, `AUTO-PILOT`, and `FSD`.

<details>
<summary><strong>Windows auto-sync, updater, and release details</strong></summary>

- **Auto-sync launcher:** the HUD/Zero-Shell uses `scripts/win11/sync_and_launch_live.ps1` with config keys `auto_sync_launch`, `auto_log_rotate`, and `delay_ms`.
  <br>Logs are written to `live_autolaunch.log` and `fsd_hud_launch.log`.
  <br>Use `-DryRun` to preview actions.

- **Auto-sync behavior:** it waits up to 30 seconds for the agent/server health check.
  <br>A native-binary update writes `restart_required` and the HUD displays `"Native binary updated - applies on next restart"`.
  <br>Use `--no-auto-sync-launch` to disable automatic launch and sync.

- **Native crate tracking:** the launcher tracks `vendor/jackdaw-balatro/crates` state in `.native_crates_tree`.
  <br>Prebuilt release `_native.pyd` and `SHA256SUMS.txt` are preferred, and local `cargo` rebuild is only a logged fallback.
  <br>The release contract also includes companion `.pt.sha256` checkpoint checksums.

- **Tools and health:** `gh` CLI is optional (direct HTTPS REST works without authentication).
  <br>Start the pinned server (`balatrobot==1.5.2`) with `scripts/win11/start_balatrobot_server.ps1` and run `scripts/win11/preflight_win11.py` before live play.

- See [`docs/WINDOWS11_BALATROBOT_ADAPTER.md`](docs/WINDOWS11_BALATROBOT_ADAPTER.md) for detailed Windows troubleshooting and manual mod setup.

</details>

### Track B — macOS / Linux Benchmark Reproduction

> [!NOTE]
> **Requirements:** Python 3.14, Rust `1.101.0` (`rust-toolchain.toml`), Git, `uv` (or `venv` + `pip`).
> CPU-only execution is sufficient for benchmark reproduction.

**1. Setup environment and build `_native`:**

```bash
git clone [https://github.com/iamos/balatro-fsd.git](https://github.com/iamos/balatro-fsd.git)
cd balatro-fsd

uv venv --python 3.14
source .venv/bin/activate
export TORCH_PY="$PWD/.venv/bin/python"

# Linux CPU (same pins as CI)
uv pip install -r requirements-ci.txt
# macOS (PyPI CPU/MPS-capable wheel)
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

**2. Download the verified checkpoint via direct HTTPS (no `gh` login required) and verify SHA-256:**

```bash
mkdir -p artifacts
BASE="[https://github.com/iamos/balatro-fsd/releases/download/model-v43-best-gold](https://github.com/iamos/balatro-fsd/releases/download/model-v43-best-gold)"
curl -fL -o artifacts/entity_token_v43_p3_psp_seg1.pt \
  "$BASE/entity_token_v43_p3_psp_seg1.pt"
curl -fL -o artifacts/entity_token_v43_p3_psp_seg1.pt.sha256 \
  "$BASE/entity_token_v43_p3_psp_seg1.pt.sha256"
(cd artifacts && sha256sum -c entity_token_v43_p3_psp_seg1.pt.sha256)
# macOS: (cd artifacts && shasum -a 256 -c entity_token_v43_p3_psp_seg1.pt.sha256)
# Expected: b5be173a192d83644fb9480d880663374d0e1d6b98a8e1edb603a111d44c7b7b
```

**3. Run fixed-seed evaluations (CPU-safe):**

```bash
# Gold Stake, Red Deck, 500 fixed seeds
PYTHONPATH=src "$TORCH_PY" scripts/eval_token_transformer.py \
  --checkpoint artifacts/entity_token_v43_p3_psp_seg1.pt \
  --obs-version v11_zero_drop_p2 \
  --policy-head-mode pointer_v1 \
  --subset-select-mode --optimize-order --stop-on-win \
  --games 500 --seed-prefix GOLD_BENCH_ --seed-start 0 --stake 8 \
  --device cpu --out artifacts/eval_v43_gold500.json

# White Stake, Red Deck, 100 fixed seeds
PYTHONPATH=src "$TORCH_PY" scripts/eval_token_transformer.py \
  --checkpoint artifacts/entity_token_v43_p3_psp_seg1.pt \
  --obs-version v11_zero_drop_p2 \
  --policy-head-mode pointer_v1 \
  --subset-select-mode --optimize-order --stop-on-win \
  --games 100 --seed-prefix DIAG_PROBE_W_ --seed-start 0 --stake 1 \
  --device cpu --out artifacts/eval_v43_white100.json
```

<details>
<summary><strong>Optional: Shop-Search A/B and Training Smoke Run</strong></summary>

Shop-search A/B (uses explicit `--device auto`, which maps to CPU):

```bash
PYTHONPATH=src "$TORCH_PY" scripts/eval_shop_search.py \
  --checkpoint artifacts/entity_token_v43_p3_psp_seg1.pt \
  --obs-version v11_zero_drop_p2 --device auto --mode both \
  --games 500 --seed-prefix GOLD_BENCH_ --seed-start 0 --stake 8 \
  --out artifacts/eval_v43_shop_search.json
```

Training example (starts a v43 smoke run from the release checkpoint under gitignored `artifacts/`):

```bash
PYTHONPATH=src "$TORCH_PY" scripts/run_v32a_converge.py \
  --preset v43-cpu --start-checkpoint artifacts/entity_token_v43_p3_psp_seg1.pt \
  --start-segment 1 --end-segment 1 --device cpu --eval-device cpu
```

</details>

## Benchmarks & Evaluation Rules

- **Fixed seed namespaces:** Gold-500 uses `GOLD_BENCH_0..499` and White-100 uses `DIAG_PROBE_W_0..99`.
  <br>Sealed holdouts (`GOLD_HOLDOUT1_`, `SEALED_HOLDOUT*`) are reserved and rejected by evaluation tooling (`docs/UNSEEN_SEED_REGISTRY.md`).

- **Safety gates:** `softlocks == 0`, `refused_actions == 0`, `max_logit_diff == 0.0`, finite outputs, and inference latency SLA p95 <= 100 ms.

- **Public-State-Only:** inference and search never receive hidden RNG, future draw order, unrevealed reroll information, or privileged critic inputs (`privileged=None`).

- **Reports:** eval JSONs include failure buckets, strategic diversity, missed-oneshot diagnostics, calibration, and SLA telemetry.

## Roadmap (Build in Public)

- [x] **Phase 4B (L2-Init):** decoupled L2-Init anchor regularization and Pure-RL baseline verification.

- [ ] **Phase 5A (15-Deck Gold Generalization):** multi-deck training across all 15 decks (Base vs. FiLM conditioning).

- [ ] **Representation & Curriculum Scaling:** fixed-anchor L2-Init, PLR boundary-seed replay, search distillation, and deeper Transformer scaling once representation and calibration gates are cleared.

## License, Credits & Disclaimer

- **Code license:** MIT — see [`LICENSE`](LICENSE).

- **Third-party notices:** [`NOTICE`](NOTICE) (jackdaw-balatro MIT, BalatroBot v1.5.2 MIT, and externally downloaded tools).

- **Balatro non-affiliation:** Balatro is created by LocalThunk and published by Playstack.
  <br>This is an unofficial community research project, not affiliated with or endorsed by them.

- **No game assets or source:** this repository does not include Balatro game binaries, decompiled Lua source, card art, audio, or other proprietary assets.
  <br>You must own a legal copy of Balatro to use live mode.
  <br>The vendored `jackdaw-balatro` simulator includes MIT-licensed code and generated game-rule/data tables, see [`NOTICE`](NOTICE).

- **Contributing & Security:** see [`CONTRIBUTING.md`](CONTRIBUTING.md).
  <br>For security issues, open a private security advisory or contact the maintainer via GitHub.
