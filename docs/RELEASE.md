# Release Distribution & Prebuilt Windows Native Extension

This document describes the release policy for Balatro FSD checkpoints and the
prebuilt Windows PyO3 extension (`_native.pyd`), plus how to run and verify the
release-only native workflow (`.github/workflows/release-native.yml`).

## 1. Distribution Policy

- **Git history stays binary-free**: large `.pt` checkpoints, `artifacts/`, and
  built native extensions are never committed. They are distributed as GitHub
  Release assets (`gh release create <tag> <checkpoint>.pt <checkpoint>.pt.sha256`).
- **Checkpoints**: `.pt` milestone checkpoints are attached to the GitHub
  Release for the corresponding release tag together with a companion
  `<checkpoint>.pt.sha256` asset (for example `entity_token_v43_p3_psp_seg1.pt` +
  `entity_token_v43_p3_psp_seg1.pt.sha256`). Release notes record the `main` commit
  hash, file SHA-256 and size (MB), `GOLD_BENCH_0..499`/`WHITE_100` metrics,
  key flags, and Public-State-Only/EMA inference compatibility (`privileged=None`).
  ### Required Release Note Fields

  Every checkpoint release note must record: `main` commit hash, file SHA-256 and
  size (MB), `GOLD_BENCH_0..499` and `WHITE_100` win rates/mean Ante, Strategic
  Play Diversity summary (`strategic_diversity`), key flags, and
  Public-State-Only/EMA inference compatibility (`privileged=None`).

  The companion `<checkpoint>.sha256` file uses standard `sha256sum` format:

  ```text
  <64-character lowercase SHA-256 hex>  <checkpoint>.pt
  ```

  `scripts/win11/bootstrap_win11.py` and `scripts/win11/sync_and_launch_live.ps1`
  prefer the companion `.sha256` asset over free-form release notes, require a
  non-empty verified SHA-256, download to a same-directory temp file, re-verify,
  and atomically replace `artifacts/<checkpoint>.pt`. A missing/mismatched
  checksum fails that checkpoint path clearly instead of installing, moving, or
  accepting an unverified `.pt` (the launcher never labels a checkpoint
  validated without a digest). The background launcher may fall back only to a
  local `artifacts/<checkpoint>.pt` that has a valid companion
  `artifacts/<checkpoint>.pt.sha256` (same strict single-line format); local
  checkpoints without a verified sidecar are refused with a warning.
- **Native extension asset alignment**: every Windows release that ships
  `_native.pyd` must also ship `SHA256SUMS.txt` (exactly one line for
  `_native.pyd`, format below; do not put checkpoint lines in this file—use the
  companion `<checkpoint>.pt.sha256` for checkpoints). Windows bootstrap/launcher prefer this verified
  release prebuilt over a local Rust build. Local `cargo build` is used only
  when explicitly requested (`--rebuild-native` / `--native-source local`) or
  after a logged release-artifact validation failure/absence; it is never a
  silent fallback. The checksum/PE policy is validated again on the Windows
  runner by importing the staged `_native.pyd` before upload.
- **Prebuilt Windows native extension**: `_native.pyd` and `SHA256SUMS.txt` are
  attached to the same existing GitHub Release by the release-native workflow.
  The extension is built from the repository's `vendor/jackdaw-balatro` path
  snapshot and `Cargo.lock` with:
  - `cargo build --locked --release -p balatro-py --features pyo3/extension-module`
  - PyO3 stable ABI (`abi3-py312` in `crates/balatro-py/Cargo.toml`) and crate
    library name `_native`; on Windows MSVC this produces
    `target/release/_native.dll`, renamed to `_native.pyd` for Python import.
  - Python 3.14 x64 from the workflow toolchain (the `abi3-py312` wheel/extension
    ABI also covers CPython 3.12+; the repository requires Python >= 3.14).
  - **Baseline x86-64 CPU only**: `RUSTFLAGS="-C target-cpu=x86-64"` and host
    `x86_64-pc-windows-msvc`. `target-cpu=native` is forbidden in distributed
    release builds (the workflow rejects it in flags and Cargo configs); local
    native PGO builds such as `scripts/build_native_pgo.sh` are for local use
    only and are not redistributed.
  - **No legacy heuristic strategy**: the default build does not enable
    `legacy-heuristic`; the built binary must contain zero occurrences of the
    `heuristic-v3` string (the workflow fails otherwise).
  - **Windows runner import smoke**: after staging `src/balatro_fsd/_native.pyd`,
    the workflow installs pinned `numpy==2.5.4`, sets `PYTHONPATH` to `src`,
    imports `balatro_fsd._native`, and asserts core native exports
    (`hybrid_obs_dim()`, `num_macro_actions()`, `physics_summary_version()`,
    `NativeEvalArena`, `NativeHybridVecEnv`, `physics_summary_json`). Any
    import/smoke failure fails the release build before upload.
  - `CARGO_NET_OFFLINE=true` with `--offline` after `cargo fetch --locked`, so
    the release build itself performs no network access.
- **Checksum format**: `SHA256SUMS.txt` contains exactly one ASCII LF-terminated
  line with a lowercase SHA-256 hex digest, two spaces, and the filename:

  ```text
  <64-character lowercase SHA-256 hex>  _native.pyd
  ```

  Exactly one entry is required with at most a single trailing LF or CRLF line
  terminator; blank/extra lines, lone CR, unknown filenames, uppercase hex, and
  `*` binary markers are rejected consistently by the release workflow,
  `bootstrap_win11.py`, and `sync_and_launch_live.ps1`. This format is directly
  compatible with `sha256sum -c SHA256SUMS.txt`.

## 2. Workflow Triggers, Jobs, and Permissions

`.github/workflows/release-native.yml` is intentionally release-only:

- **Triggers**:
  - `workflow_dispatch` — manual run; produces downloadable Actions artifacts
    only and **never** uploads to a GitHub Release.
  - `push` tags matching `v*-release-*`, `v39*`, or `model-v*` (for example
    `model-v43-best-gold`) only.
  - No `pull_request`, branch `push`, or schedule triggers. Normal pushes and
    pull requests do not start Windows/macOS runners, never modify releases, and
    no auto-upload occurs on normal push/PR.
- **Jobs**:
  1. `build-windows-native` (`windows-latest`, `permissions: contents: read`):
     checks out the repository without persisted credentials, sets up Python
     3.14 x64 and pinned Rust 1.101.0 (`rust-toolchain.toml`,
     `x86_64-pc-windows-msvc`), enforces baseline
     x86-64 flags/config, runs `cargo fetch --locked`, builds `_native.pyd`
     offline, verifies the PE x86_64 machine, `PyInit__native` marker,
     `abi3-py312`, and `heuristic-v3` count == 0, copies the result to
     `src/balatro_fsd/_native.pyd` and `dist/windows-x86_64/_native.pyd`, writes
     `dist/windows-x86_64/SHA256SUMS.txt`, runs the Windows runner import smoke
     on the staged `_native.pyd`, and uploads both files as the
     `balatro-fsd-native-windows-x86_64` Actions artifact.
  2. `attach-release-assets` (`ubuntu-24.04`, only when
     `github.event_name == 'push' && startsWith(github.ref, 'refs/tags/')`):
     requests `permissions: contents: write` **only in this job**, re-checks the
     event/ref/tag pattern in a shell guard, downloads the artifact, verifies
     `SHA256SUMS.txt` plus binary policy markers, then attaches `_native.pyd`
     and `SHA256SUMS.txt` to the **existing** GitHub Release for the tag via
     `gh release upload ... --clobber` using only `secrets.GITHUB_TOKEN`.
- **No auto-create**: the workflow never creates a release. If the release for
  the pushed tag does not exist yet, the attach job fails clearly; create the
  release manually (with its `.pt` assets) and re-run the workflow job. Because
  the tag push trigger runs immediately, creating the release before/pushing
  the tag in one step or re-running after creation are both supported.
- **Manual dispatch**: run from the Actions UI ("Run workflow"); download the
  artifact from the run summary. No release write permission/upload is used.

## 3. Usage and Asset Verification

### Manual / tag flow

```bash
# 1. Create the release and attach checkpoints + companion checksums manually
#    (never auto-created).
gh release create <tag> artifacts/<checkpoint>.pt artifacts/<checkpoint>.pt.sha256 \
  --title "<tag>" --notes "<release notes>"

# 2. Push the release tag (matches v*-release-*, v39*, or model-v*), or trigger
#    the workflow manually for artifact-only builds:
#    Actions -> "Release Native (Windows x86_64)" -> Run workflow
```

Release assets for a successfully completed tag run:

- `_native.pyd` (Windows x86_64 MSVC PyO3 abi3 extension)
- `SHA256SUMS.txt`
- existing `.pt` checkpoint assets + companion `<checkpoint>.pt.sha256` files
- release notes containing the required fields listed in Section 1

### External download without `gh` login (macOS/Linux)

Public release assets can be downloaded directly over HTTPS (no `gh` CLI/login
required). Checkpoint files use their companion `.pt.sha256`; the native
extension uses the single-line native-only `SHA256SUMS.txt`:

```bash
mkdir -p artifacts
BASE="https://github.com/iamos/balatro-fsd/releases/download/model-v43-best-gold"
curl -fL -o artifacts/entity_token_v43_p3_psp_seg1.pt \
  "$BASE/entity_token_v43_p3_psp_seg1.pt"
curl -fL -o artifacts/entity_token_v43_p3_psp_seg1.pt.sha256 \
  "$BASE/entity_token_v43_p3_psp_seg1.pt.sha256"
(cd artifacts && sha256sum -c entity_token_v43_p3_psp_seg1.pt.sha256)
# Expected SHA-256: b5be173a192d83644fb9480d880663374d0e1d6b98a8e1edb603a111d44c7b7b
```

Windows assets (`_native.pyd`, `SHA256SUMS.txt`) are attached to the same
release tag when the release tag matches the release-native workflow triggers.

### Verify checksum and install

Download `_native.pyd` and `SHA256SUMS.txt` from the same Release/run and verify
before use. On Windows PowerShell:

```powershell
$raw = [System.IO.File]::ReadAllText((Resolve-Path .\SHA256SUMS.txt))
if ($raw.EndsWith("`r`n")) { $line = $raw.Substring(0, $raw.Length - 2) }
elseif ($raw.EndsWith("`n")) { $line = $raw.Substring(0, $raw.Length - 1) }
else { $line = $raw }
if (-not $line -or ($line -match '[\r\n]') -or ($line -notmatch '^([0-9a-f]{64})  _native\.pyd$')) {
    throw "Bad SHA256SUMS.txt format"
}
$expected = $Matches[1]
$actual = (Get-FileHash -Algorithm SHA256 -LiteralPath .\_native.pyd).Hash.ToLowerInvariant()
if ($actual -ne $expected) { throw "SHA-256 mismatch" }
Copy-Item -LiteralPath .\_native.pyd -Destination .\src\balatro_fsd\_native.pyd -Force
```

Cross-platform alternatives:

```bash
# Linux/macOS (sha256sum or shasum -a 256; run in the directory with both files)
sha256sum -c SHA256SUMS.txt

# Python
python - <<'PY'
import hashlib, pathlib, re
raw = pathlib.Path("SHA256SUMS.txt").read_bytes().decode("utf-8")
if raw.endswith("\r\n"):
    line = raw[:-2]
elif raw.endswith("\n"):
    line = raw[:-1]
else:
    line = raw
if not line or "\r" in line or "\n" in line:
    raise SystemExit("Bad SHA256SUMS.txt format: expected one line")
match = re.fullmatch(r"([0-9a-f]{64})  _native\.pyd", line)
if match is None:
    raise SystemExit("Bad SHA256SUMS.txt format")
expected = match.group(1)
actual = hashlib.sha256(pathlib.Path("_native.pyd").read_bytes()).hexdigest()
assert actual == expected, (actual, expected)
print("SHA-256 OK")
PY
```

The target location inside the repository checkout is
`src/balatro_fsd/_native.pyd` (the macOS/Linux development file is
`src/balatro_fsd/_native.abi3.so`; do not mix platforms).

### Windows install precedence (native + checkpoint)

1. **Native extension**: prefer the release prebuilt `_native.pyd` verified
   against `SHA256SUMS.txt` (SHA-256 + PE x86_64 `PyInit__native` marker, no
   `heuristic-v3`), staged in a temp file and atomically moved into
   `src/balatro_fsd/_native.pyd`. Local Cargo rebuild is an explicit/logged
   fallback only (`--rebuild-native`, `--native-source local`, or after
   reported validation failure/absence).
2. **Checkpoint**: require release digest metadata or companion
   `<checkpoint>.pt.sha256` (strict single-line `<sha256>  <checkpoint>.pt`)
   verification into `artifacts/<checkpoint>.pt` (temp + re-verify + atomic
   replace). Missing/invalid digest refuses that checkpoint path; local
   `artifacts/*.pt` fallback is accepted only with a verified companion
   `<checkpoint>.pt.sha256` sidecar and logged offline/validation fallback.
3. **Python runtime**: Python 3.14 virtualenv with pinned `torch==2.16.0`
   (CUDA index `cu132` when `nvidia-smi` detects a GPU, otherwise CPU index)
   and `numpy==2.5.4`; bootstrap verifies installed versions and fails on drift.

## 4. Windows 11 Live Integration Context

- The one-click Windows installer/launcher (`scripts/win11/install.ps1`,
  `scripts/win11/bootstrap_win11.py`, `scripts/win11/sync_and_launch_live.ps1`)
  manages the checkout, Python 3.14 `.venv`, Release checkpoint sync with
  SHA-256 verification, and release `_native.pyd`/local rebuild policy.
- Mod installation targets `%APPDATA%\Balatro\Mods\` (also written
  `%AppData%/Balatro/Mods/`): Steamodded lives in `smods\`, and the
  `coder/balatrobot` mod lives in `balatrobot\`. Lovely Injector's `winmm.dll`
  goes in the Balatro install directory. The release-native workflow does not
  bundle or modify these mods.
- The prebuilt `_native.pyd` remains compatible with the pinned Windows 11
  live stack documented in `docs/WINDOWS11_BALATROBOT_ADAPTER.md`:
  - Lovely Injector **v0.10.0** (`winmm.dll` zip SHA-256
    `7f481f984ab8ee633c90ce18220c88a2da8f93ca86b6c3e3ff70a725c05807ab`,
    `winmm.dll` SHA-256
    `6f707d32ff022f155584340bfb19cd93205cb47234e8bec80ccfc747222dfea2`)
    in the Balatro install directory;
  - Steamodded **26.1223.0** (`Steamodded/smods` tag `26.1223.0`, commit
    `980e5264ca22200bc219856d082e51656c1230be`) in
    `%APPDATA%\Balatro\Mods\smods`;
  - `coder/balatrobot` **v1.5.2** (commit
    `9052d76f14723293f6c6b2cecaa791a5c4ae68f3`, PyPI/server pinned
    `balatrobot==1.5.2`) in `%APPDATA%\Balatro\Mods\balatrobot`;
  - repo Lua mods `mods/BalatroFSD_Exporter` and `mods/BalatroFSD_HUD`
    copied to `%APPDATA%\Balatro\Mods\` with manifest id/version checks and
    per-file size/SHA-256 comparison so changed Lua files are refreshed even when
    the manifest version is unchanged (identical files are skipped).
  The one-click launcher resolves mods into `%AppData%/Balatro/Mods/`; the
  release workflow only publishes the Python native extension and never bundles
  mods. Start order: install pinned mods -> start Balatro -> start pinned
  BalatroBot server (`scripts/win11/start_balatrobot_server.ps1`) and wait for
  JSON-RPC `health` -> FSD agent/HUD launcher (which re-checks server health and
  starts the pinned server only if unhealthy).
- The same `.pyd` is intended for offline/zero-build Windows installs; local
  rebuilds remain available for development when crate sources change.

## 5. What Must Be Verified on a Real Windows Runner

This workflow was authored and lint/YAML-validated on CPU-only macOS without
executing the Windows runner. Before relying on a release artifact, verify on
`windows-latest` (or a Windows 11 host):

1. `cargo fetch --locked` followed by `CARGO_NET_OFFLINE=true cargo build ...`
   succeeds with `PYO3_PYTHON` pointing at Python 3.14 x64.
2. The output path is `target/release/_native.dll`, the PE machine is
   `0x8664`, and the staged `_native.pyd` imports as `balatro_fsd._native` in
   the Python 3.14 x64 environment.
3. `heuristic-v3` string count is 0 and `PyInit__native` is present.
4. `SHA256SUMS.txt` matches the uploaded `_native.pyd` byte-for-byte and
   `workflow_dispatch` produces artifacts without attempting a Release upload.
5. A tag push with an existing release attaches both assets with
   `contents: write`; a missing release fails clearly without creating one.
6. The Windows import-smoke step succeeds on `windows-latest` Python 3.14 x64
   with pinned `numpy==2.5.4`, and a deliberately broken `_native.pyd` fails
   the build before upload.
