# Release Distribution & Prebuilt Windows Native Extension

This document describes the release policy for Balatro FSD checkpoints and the
prebuilt Windows PyO3 extension (`_native.pyd`), plus how to run and verify the
release-only native workflow (`.github/workflows/release-native.yml`).

## 1. Distribution Policy

- **Git history stays binary-free**: large `.pt` checkpoints, `artifacts/`, and
  built native extensions are never committed. They are distributed as GitHub
  Release assets (`gh release create <tag> <checkpoint>.pt`).
- **Checkpoints**: `.pt` milestone checkpoints are attached to the GitHub
  Release for the corresponding release tag. Release notes record the `main`
  commit hash, file SHA-256 and size, evaluation metrics, and key flags.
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
  - `CARGO_NET_OFFLINE=true` with `--offline` after `cargo fetch --locked`, so
    the release build itself performs no network access.
- **Checksum format**: `SHA256SUMS.txt` contains exactly one ASCII LF-terminated
  line with two spaces between hash and filename:

  ```text
  <64-character lowercase SHA-256 hex>  _native.pyd
  ```

  This format is directly compatible with `sha256sum -c SHA256SUMS.txt`.

## 2. Workflow Triggers, Jobs, and Permissions

`.github/workflows/release-native.yml` is intentionally release-only:

- **Triggers**:
  - `workflow_dispatch` — manual run; produces downloadable Actions artifacts
    only and **never** uploads to a GitHub Release.
  - `push` tags matching `v*-release-*` or `v39*` only.
  - No `pull_request`, branch `push`, or schedule triggers. Normal pushes and
    pull requests do not start Windows/macOS runners, never modify releases, and
    no auto-upload occurs on normal push/PR.
- **Jobs**:
  1. `build-windows-native` (`windows-latest`, `permissions: contents: read`):
     checks out the repository without persisted credentials, sets up Python
     3.14 x64 and Rust stable (`x86_64-pc-windows-msvc`), enforces baseline
     x86-64 flags/config, runs `cargo fetch --locked`, builds `_native.pyd`
     offline, verifies the PE x86_64 machine, `PyInit__native` marker,
     `abi3-py312`, and `heuristic-v3` count == 0, copies the result to
     `src/balatro_fsd/_native.pyd` and `dist/windows-x86_64/_native.pyd`, writes
     `dist/windows-x86_64/SHA256SUMS.txt`, and uploads both files as the
     `balatro-fsd-native-windows-x86_64` Actions artifact.
  2. `attach-release-assets` (`ubuntu-latest`, only when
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
# 1. Create the release and attach checkpoints manually (never auto-created).
gh release create <tag> artifacts/<checkpoint>.pt --title "<tag>" --notes "<release notes>"

# 2. Push the release tag (matches v*-release-* or v39*), or trigger the
#    workflow manually for artifact-only builds:
#    Actions -> "Release Native (Windows x86_64)" -> Run workflow
```

Release assets for a successfully completed tag run:

- `_native.pyd` (Windows x86_64 MSVC PyO3 abi3 extension)
- `SHA256SUMS.txt`
- existing `.pt` checkpoint assets and release notes

### Verify checksum and install

Download `_native.pyd` and `SHA256SUMS.txt` from the same Release/run and verify
before use. On Windows PowerShell:

```powershell
$line = (Get-Content -Raw .\SHA256SUMS.txt).Trim()
if ($line -notmatch '^([0-9a-f]{64})  _native\.pyd$') { throw "Bad SHA256SUMS.txt format" }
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
line = pathlib.Path("SHA256SUMS.txt").read_text(encoding="utf-8").strip()
expected = re.fullmatch(r"([0-9a-f]{64})  _native\.pyd", line).group(1)
actual = hashlib.sha256(pathlib.Path("_native.pyd").read_bytes()).hexdigest()
assert actual == expected, (actual, expected)
print("SHA-256 OK")
PY
```

The target location inside the repository checkout is
`src/balatro_fsd/_native.pyd` (the macOS/Linux development file is
`src/balatro_fsd/_native.abi3.so`; do not mix platforms).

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
  live stack documented in `docs/WINDOWS11_BALATROBOT_ADAPTER.md`: Lovely
  Injector (`winmm.dll` in the Balatro install directory), Steamodded
  (`%APPDATA%\Balatro\Mods\smods`), and the `coder/balatrobot` **v1.5.2** API
  view, used with the Python 3.14 `.venv`. The one-click launcher resolves
  mods into `%AppData%/Balatro/Mods/`; the release workflow only publishes the
  Python native extension and never bundles mods.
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
