# Vendored Upstream: jackdaw-balatro

This directory is a pinned, read-only source snapshot of the upstream
`jackdaw-balatro` Rust/Python Balatro engine and simulator. The upstream
project name and repository URL are preserved verbatim in the vendored
`Cargo.toml`, `pyproject.toml`, and `README.md`.

| Field | Value |
|---|---|
| Upstream project | `jackdaw-balatro` |
| Pinned commit | `8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975` |
| Tag / branch at pin | `v1.3.0` / `dev` |
| Import date | 2026-12-28 |
| Import method | `git archive HEAD` of tracked files (exact bytes and file modes) |
| File count / size | 392 files / 12,094,187 bytes (~11.53 MiB) |
| Upstream git tree | `874045dca78a8ff77f6de20d7ae086d803e5bcf6` |
| Local tree manifest | sorted `<sha256>\t<mode>\t<path>` over all 392 files: `779f95006345fd902b4f3f3e458e45732377c3ea2de44d23fe896e7e5f646173` |
| License | MIT (see `LICENSE`, preserved byte-identical) |

## Exclusions

Only upstream tracked files were imported. Local/ignored outputs were not
copied: `.git/`, `target/`, `.venv/`, `runs/`, `__pycache__/`,
`jackdaw/_core.abi3.so`, and other ignored artifacts. No symlinks are present
(391 regular files mode `100644`, 1 executable mode `100755`).

## License and Copyright Notices

- The upstream snapshot is MIT-licensed. The original `LICENSE` file and its
  copyright notice are preserved verbatim at `LICENSE`.
- `third_party/balatrobot/v1.5.2/` is a separately vendored upstream snapshot
  under its own MIT license. Its `LICENSE`, `VENDORED.md`,
  `MANIFEST.sha256` (74 files), `README.md`, and the parent `.gitattributes`
  (`* -text`) are preserved byte-identical. `MANIFEST.sha256` validates all 74
  files.
- No NOTICE, COPYING, or submodule obligations are present upstream.

## Read-Only Integration Rule

Do **not** edit, reformat, or patch any imported upstream file under this
directory. This snapshot is immutable at the pinned commit above.

- Balatro FSD depends on these crates through workspace path dependencies
  (`vendor/jackdaw-balatro/crates/...`).
- Any future change to upstream behavior must be made as a separate,
  feature-specific commit that explicitly updates the pinned snapshot (or
  adds a clearly documented, validated integration layer outside the
  immutable upstream files) together with physics and bit-exact validation.
- Governance and integration guidance for this snapshot lives only in this
  `UPSTREAM.md`; it is not part of the imported upstream bytes.

## Local Integration Patch (Track 2 Rust safety and parity)

This is the documented, feature-specific local integration patch for the
separate commit on `ready/track2-rust-native-batch`. It is required by the
Read-Only Integration Rule above and must not be folded into a generic upgrade
of the pinned snapshot. All other upstream files (including
`third_party/balatrobot/`) remain byte-identical.

Modified files:

- `vendor/jackdaw-balatro/crates/jackdaw-core/src/rebuild.rs`: validate
  `deck_size`/`discard_size` as bounded finite whole numbers, use checked
  addition for the remaining-card count check, and make `take_random` return
  `Option` so a malformed/empty player view returns `RebuildError` instead of
  panicking (Track 2 #9 live `PlayerView` restore overflow panic).
- `vendor/jackdaw-balatro/crates/jackdaw-core/src/snapshot.rs`: missing/null
  `ability.extra` now uses center defaults; number/`$f`/table shape mismatches
  keep safe center defaults; unregistered mod extra keys are ignored while
  known keys stay type-checked (no `static_str` leak); later scoring reads do
  not panic (Track 2 #10). `infer_wheel_flipped` only marks face-down hand and
  discard cards `wheel_flipped` under an active face-down boss or
  `flipped_cards` challenge, preserving known-seen hand cards otherwise
  (Track 2 #3 hidden-card snapshot consistency).
- `vendor/jackdaw-balatro/crates/jackdaw-core/tests/rebuild.rs`: regression
  tests for huge/overflowing `deck_size`/`discard_size` restore returning
  errors without panics.

Validation evidence (CPU-only, repo-relative commands):

- `CARGO_TARGET_DIR=target_track2 CARGO_BUILD_JOBS=4 cargo test
  --manifest-path vendor/jackdaw-balatro/Cargo.toml -p jackdaw-core`:
  **97 passed, 0 failed, 1 ignored**.
- `CARGO_TARGET_DIR=target_track2 CARGO_BUILD_JOBS=4 cargo test -p
  balatro-core -p balatro-solver -p balatro-infer`:
  **275 passed, 0 failed, 8 ignored** (3 packages).
- `CARGO_TARGET_DIR=target_track2 CARGO_BUILD_JOBS=4 cargo test -p
  balatro-core -p balatro-solver -p balatro-infer -p balatro-py`:
  **277 passed, 0 failed, 8 ignored** (4 packages).
- `PYTHONPATH=src "$TORCH_PY" scripts/verify_solver_signoff.py`:
  `STATIC_GATE=PASS`, `max_abs_diff=0.0`.
- `PYTHONPATH=src "$TORCH_PY" scripts/verify_luajit_oracles.py --mode fast`:
  PASS.
- 120-snapshot live physics parity: `max_diff=0.0`.

These changes will be committed as a separate feature-specific commit on
`ready/track2-rust-native-batch` and MUST retain physics and bit-exact
validation (`scripts/verify_bit_exact_256x128.py`, solver sign-off, and
snapshot parity) before `_native.abi3.so` replacement or main merge.
