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
