# Contributing to balatro-fsd

Thanks for your interest in improving balatro-fsd. Please keep changes focused,
reproducible, and safe for public-state live play.

## Development Setup

Requirements:

- Python 3.14 (`pyproject.toml`)
- Rust 1.101.0 (`rust-toolchain.toml`)
- Git, `uv` (or a standard virtual environment)
- CPU-only is sufficient for development; GPU/MPS is optional.

```bash
git clone https://github.com/iamos/balatro-fsd.git
cd balatro-fsd
uv venv --python 3.14
source .venv/bin/activate
export TORCH_PY="$PWD/.venv/bin/python"

# Linux CPU (CI pins)
uv pip install -r requirements-ci.txt
# macOS: uv pip install "torch==2.16.0" "numpy==2.5.4" "gymnasium==1.4.0"

# Build native extension (macOS example)
PYO3_PYTHON="$TORCH_PY" RUSTFLAGS="-C link-arg=-undefined -C link-arg=dynamic_lookup" \
  cargo build --release --locked -p balatro-py --features pyo3/extension-module
cp target/release/lib_native.dylib src/balatro_fsd/_native.abi3.so
```

Linux builds produce `lib_native.so` and copy it to
`src/balatro_fsd/_native.abi3.so`. Do not commit `.pt`, `.pyd`, `.so`, `.dylib`,
`.zip`, or generated logs; see `.gitignore`.

## Verification

Run the checks that match your change:

```bash
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace

PYTHONPATH=src "$TORCH_PY" -m unittest discover -s tests/unit -p "test_*.py" -v
PYTHONPATH=src "$TORCH_PY" scripts/verify_solver_signoff.py
PYTHONPATH=src "$TORCH_PY" scripts/verify_bit_exact_256x128.py \
  --so src/balatro_fsd/_native.abi3.so --out artifacts/bitexact.json
```

For lightweight checks without torch/native, run the specific stdlib tests
listed in `.github/workflows/ci.yml` (lint job).

## Rules for Changes

- **Public-State-Only:** inference, search, and evaluation must not read hidden
  RNG, seed, future draw order, unrevealed shop rerolls, or privileged inputs.
  Keep `privileged=None` at inference and preserve the privacy tests.
- **Vendor immutability:** do not edit files under `vendor/jackdaw-balatro/`.
  Document upstream commits/changes instead.
- **No strategy heuristics in pure solver/RL paths:** keep physics/solver code
  deterministic; strategy decisions belong to the learned policy or explicit
  opt-in search experiments.
- **Seed hygiene:** use `GOLD_BENCH_`, `DIAG_PROBE_W_`, `STAKE_DIAG_`, or
  `EXIT_TRAIN_` for development evaluation. Never evaluate/promote using sealed
  holdout prefixes (`GOLD_HOLDOUT*`, `SEALED_HOLDOUT*`).
- **Privacy:** no personal absolute paths (`/Users/...`, `C:\Users\...`), real
  hostnames/IPs, emails, or credentials in code, docs, tests, or artifacts.
  Generated evaluation summaries must use basenames/relative labels.
- **No binaries in Git:** checkpoints, native extensions, archives, and logs
  stay out of git history; distribute models via GitHub Releases with SHA-256.
- **Documentation:** update README / docs when user-visible commands, defaults,
  release assets, or HUD behavior change.

## Pull Requests

- Keep PRs small and explain the problem, change, and verification commands.
- Include tests for bug fixes and parity changes.
- Do not mix unrelated refactors with behavioral changes.
- By contributing, you agree your contributions are licensed under the MIT
  License (see `LICENSE`).
