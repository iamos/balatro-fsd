#!/usr/bin/env bash
# Two-stage Rust PGO build for macOS arm64 PyO3 extension (`_native.abi3.so`).
# Prepared only — do NOT run while a training process holds `_native.abi3.so`.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_BIN="${TORCH_PY:-$REPO_ROOT/../jackdaw-balatro/.venv/bin/python}"
PROF_DIR="${PGO_PROF_DIR:-/tmp/balatro-fsd-pgo}"
CARGO_JOBS="${CARGO_BUILD_JOBS:-8}"
TARGET_TRIPLE="${RUST_TARGET_TRIPLE:-aarch64-apple-darwin}"
BASE_RUSTFLAGS="-C link-arg=-undefined -C link-arg=dynamic_lookup"

if ! rustup component list --installed | grep -q '^llvm-tools'; then
    echo "ERROR: rustup llvm-tools-preview is required." >&2
    echo "Run: rustup component add llvm-tools-preview" >&2
    exit 1
fi

SYSROOT="$(rustc --print sysroot)"
LLVM_PROFDATA="$SYSROOT/lib/rustlib/$TARGET_TRIPLE/bin/llvm-profdata"
if [ ! -x "$LLVM_PROFDATA" ]; then
    echo "ERROR: toolchain-matched llvm-profdata not found at $LLVM_PROFDATA" >&2
    exit 1
fi

if [ ! -x "$PYTHON_BIN" ]; then
    echo "ERROR: Python interpreter not found at $PYTHON_BIN" >&2
    exit 1
fi

rm -rf "$PROF_DIR"
mkdir -p "$PROF_DIR"

echo "[PGO 1/4] Building instrumented balatro-py extension..."
RUSTFLAGS="$BASE_RUSTFLAGS -Cprofile-generate=$PROF_DIR" \
    cargo build --release -j "$CARGO_JOBS" -p balatro-py --features pyo3/extension-module

STAGE1_DYLIB="$REPO_ROOT/target/release/libbalatro_py.dylib"
SO_DST="$REPO_ROOT/src/balatro_fsd/_native.abi3.so"
rm -f "$SO_DST"
cp "$STAGE1_DYLIB" "$SO_DST"

echo "[PGO 2/4] Collecting multi-process profile data (256 envs x 128 steps x 2 cycles)..."
LLVM_PROFILE_FILE="$PROF_DIR/prof-%p-%m.profraw" \
    PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT/scripts" \
    "$PYTHON_BIN" - <<'PY'
import numpy as np
from balatro_fsd._native import NativeHybridVecEnv

n_envs = 256
env = NativeHybridVecEnv(
    n_envs=n_envs,
    n_threads=24,
    stake=8,
    seed_prefix="PGO_WARMUP_",
    max_steps=1500,
    reward_mode="pure_win",
    obs_version="v9_all_deck",
    enable_pointer=True,
    enable_subsets=True,
)
at = np.zeros(n_envs, dtype=np.uint8)
es = np.zeros(n_envs, dtype=np.uint8)
cm = np.zeros(n_envs, dtype=np.uint32)
tm = np.zeros(n_envs, dtype=np.uint32)
for _ in range(256):
    env.step_batch_pointer_full_zero_copy(at, es, cm, tm)
PY

echo "[PGO 3/4] Merging .profraw files via sysroot llvm-profdata..."
"$LLVM_PROFDATA" merge -o "$PROF_DIR/merged.profdata" "$PROF_DIR"/prof-*.profraw

echo "[PGO 4/4] Building PGO-optimized balatro-py extension..."
RUSTFLAGS="$BASE_RUSTFLAGS -Cprofile-use=$PROF_DIR/merged.profdata -Cllvm-args=-pgo-warn-missing-function" \
    cargo build --release -j "$CARGO_JOBS" -p balatro-py --features pyo3/extension-module

rm -f "$SO_DST"
cp "$STAGE1_DYLIB" "$SO_DST"

echo "[PGO CHECK] otool -L verification:"
OTOOL_OUT="$(otool -L "$SO_DST")"
echo "$OTOOL_OUT"
if echo "$OTOOL_OUT" | grep -Eq 'libpython|Python\.framework'; then
    echo "ERROR: Unexpected dynamic Python linkage detected!" >&2
    exit 1
fi
echo "[PGO DONE] Installed $SO_DST"
