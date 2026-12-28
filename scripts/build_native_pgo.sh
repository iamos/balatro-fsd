#!/usr/bin/env bash
# Two-stage Rust PGO build for macOS arm64 PyO3 extension (`_native.abi3.so`).
# Prepared only — do NOT run while a training process holds `_native.abi3.so`.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [ -n "${TORCH_PY:-}" ]; then
    PYTHON_BIN="$TORCH_PY"
elif [ -x "$REPO_ROOT/.venv/bin/python" ]; then
    PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
else
    echo "ERROR: TORCH_PY is not set and repo-local $REPO_ROOT/.venv/bin/python was not found; set TORCH_PY to a PyTorch-enabled Python." >&2
    exit 1
fi
PROF_DIR="${PGO_PROF_DIR:-$REPO_ROOT/target/pgo}"
CARGO_JOBS="${CARGO_BUILD_JOBS:-8}"
TARGET_TRIPLE="${RUST_TARGET_TRIPLE:-aarch64-apple-darwin}"
BASE_RUSTFLAGS="-C link-arg=-undefined -C link-arg=dynamic_lookup -C target-cpu=native"

# Resolve llvm-profdata: explicit env -> rustc sysroot -> PATH -> Homebrew LLVM -> Xcode xcrun.
# Prefer a recent Homebrew LLVM over Xcode's older tool because Rust raw profile
# format versions must match the rustc LLVM version (e.g. raw v11 on LLVM 23).
resolve_llvm_profdata() {
    if [ -n "${LLVM_PROFDATA:-}" ] && [ -x "$LLVM_PROFDATA" ]; then
        echo "$LLVM_PROFDATA"
        return 0
    fi
    local sysroot
    sysroot="$(rustc --print sysroot)"
    local cand="$sysroot/lib/rustlib/$TARGET_TRIPLE/bin/llvm-profdata"
    if [ -x "$cand" ]; then
        echo "$cand"
        return 0
    fi
    if command -v llvm-profdata >/dev/null 2>&1; then
        command -v llvm-profdata
        return 0
    fi
    local brew_prefix=""
    if command -v brew >/dev/null 2>&1; then
        brew_prefix="$(brew --prefix llvm 2>/dev/null || true)"
    fi
    local brew_candidates=()
    if [ -n "$brew_prefix" ]; then
        brew_candidates+=("$brew_prefix/bin/llvm-profdata")
    fi
    brew_candidates+=(
        "/opt/homebrew/opt/llvm/bin/llvm-profdata"
        "/usr/local/opt/llvm/bin/llvm-profdata"
    )
    local brew_cand
    for brew_cand in "${brew_candidates[@]}"; do
        if [ -x "$brew_cand" ]; then
            echo "$brew_cand"
            return 0
        fi
    done
    if command -v xcrun >/dev/null 2>&1; then
        cand="$(xcrun -f llvm-profdata 2>/dev/null || true)"
        if [ -n "$cand" ] && [ -x "$cand" ]; then
            echo "$cand"
            return 0
        fi
    fi
    return 1
}

LLVM_PROFDATA_BIN="$(resolve_llvm_profdata || true)"
if [ -z "$LLVM_PROFDATA_BIN" ]; then
    echo "ERROR: llvm-profdata not found (set LLVM_PROFDATA, install rustup llvm-tools-preview, or install Xcode CLI tools)." >&2
    exit 1
fi
LLVM_PROFDATA_VERSION="$("$LLVM_PROFDATA_BIN" --version 2>/dev/null | head -n 1 || true)"
echo "[PGO] Using llvm-profdata: $LLVM_PROFDATA_BIN"
echo "[PGO] llvm-profdata version: ${LLVM_PROFDATA_VERSION:-unknown}"

if [ ! -x "$PYTHON_BIN" ]; then
    echo "ERROR: Python interpreter not found at $PYTHON_BIN" >&2
    exit 1
fi

STAGE1_DYLIB="$REPO_ROOT/target/release/lib_native.dylib"
SO_DST="$REPO_ROOT/src/balatro_fsd/_native.abi3.so"
SO_BACKUP="$PROF_DIR/_native.abi3.so.bak"
INSTALLED_STAGE2=0

rm -rf "$PROF_DIR"
mkdir -p "$PROF_DIR"

if [ -f "$SO_DST" ]; then
    cp -p "$SO_DST" "$SO_BACKUP"
fi

restore_on_error() {
    local rc=$?
    if [ "$rc" -ne 0 ] && [ "$INSTALLED_STAGE2" -eq 0 ] && [ -f "$SO_BACKUP" ]; then
        echo "[PGO] Restoring original $SO_DST after failure (rc=$rc)..." >&2
        rm -f "$SO_DST"
        cp -p "$SO_BACKUP" "$SO_DST"
    fi
}
trap restore_on_error EXIT

echo "[PGO 1/4] Building instrumented balatro-py extension..."
RUSTFLAGS="$BASE_RUSTFLAGS -Cprofile-generate=$PROF_DIR" \
    cargo build --release -j "$CARGO_JOBS" -p balatro-py --features pyo3/extension-module

rm -f "$SO_DST"
cp "$STAGE1_DYLIB" "$SO_DST"

echo "[PGO 2/4] Collecting representative masked rollout profile (256 envs x 256 steps)..."
LLVM_PROFILE_FILE="$PROF_DIR/prof-%p-%m.profraw" \
    PYTHONPATH="$REPO_ROOT/src:$REPO_ROOT/scripts" \
    "$PYTHON_BIN" - <<'PY'
import numpy as np
from balatro_fsd._native import NativeHybridVecEnv

n_envs = 256
g_dim = 211
grp_dim = 825
cat_dim = 336
seq_len = 49
priv_dim = 32
sub_max = 256
sub_feat_dim = 10
num_at = 17
num_card_ent = 9

env = NativeHybridVecEnv(
    n_envs=n_envs,
    n_threads=24,
    stake=8,
    seed_prefix="PGO_WARMUP_",
    max_steps=1500,
    reward_mode="pure_win",
    optimize_order=True,
    obs_version="v9_all_deck",
)

rewards = np.zeros(n_envs, dtype=np.float32)
dones = np.zeros(n_envs, dtype=np.uint8)
global_feats = np.zeros((n_envs, g_dim), dtype=np.float32)
group_feats = np.zeros((n_envs, grp_dim), dtype=np.float32)
cat_ids = np.zeros((n_envs, cat_dim), dtype=np.int64)
pad_mask = np.zeros((n_envs, seq_len), dtype=np.uint8)
privileged = np.zeros((n_envs, priv_dim), dtype=np.float32)
play_masks = np.zeros((n_envs, sub_max), dtype=np.uint16)
play_feats = np.zeros((n_envs, sub_max, sub_feat_dim), dtype=np.float32)
play_count = np.zeros(n_envs, dtype=np.int32)
disc_masks = np.zeros((n_envs, sub_max), dtype=np.uint16)
disc_feats = np.zeros((n_envs, sub_max, sub_feat_dim), dtype=np.float32)
disc_count = np.zeros(n_envs, dtype=np.int32)
action_type_mask = np.zeros(n_envs, dtype=np.uint32)
entity_mask = np.zeros((n_envs, num_at), dtype=np.uint64)
card_active = np.zeros((n_envs, num_card_ent), dtype=np.uint8)
card_min = np.zeros((n_envs, num_card_ent), dtype=np.uint8)
card_max = np.zeros((n_envs, num_card_ent), dtype=np.uint8)
card_allowed = np.zeros((n_envs, num_card_ent), dtype=np.uint32)
card_forced = np.zeros((n_envs, num_card_ent), dtype=np.uint32)

# Prime legal masks and combat subsets before the first step.
env.write_pointer_masks_into(
    action_type_mask,
    entity_mask,
    card_active,
    card_min,
    card_max,
    card_allowed,
    card_forced,
)
env.write_combat_subsets_into(
    play_masks,
    play_feats,
    play_count,
    disc_masks,
    disc_feats,
    disc_count,
)

rng = np.random.default_rng(42)
entity_types = {5, 6, 7, 8, 11, 13, 14, 15}
at = np.zeros(n_envs, dtype=np.uint8)
es = np.zeros(n_envs, dtype=np.uint8)
cm = np.zeros(n_envs, dtype=np.uint32)
tm = np.zeros(n_envs, dtype=np.uint32)

for _ in range(256):
    at.fill(0)
    es.fill(0)
    cm.fill(0)
    tm.fill(0)
    for i in range(n_envs):
        m = int(action_type_mask[i])
        legal = [t for t in range(num_at) if (m >> t) & 1]
        if not legal:
            continue
        chosen = int(legal[rng.integers(len(legal))])
        at[i] = chosen
        if chosen == 3 and play_count[i] > 0:
            si = int(rng.integers(int(play_count[i])))
            cm[i] = np.uint32(play_masks[i, si])
        elif chosen == 4 and disc_count[i] > 0:
            si = int(rng.integers(int(disc_count[i])))
            cm[i] = np.uint32(disc_masks[i, si])
        elif chosen in entity_types:
            em = int(entity_mask[i, chosen])
            slots = [s for s in range(seq_len) if (em >> s) & 1]
            if slots:
                slot = int(slots[rng.integers(len(slots))])
                es[i] = slot
                meta = -1
                if 27 <= slot <= 30:
                    meta = slot - 27
                elif 39 <= slot <= 43:
                    meta = (slot - 39) + 4
                if meta >= 0 and card_active[i, meta] != 0:
                    forced = int(card_forced[i, meta]) & 0xFFFF
                    allowed = int(card_allowed[i, meta]) & 0xFFFF
                    min_k = int(card_min[i, meta])
                    picked = forced
                    pool = [b for b in range(16) if ((allowed >> b) & 1) and not ((forced >> b) & 1)]
                    need = max(0, min_k - bin(picked).count("1"))
                    for b in pool[:need]:
                        picked |= 1 << b
                    tm[i] = np.uint32(picked)
    env.step_batch_pointer_full_zero_copy(
        at,
        es,
        cm,
        tm,
        rewards,
        dones,
        global_feats,
        group_feats,
        cat_ids,
        pad_mask,
        privileged,
        play_masks,
        play_feats,
        play_count,
        disc_masks,
        disc_feats,
        disc_count,
        action_type_mask,
        entity_mask,
        card_active,
        card_min,
        card_max,
        card_allowed,
        card_forced,
        False,
    )
PY

echo "[PGO 3/4] Merging .profraw files via $LLVM_PROFDATA_BIN..."
"$LLVM_PROFDATA_BIN" merge -o "$PROF_DIR/merged.profdata" "$PROF_DIR"/prof-*.profraw

echo "[PGO 4/4] Building PGO-optimized balatro-py extension..."
RUSTFLAGS="$BASE_RUSTFLAGS -Cprofile-use=$PROF_DIR/merged.profdata -Cllvm-args=-pgo-warn-missing-function" \
    cargo build --release -j "$CARGO_JOBS" -p balatro-py --features pyo3/extension-module

rm -f "$SO_DST"
cp "$STAGE1_DYLIB" "$SO_DST"
INSTALLED_STAGE2=1

echo "[PGO CHECK] otool -L verification:"
OTOOL_OUT="$(otool -L "$SO_DST")"
echo "$OTOOL_OUT"
if echo "$OTOOL_OUT" | grep -Eq 'libpython|Python\.framework'; then
    echo "ERROR: Unexpected dynamic Python linkage detected!" >&2
    exit 1
fi
rm -f "$SO_BACKUP"
echo "[PGO DONE] Installed $SO_DST"
