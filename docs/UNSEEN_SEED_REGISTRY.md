# UNSEEN Seed Namespace & Registry

Official promotion evaluations use the dedicated `UNSEEN_` seed namespace
(`UNSEEN_<index>`) instead of borrowing training/benchmark windows.

## Canonical contract

- Prefix: `UNSEEN_` (canonical integer formatting, e.g. `UNSEEN_20000`, no leading zeros)
- Official promotion window: `UNSEEN_20000..20499` (`UNSEEN_OFFICIAL_START=20000`,
  `UNSEEN_OFFICIAL_NUM_SEEDS=500`, `UNSEEN_OFFICIAL_END=20499`)
- Minimum promotion sample per checkpoint: `500` games (`UNSEEN_PROMOTION_MIN_GAMES=500`)
- Module: `balatro_fsd.review.seed_registry` (also re-exported from `balatro_fsd.review`)
- Registry entries (`DEFAULT_SEED_WINDOWS`):
  - all reserved/used `EXIT_TRAIN_` generation windows `0..19999` plus `v39d_exit_train` (`EXIT_TRAIN_22000..23999`, `reserved`),
  - historical unseen window `EXIT_TRAIN_16000..16499` marked `retired`,
  - `GOLD_BENCH_0..499`, `WHITE_BENCH_0..99`, `DIAG_PROBE_W_0..99`, `STAKE_DIAG_0..99`,
    `FSD_BENCH_0..499`,
  - sealed holdouts `GOLD_HOLDOUT1_*` / `SEALED_HOLDOUT2_*` (`sealed`, Stage D only),
  - `UNSEEN_20000..20499` (`official_unseen_500`, `reserved`).
- New `UNSEEN_` windows must not overlap any registered window (including numeric
  overlap with `EXIT_TRAIN_` / benchmark / sealed ranges). Use
  `reserve_unseen_window(...)` / `next_unseen_window(...)` to allocate fresh windows.

## Strict promotion gate contract

With `scripts/compare_checkpoints.py --promotion-gate`, the comparison must use:

1. exactly the dedicated `UNSEEN_` namespace (legacy/empty/GOLD_BENCH_/EXIT_TRAIN_/test
   prefixes are rejected at gate validation time), and
2. an exact, registered, non-used/non-retired `UNSEEN_` window (`reserved` status).
   Sub-windows, unregistered free windows, retired history, and reserved/overlapping
   windows (e.g. `EXIT_TRAIN_18000..19999`) are rejected.

Non-promotion legacy comparisons and evaluations (`GOLD_BENCH_`, `WHITE_BENCH_`,
`EXIT_TRAIN_`, diagnostics/test namespaces) remain backward-compatible.

## Migration from historical `EXIT_TRAIN_16000..16499`

The v39b unseen-500 evaluation used `EXIT_TRAIN_16000..16499` before the dedicated
namespace existed. That window is now recorded as `retired` and rejected by
official promotion validation. Replace it with the canonical unseen window:

```bash
# Historical (retired; rejected for official promotion validation)
$TORCH_PY scripts/compare_checkpoints.py \
  --baseline-ckpt artifacts/base.pt --candidate-ckpt artifacts/cand.pt \
  --seed-prefix EXIT_TRAIN_ --seeds-start 16000 --num-seeds 500 --promotion-gate

# Current (dedicated UNSEEN_ namespace, exact registered official window)
$TORCH_PY scripts/compare_checkpoints.py \
  --baseline-ckpt artifacts/base.pt --candidate-ckpt artifacts/cand.pt \
  --seed-prefix UNSEEN_ --seeds-start 20000 --num-seeds 500 --promotion-gate
```

For `scripts/eval_token_transformer.py`, use `$TORCH_PY` with
`--seed-prefix UNSEEN_ --seed-start 20000 --games 500` for the same unseen window.
Official promotion evaluation prioritizes **Pure Win Rate (`UNSEEN_500`) +
Strategic Play Diversity (`strategic_diversity`) + Hard Integrity/SLA**.
Pointer_v1 evaluation collects loss-only effort/dignity metrics by default in eval
JSON (bounded compact per-episode capture, no action/trajectory buffering unless
`--save-postmortem` is set). Note: `scripts/compare_checkpoints.py --promotion-gate`
still enforces dignity/effort checks strictly by default; pass
`--pure-win-promotion` to downgrade dignity/effort checks to **diagnostic-only**
warnings (matching the Pure-RL policy so legitimate combat sells are not blocked).
Pass `--no-effort-metrics` to `eval_token_transformer.py` to opt out of collection.

## Persistent registry state (no silent repo mutation)

By default the in-code registry is read-only during CLI runs. To persist used
windows across promotion runs, pass an explicit JSON state file:

```bash
$TORCH_PY scripts/compare_checkpoints.py \
  --baseline-ckpt artifacts/base.pt --candidate-ckpt artifacts/cand.pt \
  --seed-prefix UNSEEN_ --seeds-start 20000 --num-seeds 500 --promotion-gate \
  --unseen-registry-state artifacts/unseen_registry_state.json
```

- On load: state file is validated (schema `unseen_seed_registry_state_v1`) and
  merged over defaults without mutating defaults.
- On successful evaluation of both checkpoints: the exact evaluated `UNSEEN_` window
  is atomically recorded as `used` in the state file (existing entries preserved;
  failed validation/evaluation never mutates the file).
- Reusing a `used` window is rejected before evaluation. To allocate the next fresh
  window in the state file, use the API (or write a non-overlapping `reserved`
  entry):

```python
from balatro_fsd.review.seed_registry import reserve_unseen_window_in_state

reserve_unseen_window_in_state(
    "artifacts/unseen_registry_state.json",
    "unseen_500_v2",
    20500,
    500,
    reason="next official unseen window",
)
```

## API summary

- `parse_unseen_seed(seed)` / `format_unseen_seed(index)` / `unseen_seeds(start, count)`
- `validate_unseen_seed(...)` / `validate_unseen_seed_ids(...)`
- `validate_unseen_window(start, count, ...)` (bounds + registry overlap checks)
- `reserve_unseen_window(name, start, count, ...)`
- `lookup_seed_window(name)` / `find_window_for_seed(seed)` / `list_seed_windows()`
- `next_unseen_window(num_seeds=500)` / `mark_seed_window_used(name)`
- `load_registry_state(path)` / `save_registry_state(path, registry)`
- `reserve_unseen_window_in_state(path, name, start, count, ...)`
- `record_unseen_window_used_in_state(path, seeds_start=..., num_seeds=...)`
- `validate_eval_seed_window(seed_prefix, seed_start, games)` (eval path)
- `validate_promotion_seed_window(seed_prefix, seeds_start, count)` (strict gate path)
