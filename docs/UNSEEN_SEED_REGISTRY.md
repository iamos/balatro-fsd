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
  - all reserved/used `EXIT_TRAIN_` generation windows `0..19999`,
  - historical unseen window `EXIT_TRAIN_16000..16499` marked `retired`,
  - `GOLD_BENCH_0..499`, `WHITE_BENCH_0..99`, `DIAG_PROBE_W_0..99`, `STAKE_DIAG_0..99`,
    `FSD_BENCH_0..499`,
  - sealed holdouts `GOLD_HOLDOUT1_*` / `SEALED_HOLDOUT2_*` (`sealed`, Stage D only),
  - `UNSEEN_20000..20499` (`reserved`).
- New `UNSEEN_` windows must not overlap any registered window (including numeric
  overlap with `EXIT_TRAIN_` / benchmark / sealed ranges). Use
  `reserve_unseen_window(...)` / `next_unseen_window(...)` to allocate fresh windows.

## Migration from historical `EXIT_TRAIN_16000..16499`

The v39b unseen-500 evaluation used `EXIT_TRAIN_16000..16499` before the dedicated
namespace existed. That window is now recorded as `retired` and rejected by the
promotion validation path. Replace it with the canonical unseen window:

```bash
# Historical (retired; rejected for official promotion validation)
python scripts/compare_checkpoints.py \
  --baseline-ckpt artifacts/base.pt --candidate-ckpt artifacts/cand.pt \
  --seed-prefix EXIT_TRAIN_ --seeds-start 16000 --num-seeds 500 --promotion-gate

# Current (dedicated UNSEEN_ namespace)
python scripts/compare_checkpoints.py \
  --baseline-ckpt artifacts/base.pt --candidate-ckpt artifacts/cand.pt \
  --seed-prefix UNSEEN_ --seeds-start 20000 --num-seeds 500 --promotion-gate
```

For `scripts/eval_token_transformer.py`, use `--seed-prefix UNSEEN_ --seed-start 20000
--games 500` for the same unseen window.

## API summary

- `parse_unseen_seed(seed)` / `format_unseen_seed(index)` / `unseen_seeds(start, count)`
- `validate_unseen_seed(...)` / `validate_unseen_seed_ids(...)`
- `validate_unseen_window(start, count, ...)` (bounds + registry overlap checks)
- `reserve_unseen_window(name, start, count, ...)`
- `lookup_seed_window(name)` / `find_window_for_seed(seed)` / `list_seed_windows()`
- `next_unseen_window(count=500)` / `mark_seed_window_used(name)`
- `validate_eval_seed_window(seed_prefix, seed_start, games)` (eval path)
- `validate_promotion_seed_window(seed_prefix, seeds_start, count)` (promotion compare path)

Existing `GOLD_BENCH_`, `WHITE_BENCH_`, `EXIT_TRAIN_`, `DIAG_PROBE_`, and test
namespaces remain accepted by evaluation/compare paths for backward compatibility;
only the retired historical unseen window is rejected in promotion validation.
