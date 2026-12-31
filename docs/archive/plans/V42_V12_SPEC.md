# V42 v12 Observation Spec (Draft / Planning Only)

> Scope: documentation summary derived from `docs/archive/plans/V42_MULTIDECK_AUDIT.md`.
> This document does **not** change any Rust/Python encoder, fixtures, `_native.abi3.so`,
> or checkpoints. In code, `DEFAULT_OBS_VERSION` remains `v7` (`obs_versions.py:25`),
> while active v41–v43 training runs pass `--obs-version v11_zero_drop_p2` explicitly.
> `v12` remains unimplemented until the Rust rebuild + parity/signoff gates complete.

## 1. Current v11 Baseline (Frozen Reference)

- `GLOBAL_TOKEN_DIM_V11 = 252`, `GROUP_FLAT_DIM_V11 = 1497`.
- Group layout (`TOKEN_GROUPS`): `hand(16) -> jokers(10) -> consumables(4) -> shop(8) -> pack(5)
  -> boss(1) -> hand_levels(1) -> deck_summary(1) -> vouchers(1) -> tags(1)` with
  group flat offsets `[0, 128, 558, 562, 914, 1154, 1232, 1316, 1416, 1449, 1497]`.
- 15-deck one-hot `GLOBAL[190..205]` (`V9_DECK_KEYS`) and 6 deck-rule scalars
  `GLOBAL[205..211]` (`no_interest`, `ante_scaling/2`, `money_per_hand/2`,
  `money_per_discard`, `spectral_rate/2`, plasma flag).
- Stake scalar `GLOBAL[8]` + stake flags `GLOBAL[181..186]` (`181..=185`:
  `no_blind_reward_small`, `stake_scaling/3`, `enable_eternals_in_shop`,
  `enable_perishables_in_shop`, `enable_rentals_in_shop`).
- v11 additions: `GLOBAL[211..252]` = F6 round/usage scalars (+7) +
  F10 `last_tarot_planet` canonical one-hot (22 Tarot + 12 Planet = 34).
- Python/Rust parity is 1:1 (`src/balatro_fsd/training/obs_versions.py` ↔
  `crates/balatro-core/src/token_encoder.rs`).
- V40/V41 training has been Red-only, so `GLOBAL[190..210]` is currently
  Red-locked (constant) for existing checkpoints. v12 must not rely on zero-shot
  transfer of those slots.

## 2. v12 Observation Additions (Candidate Naming & Layout)

All v12 changes must be **append-only** (keep every v11 offset/value bit-identical
for the first 252 GLOBAL / 1497 group-flat entries) so v11 checkpoints and
fixtures remain comparable. Proposed names are placeholders pending Rust/Python
implementation review.

### 2.1 GLOBAL append candidates

| Candidate name | Source / rationale | Proposed normalization / dtype | Notes |
|---|---|---|---|
| `v12_joker_limit_explicit` | Absolute `joker_limit` (Black Deck +1, voucher/copy modifiers) currently only implied by `[14]/[186]` ratios | `clamp(joker_limit, 1, 12) / 5` f32 | Removes ratio ambiguity for Black/negative builds |
| `v12_base_hands` | Base starting hands/discards (Blue Deck +1, Blue stake −1); currently only current `hands_left` is present | `clamp(max_hands, 0, 10) / 4` f32 | Pair with `v12_hands_modifier` (`(max_hands - base)/base` or signed delta) |
| `v12_base_discards` | Red Deck +1 discard, Blue stake −1 discard | `clamp(max_discards, 0, 10) / 4` f32 | Same encoding family as hands |
| `v12_deck_total` | Absolute starting deck size (Abandoned 40 vs standard 52; Erratic still 52 total) | `clamp(deck_total, 0, 80) / 52` f32 | Complements `deck_summary` ratios and face/ace counts |
| `v12_interest_amount` | Actor GLOBAL currently lacks `interest_amount` (only `physics_summary[46]`) | `clamp(interest_amount, 0, 10) / 5` f32 | Paired with `rental_rate`; keeps public-only |
| `v12_rental_rate` | Actor GLOBAL currently lacks `rental_rate` (only `physics_summary[47]`) | `clamp(rental_rate, 0, 10) / 5` f32 | Needed for Gold stake rental planning |
| `v12_green_rule_flags` (optional) | Consolidates Green Deck `no_interest`/money-per-hand/discard if duplicate flags are cleaned up | boolean/f32 flags | Must keep v11 `GLOBAL[205..210]` unchanged for compatibility |
| `v12_plasma_flag_canonical` (optional) | `GLOBAL[210]` duplicates b_plasma one-hot `[203]` and uses 0.5-like irregular value in some paths | strict `{0,1}` f32 | Do not remove `[203]/[210]` in v11; any cleanup is append-only or version-gated |

Stable-slot cleanup candidates (only after verifying `public_field_allowlist.json`
and current tests): audit flags `GLOBAL[210]` duplicate/irregular basis and
`GLOBAL[213]` reported as a structural dead slot; v12 must re-audit the exact
offset assignment before reusing or repurposing any slot. Legacy dead slots
(`jokers[14]`, `pack[14]`, `boss[63]`, `deck_summary[44..47]`) stay frozen in
v11 and are not silently reused.

### 2.2 Group / structured append candidates

- **F7 `deck[]` / `discard` composition**: currently `deck_summary` only holds
  aggregate counts; per-card/discard composition is lost. Candidate: append a
  narrow summary group or dedicated per-card tokens for card identity/enhancement
  counts without exposing unrevealed draw order.
- **F12 `clamp`**: audit notes `clamp` semantics/range for a summary scalar are
  ambiguous; document exact clamp bounds per feature in v12 constants and parity
  tests.
- **F16 tag duplicate/slot semantics**: current tag tokens/GLOBAL[171] collapse
  duplicate tags (Double Tag from Anaglyph) and slot identity. Candidate:
  append per-tag count/first-slot encoding or a small tag-slot group.
- **F17 joker counter mixing**: audit notes scaling counters for distinct jokers
  are mixed in scalar summaries; candidate: append typed counter buckets
  (scaling counter + joker key category) rather than blending counters.
- **Strategic missing**: `blind.dollars` and `blinds.*.chips` are not in the
  actor observation; candidate append `v12_blind_dollars` and per-slot
  `v12_blinds_chips` normalized summaries (public state only).

### 2.3 Naming rules

- Prefix new GLOBAL fields with `v12_` in Python/Rust comments and metadata;
  keep existing v11 names untouched.
- Every new GLOBAL scalar must define: finite clamp range, denominator, f32
  conversion, public-state source field, and Python↔Rust bit-exact mirror.
- Any new entity/group token must be appended after existing groups (never
  reorder `TOKEN_GROUPS`) or else bump the version and provide migration.

## 3. F5 Overflow / Shop Ordering & Truncation Policy

### 3.1 Current v11 behavior (frozen)

- `GROUP_MAX_SLOTS` = hand 16, jokers 10, consumables 4, shop 8, pack 5
  (`crates/balatro-core/src/token_encoder.rs:50`).
- Shop token emission order is strictly:
  1. `shop_items` (buyable cards)
  2. `shop_vouchers` (redeem vouchers)
  3. `shop_boosters` (open boosters)
- With >8 shop entries, tokens beyond slot 8 are silently dropped; because
  items come first, vouchers/boosters are lost first. Pointer masks drop
  entity-bearing action types whose tokens overflow the shop region
  (`crates/balatro-core/src/pointer.rs:95-96,555-572`), so an action can become
  unavailable even when the underlying live/sim shop still exposes it.
- Other overflow risks from the audit:
  - Painted Deck hand `> 16` → u16 subset bitmask limit (solver/combat).
  - Black Deck + Negative jokers `> 10` → joker tokens/pointer slots lost.
  - Magic Deck / Perkeo consumables `> 4` → consumable tokens lost.
  - Per-group `EntityTokens.truncation: [u32; TOKEN_GROUPS]` is already implemented and wired through PyO3/env/eval (`token_encoder.rs:314-315`, `hybrid_env/single.rs:1538`, `eval_arena/slot.rs:517`).

### 3.2 v12 proposed policy

1. **Deterministic ordering**: keep the canonical order
   `shop_items -> shop_vouchers -> shop_boosters` unless Phase 1 explicitly
   changes the spec. Do not reorder v11 tokens; any v12 priority change must be
   version-gated and parity-tested.
2. **Explicit truncation telemetry (already wired for per-group counts; expand for v12 hard checks)**: when `len(shop_items)+len(vouchers)+
   len(boosters) > 8` (or any group count exceeds `GROUP_MAX_SLOTS`), increment
   a public telemetry counter (`token_truncation_total` / per-group counts)
   and emit a warning/assert in dev+training. Never silently hide overflow in
   v12.
3. **Pointer consistency**: pointer masks must drop/retain exactly the slots
   that are present in truncated tokens; no action type may point to a dropped
   slot. F24 parity tests must cover overflow ordering + pointer masks.
4. **No silent strategy masking**: truncation is an observation limitation, not
   an action ban; if a truncated entity is essential, v12 should expand the
   group cap (e.g. shop >8, jokers >10, consumables >4, hand >16) with explicit
   slot expansion rather than heuristic action filtering.
5. **Subset bitmask**: if hand can exceed 16, v12 must widen subset bitmask
   representation (u32/u64 or sparse index) and keep Python/Rust canonical
   subset ordering identical; v11 behavior remains unchanged for hand <=16.

## 4. v11 → v12 Compatibility Notes

- **Version plumbing**: add `OBS_VERSION_V12` / normalize in
  `src/balatro_fsd/training/obs_versions.py` and Rust `TokenVersion`; update
  `GLOBAL_TOKEN_DIM_V12`, `GROUP_FLAT_DIM_V12`, `GROUP_DIMS_V12`, and encoder
  dispatch in both Rust and Python.
- **Parity fixtures**: regenerate/validate `tests/fixtures/*.json` only after
  Rust/Python encoders update; keep `fixtures_parity`, `test_schema_fixtures.py`,
  and `test_lua_schema_parity.py` passing. Do not overwrite v11 fixtures
  expectations that lock the frozen prefix.
- **Checkpoint warm-start**: implement `adapt_v11_state_dict_to_v12`
  (append-only zero-pad for new input projection columns; preserve all legacy
  state_dict keys/shapes where possible). Compatible v11 heads stay unchanged;
  no silent overwrite of v11 artifacts. Record source obs version in
  checkpoint metadata and reject mismatches unless explicit warm-start flag is
  passed.
- **Math/optimizer invariants**: obs changes must not alter fp32 policy/value
  math, HL-Gauss `v_min` reprojection, GAE, or state_dict key names of legacy
  scalar configs when v12 features are disabled/zero-padded.
- **Zero-Heuristic / Public-State-Only**: v12 additions must remain public
  state only (no draw order/RNG leaks) and contain no strategy heuristics or
  action bans.
- **Required gates before default switch**:
  1. `cargo fmt --all -- --check`, clippy `-D warnings` (default +
     `--features legacy-heuristic`), `cargo test --workspace` (both feature
     sets).
  2. `scripts/verify_r1_r2_audit.py`, `scripts/verify_solver_signoff.py`
     (STATIC_GATE PASS, `max_abs_diff == 0.0`).
  3. `scripts/verify_bit_exact_256x128.py` (20-buffer SHA-256,
     `hash_mismatches=[]`, `steering_exact=True`).
  4. Python obs/encoder parity tests + `otool -L src/balatro_fsd/_native.abi3.so`
     clean (no dynamic `libpython3.*`/`Python.framework`).
  5. Only after Phase 1 gates pass, consider `v12` opt-in and v11-default
     rollback compatibility; keep v11 acceptance/loading paths intact for
     existing checkpoints and evaluation baselines.

## 5. 4대 최상위 목표 정합성

V42 multi-deck/v12 작업은 `README.md` / `MASTER_PLAN.md`의 4대 최상위
목표를 다음과 같이 보존한다.

1. **Pure-RL Gold Stake mastery & Public-State-Only 공정성**
   - v12 추가 필드는 공개 상태(Public-State-Only)만 사용하며 RNG/미래 draw
     order/미공개 reroll을 노출하지 않는다.
   - 보상 함수, action mask 휴리스틱, action ban, 전략 규칙은 변경하지 않는다.
     기본 v11 및 weight_decay=0.0 경로는 bit-exact/legacy 호환을 유지한다.
2. **전략적 다양성/즐거움 (diversity & exploration health)**
   - multi-deck 평가/보고 schema는 승률만이 아니라 diversity/entropy 지표를
     함께 기록한다: `unique_jokers`, `unique_consumables`, `joker_entropy_bits`,
     `consumable_entropy_bits`, `card_usage_entropy`, `tarot/planet/spectral
     usage entropy`, `top5_joker_share`, `top_k_build_share`,
     `build_diversity` (build cluster 분포), action-type entropy, death buckets
     (`D1-3`/`D4-5`/`D6-7`/`A7->W`).
   - 이 지표들은 **평가/리포팅 전용 진단**이며 reward shaping이나 action
     heuristic으로 역류하지 않는다. 한 빌드로 고착되는 lock-in을 조기에
     감지하는 역할만 한다.
   - multi-deck seed-window metadata는 `decks`, `stakes`, `tier`, 그리고
     향후 `cells[(deck,stake)]`별 `games/wins/win_rate_pct`, safety
     (`nan/inf/refused/softlocks/SLA`), 위 diversity/entropy 지표를 담을 수
     있는 JSON 오브젝트를 허용한다 (generic `metadata` mapping; 기존 window
     기본값/검증 의미 불변, 24000+ `UNSEEN_` 예약창은 명시적 reserve 시에만
     소비).
3. **Live spectator UX (0ms casino tempo / 3-zone bar 등)**
   - live P1 패리티 수정(Plasma 판별, Erratic deck summary fallback)은 모델/추론
     경로의 정확도·지연을 악화시키지 않는 Python-only 정합화이며, v12 관측
     추가는 온라인 추론의 공개 상태 계약과 기존 latency SLA(`p95 <= 100ms`)를
     유지한다.
4. **투명한 과학적 자기검증**
   - 본 문서/테스트/감사 기준은 v12 gate(parity, fixtures, solver signoff,
     bit-exact 256x128, NO-HEURISTIC, Public-State-Only)를 명시적으로 유지하고,
     기존 테스트를 약화하지 않은 채 multi-deck 평가가 같은 seed-window에서
     `(deck, stake, seed)` 페어링과 diversity/win-rate를 함께 보고하도록 한다.
