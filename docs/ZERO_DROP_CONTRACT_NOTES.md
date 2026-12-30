# Zero-Drop Contract Notes

Scope: cumulative public-state visibility and extraction contract for the Engine↔Model
zero-drop audit. F1 (P1 round-card visibility leak), F2/F3/F8 (P1 public ability/pack/orbital
fields), and F6/F10 (P2 round/usage scalars + `last_tarot_planet` one-hot) are sealed/mapped;
the remaining OPTIONAL_LOW known gaps and explicit exclusions are documented below.
`vendor/jackdaw-balatro` stays byte-identical (0 diff).

## F1: Idol / Mail-In Rebate / Ancient Joker / Castle round-card visibility

### Public-view source of truth

`vendor/jackdaw-balatro/crates/jackdaw-core/src/player_view.rs:267-300` (`round_cards`)
deliberately gates each value on `shown(name)`:
- `shown(name)` scans `AreaId::Jokers`, `AreaId::ShopJokers`, and `AreaId::PackCards` for a
  card with `facing == Facing::Front && c.name() == name` (lines 272-281).
- Only then are `idol_card` (suit+rank), `mail_card` (rank), `ancient_card` (suit), and
  `castle_card` (suit) inserted into `current_round` (lines 282-300).
- If the matching joker is absent, face-down (e.g., Amber Acorn), or not in one of those
  visible areas, the key is absent from the public view.

This matches Balatro's public UI rules: the Idol/Mail-In Rebate/Ancient Joker/Castle target
values are only shown through the corresponding joker card/tooltip. Without a visible
face-up joker the round card is hidden RNG state, not public information.

### Confirmed leak (pre-fix behavior)

`crates/balatro-core/src/extract.rs:628-635` previously extracted the fields unconditionally
from `GameState.current_round` on every snapshot:
- `round_idol_suit`, `round_idol_rank`, `round_mail_rank`, `round_ancient_suit`, and
  `round_castle_suit` were populated even when no relevant joker was visible/owned.
- `physics_summary.rs:266-298` (`fill_snapshot_physics`) then routed them into fixed
  `physics_summary` slots 33..42 (`ROUND_IDOL_SUIT_VALID/ID`, `ROUND_IDOL_RANK_VALID/ID`,
  `ROUND_MAIL_RANK_VALID/ID`, `ROUND_ANCIENT_SUIT_VALID/ID`,
  `ROUND_CASTLE_SUIT_VALID/ID`; constants at `physics_summary.rs:49-58`).

### Fix (this commit): vendor-mirrored conditional extraction

`extract_snapshot_into` in `crates/balatro-core/src/extract.rs` now mirrors
`player_view::round_cards` exactly via a local `round_card_shown(name)` predicate that checks
the same three areas (`AreaId::Jokers`, `AreaId::ShopJokers`, `AreaId::PackCards`) for a card
with `facing == Facing::Front && c.name() == name`:
- `round_idol_suit` / `round_idol_rank` -> extracted only if `"The Idol"` is shown; else `None`.
- `round_mail_rank` -> extracted only if `"Mail-In Rebate"` is shown; else `None`.
- `round_ancient_suit` -> extracted only if `"Ancient Joker"` is shown (still `None` if
  `ancient_card` is `None`); else `None`.
- `round_castle_suit` -> extracted only if `"Castle"` is shown; else `None`.

No joker keys or values are consulted; only the same public card name + face-up visibility as
PlayerView. `physics_summary` routing and dimension 64 are unchanged: when a field is `None`
its slot pair (valid/id) remains `0.0`; no observation/schema dimensions changed.

### Tests updated (strict closed contract)

- `crates/balatro-core/tests/public_field_contract.rs::f1_round_card_visibility_contract` now
  asserts no relevant joker -> PlayerView hides all four keys AND `extract_snapshot` returns
  `None` for all five fields; face-up relevant joker in Jokers/ShopJokers/PackCards -> both
  PlayerView and extract expose only the matching value; face-down -> hidden in both; jokers
  placed in areas not scanned by `shown()` -> hidden in both. F1 is removed from known gaps.
- `crates/balatro-core/tests/manifests/public_field_allowlist.json` reclassifies the five
  `current_round.*` PlayerView leaves and five `StateSnapshot.round_*` schema fields from
  `known_gap_p1`/F1 to `mapped` (conditional public visibility, note updated), and removes F1
  from `known_gap_registry` (registry now F2..F17; leaf/schema counts updated accordingly).
- `tests/unit/test_zero_drop_sensitivity.py` removes F1 from `KNOWN_GAP_ALLOWLIST`, asserts
  the sealed no-joker/face-down snapshot leaves physics slots 33..42 at `0.0`, asserts each
  face-up relevant joker activates only its round-card slot pair and value changes move only
  the id slot, updates the F1 manifest assertions, and adds a visible-joker snapshot to the
  dead-slot corpus so slots 33..42 remain active (not dead slots).

## F2 / F3 / F8 P1 closure and `v10_zero_drop` layout

F2 (joker public internal counters/targets), F3 (pack Joker functional stats), and F8
(Orbital Tag `orbital_hand`) are now extracted and reflected in a new append-only
observation version `v10_zero_drop`. Existing `v7`, `v8_physics`, and `v9_all_deck` layouts
remain frozen bit-for-bit so legacy checkpoints and goldens are unaffected.

### Schema / Public-State-Only extraction

- `JokerView` and `ShopItemView` gain flat public ability fields mirroring PlayerView
  `ability_json` (F2): `mult`, `h_mult`, `h_x_mult`, `h_dollars`, `p_dollars`, `t_mult`,
  `t_chips`, `x_mult`, `h_size`, `d_size`, `extra_value`, `perma_bonus`, `bonus`,
  `hands_played_at_create`, `extra`, `forced_selection`, `invis_rounds`, `caino_xmult`,
  `yorick_discards`, `burnt_hand`, `loyalty_remaining`, `to_do_poker_hand`, `couponed`,
  `played_this_ante`, `perma_debuff`, `queue_negative_removal`. Face-down cards expose no
  ability payload (PlayerView `card()` nulls it).
- `StateSnapshot` gains `orbital_hand_small`, `orbital_hand_big`, `orbital_hand_boss` (F8).
  Extraction mirrors PlayerView `blinds()`: the value is public only while the matching
  Small/Big skip tag is `tag_orbital` and only for the current ante; future-ante
  `orbital_choices` and Boss (no skip tag) stay hidden (`None`).
- `public_field_allowlist.json` reclassifies the F2/F8 PlayerView leaves as `mapped` and
  removes F2/F3/F8 from `known_gap_registry` (remaining registry F4..F7, F9..F17). New schema
  fields are classified `mapped`.

### v10 token layout (append-only)

- `jokers`: +28 ability features (`15 -> 43`), `shop`: +28 joker ability features
  (`16 -> 44`), `pack`: +5 joker functional stats +28 ability features (`15 -> 48`),
  `boss`: +3 normalized orbital hand ids for Small/Big/Boss (`75 -> 78`).
- `GLOBAL_TOKEN_DIM_V10 = 211` (same v9 prefix), `GROUP_FLAT_DIM_V10 = 1497`
  (`offsets = [0,128,558,562,914,1154,1232,1316,1416,1449,1497]`).
- Every v10 group row keeps the v8/v9 prefix bit-identical; Rust/Python encoders stay
  1:1 bit-exact on the appended block. Dead-slot allowlist adds `v10_zero_drop` with the
  same legacy padding slots (jokers 14, pack 14, boss 63, deck_summary 44..47).

### Warm-start and RerollBoss alignment

- `adapt_v9_state_dict_to_v10` zero-pads only the jokers/shop/pack/boss group projection
  weights (keys unchanged); `load_token_checkpoint` accepts
  `allow_v9_to_v10_warmstart=True` + `target_obs_version="v10_zero_drop"` (also v8->v10 when
  both v8->v9 and v9->v10 flags are set). New columns initialize to `0.0`, preserving
  step-0 outputs (`<=1e-6`, regression-tested on CPU) while enabling the new public inputs.
- RerollBoss alignment: Rust `ActionMask.can_reroll_boss` / macro slot 33 / pointer type 16
  (zero entity mask) are covered by a contract test; Python `REQUIRED_MASK_KEYS` and the
  legacy Lua bridge now emit `can_reroll_boss` and `sellable_consumable_indices`, closing the
  schema/obs slot mismatch. Python `_pointer_legal_masks` now also keeps `entity_mask=0` for
  every zero-entity static type (0,1,2,3,4,9,10,12,16), matching Rust pointer.rs. F24
  shop-overflow parity is fixed: entity-bearing pointer types without a representable token
  slot are omitted from `action_type_mask` in both Rust pointer.rs and Python
  `_pointer_legal_masks` (overflow state `action_type_mask=0x620`).

### Pipeline / eval / audit / live-adapter follow-up

- `scripts/run_v38_pipeline.py`, `run_v32a_converge.py`, `run_v31c_converge.py`,
  `train_token_ppo.py`, `eval_token_transformer.py`, `eval_closed_loop_search.py`,
  `eval_shop_search.py`, `audit_gold_losses.py`, and `audit_resolver_ceiling_pointer.py`
  accept `v10_zero_drop`; the pipeline propagates `--obs-version` to direct and segment
  training and forwards `--allow-v9-to-v10-warmstart` when requested. Audit scripts decode
  group flat rows by width (v7 666 / v8-v9 825 / v10 1497).
- The live balatrobot adapter translates raw public `ability` payloads (including `Xmult`
  aliases and JSON `extra`) into the 26 flat F2 schema keys for both `JokerView` (face-down
  hidden cards zero the payload) and `ShopItemView`; a synthetic test feeds the translated
  snapshot through native `encode_entity_tokens_json(..., "v10_zero_drop", ...)`.
- `load_token_checkpoint` records `zero_padded_groups` metadata for v8->v10 warm-start;
  `_clamp_finite` preserves IEEE `-0.0` exactly like Rust `f64::clamp` (bitwise parity test).

## F6 / F10 P2 closure and `v11_zero_drop_p2` layout (Stage 2B)

F6 (round/usage public counters) and F10 (`last_tarot_planet` key identity) are mapped in the
opt-in append-only observation version `v11_zero_drop_p2` (alias `v11`). Defaults stay unchanged
(`v7` default; `v11_zero_drop_p2` is opt-in).

### Schema / Public-State-Only extraction (F6)

Seven public `StateSnapshot` fields (`#[serde(default)]`, Rust/Python JSON 1:1 via fixtures):

| StateSnapshot field | Public source (`jackdaw_core::Game`) | v11 GLOBAL slot |
| --- | --- | ---: |
| `round_hands_played` | `gs.current_round.hands_played` | 211 |
| `round_discards_used` | `gs.current_round.discards_used` | 212 |
| `round_cash_out` | `gs.sim.pending_cashout` | 213 |
| `usage_tarot` | `gs.consumeable_usage.totals["tarot"]` | 214 |
| `usage_planet` | `gs.consumeable_usage.totals["planet"]` | 215 |
| `usage_spectral` | `gs.consumeable_usage.totals["spectral"]` | 216 |
| `usage_all` | `gs.consumeable_usage.totals["all"]` | 217 |

All seven mirror public `PlayerView` `current_round` counters / `cash_out` and the public
`consumeable_usage` totals map; no hidden RNG, draw order, or unrevealed data is consulted.
Counters use `max(0.0) as u32` truncation in extraction (same convention as `hands_left` /
`discards_left`); `round_cash_out` stays `f64`.

### `v11_zero_drop_p2` token layout (append-only GLOBAL only)

- `GLOBAL_TOKEN_DIM_V11 = 252` (`211 -> 252`, +41). `v9`/`v10` prefixes `GLOBAL[0..211]`
  remain bit-exact, including the original `GLOBAL[176]` `last_tarot_planet` presence boolean.
- No token slots added (`TOKEN_SEQ_LEN = 49`, `ENTITY_SLOTS = 48`); group dims and flat group
  layout are identical to v10 (`GROUP_FLAT_DIM_V11 = 1497`,
  `offsets = [0,128,558,562,914,1154,1232,1316,1416,1449,1497]`); `physics_summary` stays
  64-d unchanged. Only `GLOBAL[211..252]` is appended (F6 7 + F10 34).
- F6 normalization (Rust/Python bit-exact, bounded):
  - `round_hands_played / 8` clamped `[0, 2]`
  - `round_discards_used / 6` clamped `[0, 2]`
  - `log1p(max(round_cash_out, 0)) / 4` clamped `[0, 3]`
  - `log1p(usage_*) / 4` clamped `[0, 3]` for `tarot`, `planet`, `spectral`, `all`
- F10 `last_tarot_planet` canonical one-hot at `GLOBAL[218..252]` (34 dims, canonical order =
  22 Tarot then 12 Planet, matching repo consumable key spellings incl. `c_heirophant`):
  - Tarot: `c_fool, c_magician, c_high_priestess, c_empress, c_emperor, c_heirophant,
    c_lovers, c_chariot, c_justice, c_hermit, c_wheel_of_fortune, c_strength, c_hanged_man,
    c_death, c_temperance, c_devil, c_tower, c_star, c_moon, c_sun, c_judgement, c_world`
  - Planet: `c_pluto, c_mercury, c_uranus, c_venus, c_saturn, c_jupiter, c_earth, c_mars,
    c_neptune, c_planet_x, c_ceres, c_eris`
  - Unknown/non-Tarot/Planet keys (e.g. Spectral) and `None` leave all 34 dims zero; `g[176]`
    presence remains unchanged in the prefix.

Rust `TokenVersion::V11ZeroDropP2` / Python `normalize_obs_version` are registered in the
SSOT (`obs_versions.py` + `token_encoder.rs`); CLI choices, token encoders, checkpoint/model
config, pipeline/converge drivers, audits, exit dataset validator, and eval scripts consume
the SSOT and accept `v11_zero_drop_p2` automatically.

### Warm-start (strict opt-in, function-preserving)

- `--allow-v9-to-v11-warmstart` (`allow_v9_to_v11_warmstart`): v9 -> v11 widens v9->v10 group
  projection columns (jokers/shop/pack/boss) and `global_proj.0.weight` `211 -> 252` to exact
  `0.0`; existing columns/keys/group weights are bit-identical except appended zero columns.
- `--allow-v10-to-v11-warmstart` (`allow_v10_to_v11_warmstart`): v10 -> v11 widens only
  `global_proj.0.weight` new columns `[:, 211:252]` to exact `0.0`; group weights/keys are
  unchanged (`adapt_v10_state_dict_to_v11`).
- v8 -> v11 requires the three sequential flags (`allow_v8_to_v9_warmstart` +
  `allow_v9_to_v10_warmstart` + `allow_v10_to_v11_warmstart`). Existing v8->v9, v8->v10 and
  v9->v10 strict/opt-in behavior is preserved; missing flags fail fast with
  `ObsVersionMismatchError`/`ValueError`.
- Warm-start metadata is recorded under `online_state["warm_start"]` with `from`, `to`,
  `zero_padded_global_columns`, `group_dims_from/to`, `zero_padded_groups`, and
  `optimizer_reset: true` (optimizer is freshly created/reset as in the existing pattern).
- Step-0 parity tests use synthetic pointer_v1 + subset scorer + p_win checkpoints and
  arbitrary non-zero F6/F10 inputs, proving `policy_logits`, `value`, `p_win_prob`,
  `pointer_entity_logits`, `play_subset_logits`, `disc_subset_logits` parity (`<=1e-6`) for
  both v9->v11 and v10->v11.

### P2 allowlist closure (`public_field_allowlist.json` / `unrepresentable_actions.json`)

- Sealed/mapped: F1, F2, F3, F6, F8, F10.
- `EXPLICIT_EXCLUDE` closed with `mapped`/`intentional_omit` statuses + rationale (`public_field_allowlist.json` closed leaves use `"f_tag": null` / `"id"`; `unrepresentable_actions.json` entries `F18..F26` retain `"f_tag"`):
  - Field allowlist (`explicit_exclude_registry`): **F4** (intentional_omit), **F9**
    (intentional_omit), **F11** (mapped), **F13** (intentional_omit), **F14**
    (intentional_omit), **F15** (intentional_omit). Corresponding `player_view_leaves`
    entries were reclassified (F4/F9/F15/F6 leftovers -> `intentional_omit`; F6 mapped paths
    `current_round.hands_played/discards_used/cash_out`, `consumable_usage.*` -> `mapped`;
    new 7 schema fields -> `mapped`).
  - Pointer manifest (`unrepresentable_actions.json`): **F18, F19, F20, F21, F22, F23, F24,
    F25, F26** marked `status: intentional_omit` + rationale (behavior contract-pinned).
- Remaining known gaps (`known_gap_registry` with `priority: OPTIONAL_LOW`):
  **F5, F7, F12, F16, F17**. Later `v41/v12` manifest additions in `public_field_allowlist.json`
  also record `strategic_missing_registry` (`F4, F5, F7, F12, F16, F17, blind.dollars, blinds.*.chips`)
  and `structural_dead_slot_notes` (`v11_global_213_round_cash_out`).
- **F24** (shop-overflow Rust/Python pointer action-type mask divergence) is **resolved**:
  overwhelmed entity slots beyond the 8 shop token cap expose neither action bit nor entity
  slot in both Rust and Python, and the pointer known-gap allowlist is empty (exception
  count 0).

`crates/balatro-core/tests/public_field_contract.rs` validates the closure registry and
F6/F10 extraction+encoding; `tests/unit/test_zero_drop_sensitivity.py` verifies F6 7-field
mutation only affects v11 appended slots, F10 34 key one-hots / None all-zero, v9/v10 prefix
bit-exactness, and extends the dead-slot corpus with all F6 fields + 34 keys. Fixtures were
regenerated (`cargo run -p balatro-infer --features legacy-heuristic -- --export-fixtures
tests/fixtures`), and `scripts/verify_solver_signoff.py` checks v8/v9/v10/v11 parity
`max_abs_diff = 0.0` with v11 global/group prefix checks.
