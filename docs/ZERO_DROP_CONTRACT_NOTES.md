# Zero-Drop Contract Notes (F1 Verification Memo)

Scope: read-only verification of public-state visibility for the four joker-named round card
values. F1 was confirmed as a P1 hidden RNG leak in the verification phase and is sealed in
this fix commit; other zero-drop findings (F2..F17) and production paths outside F1 remain
unchanged. `vendor/jackdaw-balatro` stays byte-identical (0 diff).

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
  every zero-entity static type (0,1,2,3,4,9,10,12,16), matching Rust pointer.rs; the F24
  known-gap entry now covers only shop-overflow action-bit divergence.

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
