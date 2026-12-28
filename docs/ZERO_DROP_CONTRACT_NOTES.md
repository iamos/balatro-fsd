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
