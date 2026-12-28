# Zero-Drop Contract Notes (F1 Verification Memo)

Scope: read-only verification of public-state visibility for the four joker-named round card
values. Production code (`src/balatro_fsd`, `crates/balatro-core/src`, `crates/balatro-py`,
`crates/balatro-infer`, `vendor/jackdaw-balatro`) is unchanged in this phase.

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

### Current extraction and routing (leak)

`crates/balatro-core/src/extract.rs:628-635` extracts the fields unconditionally from
`GameState.current_round` on every snapshot:
- `round_idol_suit`, `round_idol_rank`, `round_mail_rank`, `round_ancient_suit`, and
  `round_castle_suit` are populated even when no relevant joker is visible/owned.
- `physics_summary.rs:266-298` (`fill_snapshot_physics`) then routes them into fixed
  `physics_summary` slots 33..42 (`ROUND_IDOL_SUIT_VALID/ID`, `ROUND_IDOL_RANK_VALID/ID`,
  `ROUND_MAIL_RANK_VALID/ID`, `ROUND_ANCIENT_SUIT_VALID/ID`,
  `ROUND_CASTLE_SUIT_VALID/ID`; constants at `physics_summary.rs:49-58`).

### Verdict

**F1 P1 hidden RNG leak — not an intended public field.** The conditional visibility in
`player_view.rs:270-300` is the contract; unconditional extraction at `extract.rs:628-635`
and unconditional physics_summary filling leak hidden round-card values when the joker is
absent or face-down. When the relevant joker is face-up in Jokers/ShopJokers/PackCards the
value is public and PlayerView exposes it, but the snapshot currently cannot distinguish
those cases.

## Contract pinning (this phase)

- `crates/balatro-core/tests/public_field_contract.rs::f1_round_card_visibility_contract`
  asserts: PlayerView hides all four fields with no relevant joker; face-up joker in
  Jokers/ShopJokers/PackCards exposes the value; face-down joker hides it; and current
  `extract_snapshot` still fills all four fields (pinned `known_gap_p1` / `F1` in
  `crates/balatro-core/tests/manifests/public_field_allowlist.json`).
- `tests/unit/test_zero_drop_sensitivity.py` pins the F1 physics_summary slot 33..42
  sensitivity/leak current behavior and records F1 in the known-gap registry.
