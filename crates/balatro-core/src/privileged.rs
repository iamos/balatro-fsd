//! Training-only privileged critic features.
//!
//! These features deliberately read hidden draw-pile information that is **not** part of
//! `StateSnapshot`, the entity-token actor input, the Lua bridge schema, or `NativeEvalArena`.
//! They may only be passed to the asymmetric critic; actor/policy logits must never depend on
//! them. Raw RNG seeds/streams are intentionally excluded.
//!
//! Layout (`PRIV_DIM = 32`):
//!   0..4   top 1..4 draw-pile cards' rank value / 14 (draw order: last deck card first)
//!   4..8   top 8 draw-pile cards' suit fractions (Hearts, Diamonds, Clubs, Spades)
//!   8      top 8 enhanced fraction
//!   9      top 8 Steel Card fraction
//!   10     top 8 Glass Card fraction
//!   11     top 8 edition fraction
//!   12     top 8 Polychrome edition fraction
//!   13     top 8 seal fraction
//!   14..18 top 8 Red / Blue / Purple / Gold seal fractions
//!   18     remaining draw-pile size / 52
//!   19     draw-pile empty flag
//!   20     remaining draw-pile enhanced fraction
//!   21     remaining draw-pile edition fraction
//!   22     remaining draw-pile seal fraction
//!   23     next ante / 8
//!   24     blind_on_deck slot (0 none, 1/3 Small, 2/3 Big, 1 Boss)
//!   25     sim pending tag packs count / 4
//!   26     sim pending deck-bottom cards count / 8
//!   27     sim pending cashout flag
//!   28     sim shop_d6ed flag
//!   29     sim shop_free flag
//!   30     sim last_blind_was_boss flag
//!   31     round_resets.boss_rerolled flag

use jackdaw_core::card::{EditionKind, Seal, Suit};
use jackdaw_core::game::Game;
use jackdaw_core::state::BlindSlot;
use jackdaw_data::CenterSet;

pub const PRIV_DIM: usize = 32;

/// Number of cards from the top of the draw pile summarized in the privileged vector.
pub const PRIV_TOP_N: usize = 8;

#[inline]
fn flag(value: bool) -> f32 {
    if value { 1.0 } else { 0.0 }
}

#[inline]
fn suit_index(suit: Suit) -> usize {
    match suit {
        Suit::Hearts => 0,
        Suit::Diamonds => 1,
        Suit::Clubs => 2,
        Suit::Spades => 3,
    }
}

/// Build the training-only privileged critic vector for `game`.
///
/// Draw order follows `Areas::draw_cards`: for `AreaType::Deck`, `Draw::Next` pops the last
/// card first, so the top of the draw pile is the tail of `gs.areas.deck()` reversed.
pub fn privileged_vec(game: &Game) -> [f32; PRIV_DIM] {
    let gs = &game.gs;
    let deck = gs.areas.deck();
    let deck_len = deck.len();
    let mut out = [0.0f32; PRIV_DIM];

    // Top N cards in actual draw order (last card of the deck area is drawn first) — zero alloc.
    let mut suit_counts = [0.0f32; 4];
    for (i, card) in deck.iter().rev().take(PRIV_TOP_N).enumerate() {
        if let Some(base) = card.base.as_ref() {
            if i < 4 {
                out[i] = base.value.id() as f32 / 14.0;
            }
            suit_counts[suit_index(base.suit)] += 1.0;
        }
        let key = card.center.key();
        let enhanced = card.set() == CenterSet::Enhanced;
        if enhanced {
            out[8] += 1.0;
            if key == "m_steel" {
                out[9] += 1.0;
            } else if key == "m_glass" {
                out[10] += 1.0;
            }
        }
        if let Some(edition) = card.edition {
            out[11] += 1.0;
            if edition.kind == EditionKind::Polychrome {
                out[12] += 1.0;
            }
        }
        if let Some(seal) = card.seal {
            out[13] += 1.0;
            match seal {
                Seal::Red => out[14] += 1.0,
                Seal::Blue => out[15] += 1.0,
                Seal::Purple => out[16] += 1.0,
                Seal::Gold => out[17] += 1.0,
            }
        }
    }
    let top_denom = PRIV_TOP_N as f32;
    for (slot, count) in suit_counts.iter().enumerate() {
        out[4 + slot] = *count / top_denom;
    }
    for value in &mut out[8..18] {
        *value /= top_denom;
    }

    out[18] = (deck_len as f32 / 52.0).clamp(0.0, 2.0);
    out[19] = flag(deck_len == 0);

    // Remaining draw-pile composition (not just the top N cards).
    let mut rem_enhanced = 0u32;
    let mut rem_edition = 0u32;
    let mut rem_seal = 0u32;
    for card in deck.iter() {
        if card.set() == CenterSet::Enhanced {
            rem_enhanced += 1;
        }
        if card.edition.is_some() {
            rem_edition += 1;
        }
        if card.seal.is_some() {
            rem_seal += 1;
        }
    }
    let rem_denom = deck_len.max(1) as f32;
    out[20] = rem_enhanced as f32 / rem_denom;
    out[21] = rem_edition as f32 / rem_denom;
    out[22] = rem_seal as f32 / rem_denom;

    out[23] = (gs.round_resets.ante.max(0.0) as f32 / 8.0).clamp(0.0, 2.0);
    out[24] = match gs.blind_on_deck {
        None => 0.0,
        Some(BlindSlot::Small) => 1.0 / 3.0,
        Some(BlindSlot::Big) => 2.0 / 3.0,
        Some(BlindSlot::Boss) => 1.0,
    };
    out[25] = (gs.sim.pending_tag_packs.len() as f32 / 4.0).min(1.0);
    out[26] = (gs.sim.pending_deck_bottom.len() as f32 / 8.0).min(1.0);
    out[27] = flag(gs.sim.pending_cashout > 0.0);
    out[28] = flag(gs.sim.shop_d6ed);
    out[29] = flag(gs.sim.shop_free);
    out[30] = flag(gs.sim.last_blind_was_boss);
    out[31] = flag(gs.round_resets.boss_rerolled);

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use jackdaw_core::rng::Rng;
    use jackdaw_core::run::RunSpec;
    use jackdaw_data::centers;

    fn test_game(seed: &str) -> Game {
        Game::new_run(&RunSpec {
            back: centers::B_RED,
            stake: 1,
            seed: seed.to_string(),
            challenge: None,
        })
        .expect("run")
    }

    #[test]
    fn privileged_vec_is_finite_deterministic_and_rng_independent() {
        let mut game = test_game("PRIV_TEST_SEED");
        let v1 = privileged_vec(&game);
        assert_eq!(v1.len(), PRIV_DIM);
        assert!(v1.iter().all(|x| x.is_finite()));
        assert_eq!(v1, privileged_vec(&game));
        assert!(v1[18] > 0.0, "starting deck should be non-empty");

        // Raw RNG seed/stream state must never leak into privileged features.
        game.gs.rng = Rng::new("DIFFERENT_RAW_RNG_SEED");
        let _ = game.gs.rng.random("unrelated_stream");
        assert_eq!(v1, privileged_vec(&game));

        let mut flagged = test_game("PRIV_TEST_SEED");
        flagged.gs.sim.shop_d6ed = true;
        flagged.gs.sim.shop_free = true;
        flagged.gs.sim.last_blind_was_boss = true;
        flagged.gs.round_resets.boss_rerolled = true;
        flagged.gs.sim.pending_cashout = 3.0;
        flagged.gs.sim.pending_tag_packs = vec![centers::C_FAMILIAR];
        let v2 = privileged_vec(&flagged);
        assert_eq!(v2[27], 1.0);
        assert_eq!(v2[28], 1.0);
        assert_eq!(v2[29], 1.0);
        assert_eq!(v2[30], 1.0);
        assert_eq!(v2[31], 1.0);
        assert_eq!(v2[25], 0.25);
    }
}
