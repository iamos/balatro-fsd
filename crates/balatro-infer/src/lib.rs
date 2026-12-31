//! Strategy policy abstraction, upgraded economy/shop heuristic, UXGuard, and HTTP sidecar.

pub mod anytime_pimc;
pub mod closed_loop;
pub mod closed_loop_pool;
pub mod eval_arena;
pub mod hybrid_env;
pub mod live_frame;
pub mod live_order;
pub mod lookahead;
pub use live_order::{
    JokerReorderPlan, joker_reorder_from_game, joker_reorder_from_snapshot,
    public_game_from_snapshot,
};
#[cfg(feature = "legacy-heuristic")]
pub mod server;

/// Upper bounds for Python-callable native entry points. These are intentionally well above
/// normal training/eval configurations (n_envs=512, n_threads<=24, ring_cap=512, lookahead
/// candidates<=64) while preventing unbounded allocations or overflowing FFI length math.
pub const MAX_ENV_COUNT: usize = 8192;
pub const MAX_THREAD_COUNT: usize = 128;
pub const MAX_FDR_RING_CAP: usize = 4096;
pub const MAX_LOOKAHEAD_CANDIDATES: usize = 256;
pub const MAX_LOOKAHEAD_SHUFFLES: usize = 64;
pub const MAX_LOOKAHEAD_TOTAL_CANDS: usize = 1 << 20;
pub const MAX_LOOKAHEAD_TOTAL_ROWS: usize = 1 << 23;
pub const MAX_CLOSED_LOOP_WORLDS_PER_CANDIDATE: usize = 1024;
pub const MAX_CLOSED_LOOP_WORLDS: usize = 65536;

#[inline]
pub(crate) fn total_planet_levels_gained(game: &jackdaw_core::game::Game) -> u64 {
    jackdaw_core::hand_eval::HandType::ALL
        .iter()
        .map(|h| (game.gs.hands[h.index()].level.max(1.0) as u64).saturating_sub(1))
        .sum()
}

use balatro_core::{ActionDecision, ActionMask, OperationMode, PhaseKind, StateSnapshot};
use balatro_solver::CombatSolution;
#[cfg(test)]
use balatro_solver::SUBSET_MAX;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Shared RL/physics target-selection and discard helpers (always compiled).
mod action_helpers;
/// Number of pure-physics Discard candidates exposed to the candidate policy head.
pub mod discard_subsets;
pub mod engine;
pub(crate) mod env_common;
#[cfg(feature = "legacy-heuristic")]
pub mod heuristic;

#[cfg(test)]
use action_helpers::choose_discard_indices;
pub use action_helpers::{
    choose_consumable_targets, choose_pack_card_targets, enrich_combat_features,
    extract_discard_candidates, smart_discard_indices,
};
#[cfg(test)]
use discard_subsets::discard_subset_features;
pub use discard_subsets::*;
pub use engine::*;
#[cfg(feature = "legacy-heuristic")]
pub use heuristic::*;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DecideRequest {
    pub mode: OperationMode,
    pub snapshot: StateSnapshot,
    pub mask: ActionMask,
    #[serde(default)]
    pub combat: Option<CombatSolution>,
}

/// Runtime guard context preventing swap/reroll/sell loops across sequential decisions.
#[derive(Clone, Debug, Default)]
pub struct GuardContext {
    pub swaps_this_hand: usize,
    pub rerolls_this_shop: usize,
    pub sells_this_shop: usize,
    last_phase: Option<PhaseKind>,
    last_round: u32,
}

impl GuardContext {
    pub fn on_phase(&mut self, phase: PhaseKind, round: u32) {
        if self.last_phase != Some(phase) || self.last_round != round {
            if phase != PhaseKind::SelectingHand {
                self.swaps_this_hand = 0;
            }
            if phase != PhaseKind::Shop {
                self.rerolls_this_shop = 0;
                self.sells_this_shop = 0;
            }
            self.last_phase = Some(phase);
            self.last_round = round;
        }
    }

    pub fn record_action(&mut self, action: &Value) {
        match action.get(0).and_then(Value::as_str) {
            Some("SwapJokersRight") | Some("SwapJokersLeft") => self.swaps_this_hand += 1,
            Some("PlayHand") | Some("Discard") => self.swaps_this_hand = 0,
            Some("Reroll") => self.rerolls_this_shop += 1,
            Some("SellCard") => self.sells_this_shop += 1,
            _ => {}
        }
    }
}

/// Pluggable strategic policy interface (replaceable later by System 1 API or MLX/PyTorch RL).
pub trait StrategyPolicy: Send + Sync {
    fn name(&self) -> &'static str;

    fn decide(
        &self,
        snapshot: &StateSnapshot,
        mask: &ActionMask,
        combat: Option<&CombatSolution>,
        guard: &GuardContext,
    ) -> ActionDecision;
}

#[cfg(test)]
mod tests {
    use balatro_core::{extract_action_mask, extract_snapshot};
    use jackdaw_core::action::Action;
    use jackdaw_core::game::Game;
    use jackdaw_core::run::RunSpec;
    use jackdaw_data::centers;

    use super::*;

    #[cfg(feature = "legacy-heuristic")]
    #[test]
    fn operation_mode_gates_execution_consistently() {
        let mut game = Game::new_run(&RunSpec {
            back: centers::B_RED,
            stake: 1,
            seed: "INFER_MODE_TEST".to_string(),
            challenge: None,
        })
        .expect("new_run");

        let mut engine = DecisionEngine::heuristic();
        let blind_req = DecideRequest {
            mode: OperationMode::Advisor,
            snapshot: extract_snapshot(&game),
            mask: extract_action_mask(&game),
            combat: None,
        };
        assert!(!engine.decide_request(&blind_req).should_execute);

        let blind_auto = DecideRequest {
            mode: OperationMode::Autopilot,
            ..blind_req.clone()
        };
        assert!(!engine.decide_request(&blind_auto).should_execute);

        let blind_fsd = DecideRequest {
            mode: OperationMode::Fsd,
            ..blind_req
        };
        assert!(engine.decide_request(&blind_fsd).should_execute);

        game.step(&Action::SelectBlind).expect("select blind");
        let hand_auto = DecideRequest {
            mode: OperationMode::Autopilot,
            snapshot: extract_snapshot(&game),
            mask: extract_action_mask(&game),
            combat: balatro_solver::solve_combat(&game),
        };
        let dec = engine.decide_request(&hand_auto);
        assert!(dec.should_execute);
        assert!(dec.action.is_some());
    }

    #[test]
    fn discard_subsets_are_sorted_bounded_and_handle_forced_and_phase() {
        let mut game = Game::new_run(&RunSpec {
            back: centers::B_RED,
            stake: 1,
            seed: "DISCARD_SUBSET_TEST".to_string(),
            challenge: None,
        })
        .expect("new_run");
        let snap0 = extract_snapshot(&game);
        let mask0 = extract_action_mask(&game);
        let mut out = Vec::new();
        extract_discard_subsets(&snap0, &mask0, &mut out);
        assert!(out.is_empty(), "BlindSelect has no discard subsets");

        game.step(&Action::SelectBlind).expect("select blind");
        let snap = extract_snapshot(&game);
        let mask = extract_action_mask(&game);
        extract_discard_subsets(&snap, &mask, &mut out);
        let n = snap.hand.len();
        assert!(!out.is_empty());
        assert!(out.len() <= SUBSET_MAX);
        let mut seen = std::collections::BTreeSet::new();
        let mut prev_key = f32::MAX;
        for item in &out {
            assert_ne!(item.mask, 0);
            assert!(seen.insert(item.mask));
            let pop = item.mask.count_ones() as usize;
            assert!((1..=5).contains(&pop));
            assert_eq!(item.mask >> n.min(16), 0);
            for &v in &item.feats {
                assert!(v.is_finite());
            }
            assert!((0.0..=1.0).contains(&item.feats[0]));
            assert!((0.0..=11.0).contains(&item.feats[1]));
            assert!((0.0..=1.0).contains(&item.feats[2]));
            assert!((0.0..=2.8).contains(&item.feats[3]));
            assert!((0.0..=2.4).contains(&item.feats[4]));
            assert!(item.feats[5] == 0.0 || item.feats[5] == 1.0);
            for &v in &item.feats[6..10] {
                assert!((0.0..=2.0).contains(&v));
            }
            // Feature sum is proportional to the sort key (kept_max_rank + kept_max_suit).
            let key = item.feats[2] + item.feats[3];
            assert!(key <= prev_key + 1e-5);
            prev_key = key;
        }
        // Forced card must be in every discard subset.
        let mut forced_snap = snap.clone();
        if let Some(card) = forced_snap.hand.get_mut(2) {
            card.forced_selection = true;
        }
        let mut forced_mask = mask.clone();
        if forced_mask.forced_hand_indices.is_empty() {
            forced_mask.forced_hand_indices.push(2);
        }
        extract_discard_subsets(&forced_snap, &forced_mask, &mut out);
        assert!(!out.is_empty());
        for item in &out {
            assert_ne!(item.mask & (1u16 << 2), 0);
        }
        // Discard unavailable -> empty.
        let mut no_discard = mask.clone();
        no_discard.can_discard = false;
        extract_discard_subsets(&snap, &no_discard, &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn discard_subset_features_count_kept_and_discarded_attributes_without_debuffed() {
        let mut game = Game::new_run(&RunSpec {
            back: centers::B_RED,
            stake: 1,
            seed: "DISCARD_SUBSET_ATTR_TEST".to_string(),
            challenge: None,
        })
        .expect("new_run");
        game.step(&Action::SelectBlind).expect("select blind");
        let mut snap = extract_snapshot(&game);
        assert!(snap.hand.len() >= 7);
        for card in &mut snap.hand {
            card.enhancement = None;
            card.seal = None;
            card.debuffed = false;
        }
        snap.hand[0].enhancement = Some("m_steel".to_string().into());
        snap.hand[1].seal = Some("Blue".to_string().into());
        snap.hand[2].enhancement = Some("m_gold".to_string().into());
        snap.hand[3].seal = Some("Purple".to_string().into());
        snap.hand[4].enhancement = Some("m_steel".to_string().into());
        snap.hand[4].debuffed = true;
        snap.hand[5].seal = Some("Purple".to_string().into());
        snap.hand[5].debuffed = true;
        snap.hand[6].seal = Some("Blue".to_string().into());
        snap.hand[6].debuffed = true;
        let hand_len = snap.hand.len();
        let mut discarded = vec![false; hand_len];
        discarded[3] = true;
        discarded[5] = true;
        let (feats, _key) = discard_subset_features(&snap, &discarded, 2);
        assert_eq!(feats.len(), 10);
        for (i, &v) in feats.iter().enumerate() {
            assert!(v.is_finite(), "feat {i} not finite");
        }
        assert!((feats[6] - 0.2).abs() < 1e-6, "kept steel: {}", feats[6]);
        assert!(
            (feats[7] - 0.2).abs() < 1e-6,
            "kept blue seal: {}",
            feats[7]
        );
        assert!((feats[8] - 0.2).abs() < 1e-6, "kept gold: {}", feats[8]);
        assert!(
            (feats[9] - 0.2).abs() < 1e-6,
            "discarded purple seal: {}",
            feats[9]
        );
    }

    #[cfg(feature = "legacy-heuristic")]
    #[test]
    fn cerulean_bell_discard_includes_forced_card() {
        let mut game = Game::new_run(&RunSpec {
            back: centers::B_RED,
            stake: 1,
            seed: "CERULEAN_TEST".to_string(),
            challenge: None,
        })
        .expect("new_run");
        game.step(&Action::SelectBlind).expect("select blind");
        game.gs.areas.hand_mut()[2].ability.forced_selection = true;
        if let Some(blind) = game.gs.blind.as_mut() {
            blind.chips = 1_000_000.0;
        }

        let mut engine = DecisionEngine::heuristic();
        let req = DecideRequest {
            mode: OperationMode::Fsd,
            snapshot: extract_snapshot(&game),
            mask: extract_action_mask(&game),
            combat: balatro_solver::solve_combat(&game),
        };
        let dec = engine.decide_request(&req);
        let act = dec.action.expect("action");
        let indices = act[1].as_array().expect("indices array");
        assert!(
            indices.iter().any(|v| v.as_u64() == Some(2)),
            "action {act} must include forced index 2"
        );
    }

    #[test]
    fn choose_consumable_targets_death_and_hanged_man() {
        let mut game = Game::new_run(&RunSpec {
            back: centers::B_RED,
            stake: 1,
            seed: "CONSUMABLE_TGT_TEST".to_string(),
            challenge: None,
        })
        .expect("new_run");
        game.step(&Action::SelectBlind).expect("select blind");

        // Ensure index 0 is low-value 2 and index 4 is high-value Polychrome Ace so Death should pick [0, 4]
        // (rightmost index 4 copied onto leftmost index 0) and Hanged Man should target lowest cards.
        let ctx = jackdaw_core::card::CostContext::default();
        let low_front = jackdaw_core::card::Base::front_for(
            jackdaw_core::card::Suit::Clubs,
            jackdaw_core::card::Rank::Two,
        );
        let card_low =
            jackdaw_core::card::Card::new(9001, centers::C_BASE, Some(low_front), 0.0, &ctx);

        let high_front = jackdaw_core::card::Base::front_for(
            jackdaw_core::card::Suit::Hearts,
            jackdaw_core::card::Rank::Ace,
        );
        let mut card_high =
            jackdaw_core::card::Card::new(9002, centers::C_BASE, Some(high_front), 0.0, &ctx);
        card_high.edition = Some(jackdaw_core::card::Edition::new(
            jackdaw_core::card::EditionKind::Polychrome,
        ));

        let mut hand_cards = game.gs.areas.hand().to_vec();
        hand_cards[0] = card_low;
        hand_cards[4] = card_high;
        game.gs
            .areas
            .set(jackdaw_core::area::AreaId::Hand, hand_cards);

        let death = jackdaw_core::card::Card::new(9003, centers::C_DEATH, None, 0.0, &ctx);
        let hanged = jackdaw_core::card::Card::new(9004, centers::C_HANGED_MAN, None, 0.0, &ctx);
        game.gs
            .areas
            .push(jackdaw_core::area::AreaId::Consumables, death);
        game.gs
            .areas
            .push(jackdaw_core::area::AreaId::Consumables, hanged);

        let snap = extract_snapshot(&game);
        let mask = extract_action_mask(&game);

        let death_targets = choose_consumable_targets(&snap, &mask, 0).expect("death targets");
        assert_eq!(death_targets.len(), 2);
        assert!(death_targets[0] < death_targets[1]);
        assert_eq!(
            death_targets[1], 4,
            "rightmost copy source should be index 4"
        );

        let hm_targets = choose_consumable_targets(&snap, &mask, 1).expect("hanged man targets");
        assert_eq!(hm_targets.len(), 2);
        assert!(
            hm_targets.contains(&0),
            "hanged man should destroy weak index 0"
        );
        assert!(
            !hm_targets.contains(&4),
            "hanged man must spare high-value Polychrome Ace at index 4"
        );
    }

    #[test]
    fn choose_pack_card_targets_death_and_hanged_man() {
        use jackdaw_core::game::LuaState;
        use jackdaw_core::state::{PackState, Phase};

        let mut game = Game::new_run(&RunSpec {
            back: centers::B_RED,
            stake: 1,
            seed: "PACK_TARGET_TEST".to_string(),
            challenge: None,
        })
        .expect("new_run");
        game.step(&Action::SelectBlind).expect("select blind");

        let ctx = jackdaw_core::card::CostContext::default();
        let low_front = jackdaw_core::card::Base::front_for(
            jackdaw_core::card::Suit::Clubs,
            jackdaw_core::card::Rank::Two,
        );
        let card_low =
            jackdaw_core::card::Card::new(9201, centers::C_BASE, Some(low_front), 0.0, &ctx);
        let high_front = jackdaw_core::card::Base::front_for(
            jackdaw_core::card::Suit::Hearts,
            jackdaw_core::card::Rank::Ace,
        );
        let mut card_high =
            jackdaw_core::card::Card::new(9202, centers::C_BASE, Some(high_front), 0.0, &ctx);
        card_high.edition = Some(jackdaw_core::card::Edition::new(
            jackdaw_core::card::EditionKind::Polychrome,
        ));

        let mut hand_cards = game.gs.areas.hand().to_vec();
        hand_cards[0] = card_low;
        hand_cards[4] = card_high;
        game.gs
            .areas
            .set(jackdaw_core::area::AreaId::Hand, hand_cards);

        let death = jackdaw_core::card::Card::new(9203, centers::C_DEATH, None, 0.0, &ctx);
        let hanged = jackdaw_core::card::Card::new(9204, centers::C_HANGED_MAN, None, 0.0, &ctx);
        game.gs
            .areas
            .push(jackdaw_core::area::AreaId::PackCards, death);
        game.gs
            .areas
            .push(jackdaw_core::area::AreaId::PackCards, hanged);
        game.gs.phase = Phase::PackOpening;
        game.rt.state = LuaState::TarotPack;
        game.rt.state_complete = true;
        game.gs.pack = Some(PackState {
            kind: "Arcana".to_string(),
            choices_remaining: 2.0,
            dealt: Vec::new(),
            return_phase: Phase::Shop,
        });

        let snap = extract_snapshot(&game);
        let mask = extract_action_mask(&game);
        assert!(
            mask.pickable_pack_choices.iter().any(|c| c.index == 0),
            "Death pack card must be pickable: {:?}",
            mask.pickable_pack_choices
        );
        assert!(mask.pickable_pack_choices.iter().any(|c| c.index == 1));

        let death_targets = choose_pack_card_targets(&snap, &mask, 0).expect("death targets");
        assert_eq!(death_targets.len(), 2);
        assert!(death_targets[0] < death_targets[1]);
        assert_eq!(
            death_targets[1], 4,
            "pack Death should copy high-value index 4 onto index 0"
        );

        let hm_targets = choose_pack_card_targets(&snap, &mask, 1).expect("hanged man targets");
        assert_eq!(hm_targets.len(), 2);
        assert!(
            hm_targets.contains(&0),
            "pack Hanged Man should destroy weak index 0"
        );
        assert!(
            !hm_targets.contains(&4),
            "pack Hanged Man must spare high-value Polychrome Ace at index 4"
        );
    }

    #[test]
    fn smart_discard_preserves_steel_and_prefers_purple_seal() {
        let mut game = Game::new_run(&RunSpec {
            back: centers::B_RED,
            stake: 1,
            seed: "SMART_DISCARD_V2".to_string(),
            challenge: None,
        })
        .expect("new_run");
        game.step(&Action::SelectBlind).expect("select blind");

        let mut hand_cards = game.gs.areas.hand().to_vec();
        let ctx = jackdaw_core::card::CostContext::default();
        let low_front = jackdaw_core::card::Base::front_for(
            jackdaw_core::card::Suit::Spades,
            jackdaw_core::card::Rank::Three,
        );
        let steel_card =
            jackdaw_core::card::Card::new(9101, centers::M_STEEL, Some(low_front), 0.0, &ctx);
        let mut purple_card =
            jackdaw_core::card::Card::new(9102, centers::C_BASE, Some(low_front), 0.0, &ctx);
        purple_card.seal = Some(jackdaw_core::card::Seal::Purple);
        hand_cards[0] = steel_card;
        hand_cards[1] = purple_card;
        game.gs
            .areas
            .set(jackdaw_core::area::AreaId::Hand, hand_cards);

        let snap = extract_snapshot(&game);
        let mask = extract_action_mask(&game);
        let combat = balatro_solver::solve_combat(&game);
        let picks = smart_discard_indices(&snap, &mask, combat.as_ref());
        assert!(
            !picks.contains(&0),
            "smart discard must preserve Steel card"
        );
        assert!(
            picks.contains(&1),
            "smart discard should prioritize Purple Seal card for Tarot"
        );
    }

    #[test]
    fn smart_discard_on_pace_preserves_current_best_hand() {
        let mut game = Game::new_run(&RunSpec {
            back: centers::B_RED,
            stake: 1,
            seed: "SMART_DISCARD_ON_PACE".to_string(),
            challenge: None,
        })
        .expect("new_run");
        game.step(&Action::SelectBlind).expect("select blind");
        let snap = extract_snapshot(&game);
        let mask = extract_action_mask(&game);
        assert!(snap.hand.len() >= 8, "expected full starting hand");
        let combat = balatro_solver::CombatSolution {
            play_indices: vec![0, 1, 2, 3, 4],
            joker_swaps: Vec::new(),
            expected_score: 1_000_000.0,
            hand_type: "Flush".to_string(),
            clears_blind: true,
            top_hands: Vec::new(),
            best_discard_ev: 0.0,
            discard_upgrade_prob: 0.0,
            best_chips: 0.0,
            best_mult: 0.0,
        };
        let picks = smart_discard_indices(&snap, &mask, Some(&combat));
        assert!(!picks.is_empty());
        for protected in [0usize, 1, 2, 3, 4] {
            assert!(
                !picks.contains(&protected),
                "on-pace discard must preserve best-hand card {protected}: {picks:?}"
            );
        }
        let expected_non_play: Vec<usize> = (5..snap.hand.len()).collect();
        let mut got = picks.clone();
        got.sort_unstable();
        assert_eq!(got, expected_non_play);
    }

    fn discard_test_card(rank: &str, suit: &str, index: usize) -> balatro_core::CardView {
        balatro_core::CardView {
            index,
            sort_id: index as u32,
            rank: Some(rank.to_string().into()),
            suit: Some(suit.to_string().into()),
            enhancement: None,
            edition: None,
            seal: None,
            debuffed: false,
            forced_selection: false,
            base_chips: 10.0,
        }
    }

    fn discard_test_snapshot(
        hand: Vec<balatro_core::CardView>,
        pair: Option<(f64, f64)>,
        flush: Option<(f64, f64)>,
    ) -> StateSnapshot {
        let raw: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/selecting_hand.json"))
                .expect("fixture json");
        let mut snap: StateSnapshot =
            serde_json::from_value(raw["snapshot"].clone()).expect("fixture snapshot");
        snap.hand = hand;
        snap.hands_left = 1;
        snap.discards_left = 4;
        snap.blind_chips = 20_000.0;
        snap.chips = 0.0;
        snap.phase = PhaseKind::SelectingHand;
        snap.blind = None;
        snap.round_played_hands = vec![false; 12];
        let mut hands = Vec::new();
        if let Some((chips, mult)) = pair {
            hands.push(balatro_core::schema::PokerHandView {
                name: "Pair".to_string().into(),
                level: 10,
                chips,
                mult,
                played: 0,
            });
        }
        if let Some((chips, mult)) = flush {
            hands.push(balatro_core::schema::PokerHandView {
                name: "Flush".to_string().into(),
                level: 3,
                chips,
                mult,
                played: 0,
            });
        }
        snap.poker_hands = hands;
        snap
    }

    fn discard_test_mask() -> ActionMask {
        let raw: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/selecting_hand.json"))
                .expect("fixture json");
        serde_json::from_value(raw["mask"].clone()).expect("fixture mask")
    }

    #[test]
    fn flush_draw_mode_does_not_break_high_level_pair() {
        // Pair Lv.10 (145 x 11) vs Flush Lv.3 (65 x 8): chasing the flush would destroy the pair.
        let hand = vec![
            discard_test_card("5", "Spades", 0),
            discard_test_card("5", "Hearts", 1),
            discard_test_card("2", "Diamonds", 2),
            discard_test_card("7", "Diamonds", 3),
            discard_test_card("9", "Diamonds", 4),
            discard_test_card("Jack", "Diamonds", 5),
            discard_test_card("3", "Clubs", 6),
            discard_test_card("8", "Spades", 7),
        ];
        let snap = discard_test_snapshot(hand, Some((145.0, 11.0)), Some((65.0, 8.0)));
        let combat = CombatSolution {
            play_indices: vec![0, 1],
            joker_swaps: Vec::new(),
            expected_score: 17_220.0,
            hand_type: "Pair".to_string(),
            clears_blind: false,
            top_hands: Vec::new(),
            best_discard_ev: 0.0,
            discard_upgrade_prob: 0.0,
            best_chips: 0.0,
            best_mult: 0.0,
        };
        let picks = choose_discard_indices(
            &snap,
            &combat.play_indices,
            20_000.0,
            combat.expected_score,
            Some(&combat),
        );
        assert!(
            picks.is_empty(),
            "high-level Pair must not trigger flush-draw mode: {picks:?}"
        );

        // Early game Pair of 2s (20 base) vs Flush (140 base) should still chase the flush draw.
        let hand = vec![
            discard_test_card("2", "Spades", 0),
            discard_test_card("2", "Hearts", 1),
            discard_test_card("4", "Hearts", 2),
            discard_test_card("7", "Hearts", 3),
            discard_test_card("9", "Hearts", 4),
            discard_test_card("3", "Clubs", 5),
        ];
        let mut snap = discard_test_snapshot(hand, Some((10.0, 2.0)), Some((35.0, 4.0)));
        snap.blind_chips = 300.0;
        let combat = CombatSolution {
            play_indices: vec![0, 1],
            joker_swaps: Vec::new(),
            expected_score: 40.0,
            hand_type: "Pair".to_string(),
            clears_blind: false,
            top_hands: Vec::new(),
            best_discard_ev: 0.0,
            discard_upgrade_prob: 0.0,
            best_chips: 0.0,
            best_mult: 0.0,
        };
        let picks = choose_discard_indices(
            &snap,
            &combat.play_indices,
            300.0,
            combat.expected_score,
            Some(&combat),
        );
        assert!(
            picks.contains(&5),
            "early flush draw should discard off-suit junk: {picks:?}"
        );
    }

    #[test]
    fn smart_discard_protects_side_pairs_when_junk_exists() {
        let hand = vec![
            discard_test_card("King", "Spades", 0),
            discard_test_card("King", "Hearts", 1),
            discard_test_card("10", "Clubs", 2),
            discard_test_card("10", "Diamonds", 3),
            discard_test_card("5", "Spades", 4),
            discard_test_card("5", "Hearts", 5),
            discard_test_card("2", "Clubs", 6),
            discard_test_card("7", "Diamonds", 7),
        ];
        let snap = discard_test_snapshot(hand, Some((40.0, 4.0)), Some((35.0, 4.0)));
        let mask = discard_test_mask();
        let combat = CombatSolution {
            play_indices: vec![0, 1],
            joker_swaps: Vec::new(),
            expected_score: 1_600.0,
            hand_type: "Pair".to_string(),
            clears_blind: false,
            top_hands: Vec::new(),
            best_discard_ev: 0.0,
            discard_upgrade_prob: 0.0,
            best_chips: 0.0,
            best_mult: 0.0,
        };
        let picks = smart_discard_indices(&snap, &mask, Some(&combat));
        assert!(
            picks.contains(&6) || picks.contains(&7),
            "junk should be discarded: {picks:?}"
        );
        for pair_idx in [0usize, 1, 2, 3, 4, 5] {
            assert!(
                !picks.contains(&pair_idx),
                "side pair card {pair_idx} must be protected: {picks:?}"
            );
        }
    }

    #[test]
    fn mouth_locked_flush_discards_off_suit_cards() {
        let hand = vec![
            discard_test_card("Ace", "Hearts", 0),
            discard_test_card("King", "Hearts", 1),
            discard_test_card("8", "Hearts", 2),
            discard_test_card("4", "Hearts", 3),
            discard_test_card("2", "Spades", 4),
            discard_test_card("5", "Clubs", 5),
            discard_test_card("7", "Diamonds", 6),
            discard_test_card("9", "Spades", 7),
        ];
        let mut snap = discard_test_snapshot(hand, Some((145.0, 11.0)), Some((65.0, 8.0)));
        snap.blind = Some(balatro_core::BlindView {
            key: Some("bl_mouth".to_string().into()),
            name: "The Mouth".to_string().into(),
            slot: Some("Boss".to_string().into()),
            chips_required: 20_000.0,
            is_boss: true,
            disabled: false,
            ..Default::default()
        });
        snap.round_played_hands = vec![false; 12];
        snap.round_played_hands[6] = true; // Flush locked
        let mask = discard_test_mask();
        let combat = CombatSolution {
            play_indices: vec![0],
            joker_swaps: Vec::new(),
            expected_score: 0.0,
            hand_type: "High Card".to_string(),
            clears_blind: false,
            top_hands: Vec::new(),
            best_discard_ev: 0.0,
            discard_upgrade_prob: 0.0,
            best_chips: 0.0,
            best_mult: 0.0,
        };
        let picks = smart_discard_indices(&snap, &mask, Some(&combat));
        assert!(!picks.is_empty(), "locked flush discard should pick cards");
        for heart in [0usize, 1, 2, 3] {
            assert!(
                !picks.contains(&heart),
                "heart {heart} must be kept for the locked Flush: {picks:?}"
            );
        }
        for off_suit in [4usize, 5, 6, 7] {
            assert!(
                picks.contains(&off_suit),
                "off-suit card {off_suit} should be discarded: {picks:?}"
            );
        }
    }
}
