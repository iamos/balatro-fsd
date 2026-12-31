#[cfg(test)]
mod tests {
    use balatro_core::encoder::BossImpactHint;
    use balatro_core::{
        CardView, JokerView, PhaseKind, StateSnapshot, extract_action_mask, extract_snapshot,
    };
    use jackdaw_core::action::Action;
    use jackdaw_core::area::AreaId;
    use jackdaw_core::card::{Card, CostContext, EditionKind, Rank, Seal, Suit};
    use jackdaw_core::game::Game;
    use jackdaw_core::run::RunSpec;
    use jackdaw_data::centers;

    use crate::boss::*;
    use crate::combat::*;
    use crate::discard::*;
    use crate::fallback::*;
    use crate::physics_probe::*;
    use crate::*;
    use std::time::Instant;

    fn new_selecting_hand_game(seed: &str) -> Game {
        let mut game = Game::new_run(&RunSpec {
            back: centers::B_RED,
            stake: 1,
            seed: seed.to_string(),
            challenge: None,
        })
        .expect("new_run");
        game.step(&Action::SelectBlind).expect("select blind");
        game
    }

    #[test]
    fn solver_matches_actual_jackdaw_score() {
        let mut game = new_selecting_hand_game("SOLVER_TEST_1");
        let sol = solve_combat(&game).expect("combat solution");
        assert!(!sol.play_indices.is_empty());
        assert!(sol.expected_score > 0.0);

        game.step(&Action::PlayHand(sol.play_indices.clone()))
            .expect("play chosen hand");
        let actual = game.gs.sim.last_score.expect("last score").total;
        assert!(
            (actual - sol.expected_score).abs() < 1e-6,
            "expected {}, got {}",
            sol.expected_score,
            actual
        );
    }

    #[test]
    fn play_subsets_are_sorted_bounded_and_featurized() {
        let mut game = new_selecting_hand_game("SUBSET_PLAY_1");
        let mut buf = SolverScratch::default();
        let mut subsets = PlaySubsets::default();
        let (sol, _cands) =
            solve_combat_with_subsets_and_candidates(&game, true, &mut buf, &mut subsets);
        assert!(sol.is_some());
        assert!(!subsets.is_empty());
        assert!(subsets.len() <= SUBSET_MAX);
        let mut seen = std::collections::BTreeSet::new();
        let mut prev_log = f32::MAX;
        let hand_len = game.gs.areas.hand().len();
        for item in &subsets.items {
            assert_ne!(item.mask, 0);
            assert!(seen.insert(item.mask));
            let pop = item.mask.count_ones() as usize;
            assert!((1..=5).contains(&pop));
            assert_eq!(item.mask >> hand_len.min(16), 0);
            for (i, &v) in item.feats.iter().enumerate() {
                assert!(v.is_finite(), "feat {i} not finite");
            }
            assert!((0.0..=2.0).contains(&item.feats[0]));
            assert!((0.0..=2.0).contains(&item.feats[1]));
            assert!(item.feats[2] == 0.0 || item.feats[2] == 1.0);
            assert!((0.0..=1.0).contains(&item.feats[3]));
            assert!((0.0..=1.0).contains(&item.feats[4]));
            assert!((0.0..=1.0).contains(&item.feats[5]));
            for &v in &item.feats[6..10] {
                assert!((0.0..=2.0).contains(&v));
            }
            assert!(item.feats[0] <= prev_log + 1e-6);
            prev_log = item.feats[0];
        }
        // Forced card must appear in every play subset.
        game.gs.areas.hand_mut()[2].ability.forced_selection = true;
        let mut forced_subsets = PlaySubsets::default();
        let (forced_sol, _) =
            solve_combat_with_subsets_and_candidates(&game, false, &mut buf, &mut forced_subsets);
        assert!(forced_sol.is_some());
        assert!(!forced_subsets.is_empty());
        for item in &forced_subsets.items {
            assert_ne!(item.mask & (1u16 << 2), 0);
        }

        // Outside SelectingHand the subset list is cleared.
        let mut fresh = Game::new_run(&RunSpec {
            back: centers::B_RED,
            stake: 1,
            seed: "SUBSET_PLAY_PHASE".to_string(),
            challenge: None,
        })
        .expect("new_run");
        let (none, _) =
            solve_combat_with_subsets_and_candidates(&fresh, false, &mut buf, &mut subsets);
        assert!(none.is_none());
        assert!(subsets.is_empty());
        fresh.step(&Action::SelectBlind).expect("select");
    }

    #[test]
    fn play_subset_features_count_held_and_played_attributes_without_debuffed() {
        let mut game = new_selecting_hand_game("SUBSET_PLAY_ATTR_1");
        let hand_len = game.gs.areas.hand().len();
        assert!(hand_len >= 7);
        {
            let hand = &mut game.gs.areas.hand_mut();
            hand[0].center = jackdaw_data::center_by_key("m_steel").expect("steel");
            hand[1].seal = Some(Seal::Blue);
            hand[2].center = jackdaw_data::center_by_key("m_gold").expect("gold");
            hand[3].center = jackdaw_data::center_by_key("m_glass").expect("glass");
            hand[4].center = jackdaw_data::center_by_key("m_steel").expect("steel");
            hand[4].debuff = true;
            hand[5].seal = Some(Seal::Blue);
            hand[5].debuff = true;
            hand[6].center = jackdaw_data::center_by_key("m_glass").expect("glass");
            hand[6].debuff = true;
        }
        // Hold 0,1,2 (plus debuffed 4,5); play 3 (Glass) and 6 (debuffed Glass).
        let feats = play_subset_features(&game, &[3, 6], 100.0, "High Card", 2);
        assert_eq!(feats.len(), 10);
        for (i, &v) in feats.iter().enumerate() {
            assert!(v.is_finite(), "feat {i} not finite");
        }
        assert!((feats[6] - 0.2).abs() < 1e-6, "held steel: {}", feats[6]);
        assert!(
            (feats[7] - 0.2).abs() < 1e-6,
            "held blue seal: {}",
            feats[7]
        );
        assert!((feats[8] - 0.2).abs() < 1e-6, "held gold: {}", feats[8]);
        assert!((feats[9] - 0.2).abs() < 1e-6, "played glass: {}", feats[9]);
    }

    #[test]
    fn solver_respects_forced_selection() {
        let mut game = new_selecting_hand_game("SOLVER_FORCED_1");
        game.gs.areas.hand_mut()[3].ability.forced_selection = true;
        let sol = solve_combat(&game).expect("combat solution");
        assert!(
            sol.play_indices.contains(&3),
            "play_indices {:?} must contain forced index 3",
            sol.play_indices
        );
    }

    #[test]
    fn solver_optimizes_xmult_after_plus_mult_joker() {
        let mut game = new_selecting_hand_game("SOLVER_JOKER_ORDER");
        let ctx = CostContext::default();
        // Place Cavandish (x3 Mult) BEFORE Joker (+4 Mult) — suboptimal order.
        let s1 = game.gs.next_sort_id();
        let s2 = game.gs.next_sort_id();
        let j_xmult = Card::new(s1, centers::J_CAVENDISH, None, 0.0, &ctx);
        let j_plus = Card::new(s2, centers::J_JOKER, None, 0.0, &ctx);
        game.gs
            .areas
            .emplace(jackdaw_core::area::AreaId::Jokers, j_xmult, false, false);
        game.gs
            .areas
            .emplace(jackdaw_core::area::AreaId::Jokers, j_plus, false, false);

        let sol = solve_combat(&game).expect("combat solution");
        assert!(
            !sol.joker_swaps.is_empty(),
            "expected solver to recommend swapping +Mult before xMult"
        );
        for swap_idx in sol.joker_swaps {
            game.step(&Action::SwapJokersRight(swap_idx))
                .expect("swap jokers");
        }
        game.step(&Action::PlayHand(sol.play_indices))
            .expect("play after swap");
        let actual = game.gs.sim.last_score.expect("last score").total;
        assert!((actual - sol.expected_score).abs() < 1e-6);
    }

    #[test]
    fn optimize_order_moves_plus_mult_left_of_xmult_and_improves_score() {
        let mut game = new_selecting_hand_game("ORDER_JOKER_1");
        assert!(game.gs.areas.jokers().is_empty());
        let ctx = CostContext::default();
        let s1 = game.gs.next_sort_id();
        let s2 = game.gs.next_sort_id();
        // Suboptimal: x3 Mult (Cavendish) left, +4 Mult (Joker) right.
        let j_xmult = Card::new(s1, centers::J_CAVENDISH, None, 0.0, &ctx);
        let j_plus = Card::new(s2, centers::J_JOKER, None, 0.0, &ctx);
        game.gs
            .areas
            .emplace(jackdaw_core::area::AreaId::Jokers, j_xmult, false, false);
        game.gs
            .areas
            .emplace(jackdaw_core::area::AreaId::Jokers, j_plus, false, false);

        let sol = solve_combat(&game).expect("combat solution");
        let hand_indices = sol.play_indices.clone();
        let opt = optimize_hand_order(&game, &hand_indices).expect("order optimization");
        assert!(opt.joker_reordered, "expected joker reorder");
        assert!(!opt.joker_swaps.is_empty());
        assert!(
            opt.optimized_score > opt.base_score,
            "optimized {} must beat base {}",
            opt.optimized_score,
            opt.base_score
        );

        let mut played = game.clone();
        for &idx in &opt.joker_swaps {
            played
                .step_in_place(&Action::SwapJokersRight(idx))
                .expect("legal joker swap");
        }
        let keys: Vec<&str> = played
            .gs
            .areas
            .jokers()
            .iter()
            .map(|c| c.center.key())
            .collect();
        assert_eq!(
            keys,
            vec![centers::J_JOKER.key(), centers::J_CAVENDISH.key()]
        );
        played
            .step_in_place(&Action::PlayHand(hand_indices))
            .expect("play hand");
        let actual = played.gs.sim.last_score.expect("last score").total;
        assert!(
            (actual - opt.optimized_score).abs() < 1e-6,
            "expected {}, actual {}",
            opt.optimized_score,
            actual
        );
    }

    #[test]
    fn optimize_order_moves_glass_card_right_for_higher_score() {
        let mut game = new_selecting_hand_game("ORDER_GLASS_1");
        assert!(game.gs.areas.hand().len() >= 2);
        {
            let hand = &mut game.gs.areas.hand_mut();
            hand[0].set_ability(jackdaw_data::center_by_key("m_glass").expect("glass"), 0.0);
            hand[1].set_ability(jackdaw_data::center_by_key("m_mult").expect("mult"), 0.0);
            let b0 = hand[0].base.as_mut().expect("base 0");
            b0.value = Rank::Ace;
            b0.suit = Suit::Hearts;
            let b1 = hand[1].base.as_mut().expect("base 1");
            b1.value = Rank::Ace;
            b1.suit = Suit::Spades;
        }
        let opt = optimize_hand_order(&game, &[0, 1]).expect("order optimization");
        assert!(opt.cards_reordered, "expected card reorder");
        assert!(!opt.hand_swaps.is_empty());
        assert!(
            opt.optimized_score > opt.base_score,
            "optimized {} must beat base {}",
            opt.optimized_score,
            opt.base_score
        );
        let mut played = game.clone();
        for &idx in &opt.hand_swaps {
            played
                .step_in_place(&Action::SwapHandRight(idx))
                .expect("legal hand swap");
        }
        {
            let hand = played.gs.areas.hand();
            assert_eq!(hand[0].center.key(), "m_mult");
            assert_eq!(hand[1].center.key(), "m_glass");
        }
        played
            .step_in_place(&Action::PlayHand(vec![0, 1]))
            .expect("play glass pair");
        let actual = played.gs.sim.last_score.expect("last score").total;
        assert!(
            (actual - opt.optimized_score).abs() < 1e-6,
            "expected {}, actual {}",
            opt.optimized_score,
            actual
        );
    }

    #[test]
    fn optimize_order_respects_pinned_jokers() {
        let mut game = new_selecting_hand_game("ORDER_PINNED_1");
        let ctx = CostContext::default();
        let s1 = game.gs.next_sort_id();
        let s2 = game.gs.next_sort_id();
        let mut j_xmult = Card::new(s1, centers::J_CAVENDISH, None, 0.0, &ctx);
        j_xmult.pinned = true;
        let j_plus = Card::new(s2, centers::J_JOKER, None, 0.0, &ctx);
        game.gs
            .areas
            .emplace(jackdaw_core::area::AreaId::Jokers, j_xmult, false, false);
        game.gs
            .areas
            .emplace(jackdaw_core::area::AreaId::Jokers, j_plus, false, false);
        let sol = solve_combat(&game).expect("combat solution");
        let opt = optimize_hand_order(&game, &sol.play_indices).expect("order optimization");
        assert!(opt.joker_swaps.is_empty(), "pinned joker must not move");
        assert!(!opt.joker_reordered);
    }

    #[test]
    fn optimize_order_false_is_bit_identical_to_legacy_solver() {
        let mut game = new_selecting_hand_game("ORDER_FALSE_1");
        let ctx = CostContext::default();
        let s1 = game.gs.next_sort_id();
        let s2 = game.gs.next_sort_id();
        let j_xmult = Card::new(s1, centers::J_CAVENDISH, None, 0.0, &ctx);
        let j_plus = Card::new(s2, centers::J_JOKER, None, 0.0, &ctx);
        game.gs
            .areas
            .emplace(jackdaw_core::area::AreaId::Jokers, j_xmult, false, false);
        game.gs
            .areas
            .emplace(jackdaw_core::area::AreaId::Jokers, j_plus, false, false);
        let mut buf_a = SolverScratch::default();
        let mut buf_b = SolverScratch::default();
        let mut subsets_a = PlaySubsets::default();
        let mut subsets_b = PlaySubsets::default();
        let (legacy_sol, legacy_cands) =
            solve_combat_with_subsets_and_candidates(&game, true, &mut buf_a, &mut subsets_a);
        let (opt_false_sol, opt_false_cands) = solve_combat_with_subsets_and_candidates_opt(
            &game,
            true,
            false,
            &mut buf_b,
            &mut subsets_b,
        );
        assert_eq!(legacy_sol, opt_false_sol);
        assert_eq!(legacy_cands, opt_false_cands);
        assert_eq!(subsets_a, subsets_b);
        assert!(!legacy_sol.unwrap().joker_swaps.is_empty());
    }

    #[test]
    fn snapshot_fallback_produces_valid_solution() {
        let game = new_selecting_hand_game("SOLVER_SNAP_FALLBACK");
        let snap = extract_snapshot(&game);
        let mask = extract_action_mask(&game);
        assert!(mask.can_play_hand);
        let sol = solve_from_snapshot(&snap).expect("snapshot fallback");
        assert!(!sol.play_indices.is_empty());
        assert!(sol.expected_score > 0.0);
    }

    fn discard_card(idx: usize, rank: &str, suit: &str, base_chips: f64, forced: bool) -> CardView {
        CardView {
            index: idx,
            sort_id: idx as u32,
            rank: Some(rank.to_string().into()),
            suit: Some(suit.to_string().into()),
            enhancement: None,
            edition: None,
            seal: None,
            debuffed: false,
            forced_selection: forced,
            base_chips,
        }
    }

    fn discard_joker(key: &str, chips_val: f64, mult_val: f64) -> JokerView {
        JokerView {
            index: 0,
            sort_id: 0,
            key: key.to_string().into(),
            name: key.to_string().into(),
            edition: None,
            sell_cost: 2,
            eternal: false,
            perishable: false,
            rental: false,
            debuffed: false,
            chips_val,
            mult_val,
            x_mult_val: 1.0,
            is_scaling: false,
            scaling_counter: 0.0,
            perish_tally: 0.0,
            mult: 0.0,
            h_mult: 0.0,
            h_x_mult: 0.0,
            h_dollars: 0.0,
            p_dollars: 0.0,
            t_mult: 0.0,
            t_chips: 0.0,
            x_mult: 1.0,
            h_size: 0.0,
            d_size: 0.0,
            extra_value: 0.0,
            perma_bonus: 0.0,
            bonus: 0.0,
            hands_played_at_create: 0.0,
            extra: None,
            forced_selection: false,
            invis_rounds: None,
            caino_xmult: None,
            yorick_discards: None,
            burnt_hand: None,
            loyalty_remaining: None,
            to_do_poker_hand: None,
            couponed: false,
            played_this_ante: false,
            perma_debuff: false,
            queue_negative_removal: false,
        }
    }

    fn feature_snapshot() -> StateSnapshot {
        let game = new_selecting_hand_game("DISCARD_FEATURE_TEST");
        let mut snap = extract_snapshot(&game);
        snap.phase = PhaseKind::SelectingHand;
        snap.discards_left = 2;
        snap.deck_total = 52;
        snap.blind_chips = 300.0;
        snap.blind = Some(balatro_core::BlindView {
            key: Some("bl_small".to_string().into()),
            name: "Small Blind".to_string().into(),
            slot: None,
            chips_required: 300.0,
            is_boss: false,
            disabled: false,
            ..Default::default()
        });
        snap.hand = vec![
            discard_card(0, "2", "Hearts", 2.0, false),
            discard_card(1, "2", "Diamonds", 2.0, false),
            discard_card(2, "3", "Clubs", 3.0, false),
            discard_card(3, "7", "Spades", 7.0, false),
            discard_card(4, "9", "Hearts", 9.0, false),
        ];
        snap.deck_summary = balatro_core::schema::DeckSummaryView {
            suit_counts: [13, 13, 13, 13],
            remaining_suit_counts: [5, 5, 5, 5],
            remaining_rank_counts: [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 0],
            ..Default::default()
        };
        snap.deck_remaining = 20;
        snap.poker_hands = tests_poker_hands();
        snap.round_played_hands = vec![false; 12];
        snap.most_played_hand = Some("Pair".to_string().into());
        snap
    }

    #[test]
    fn rank_category_distribution_matches_bruteforce_and_five_of_a_kind() {
        let mut kept = [0u8; 13];
        kept[0] = 1;
        kept[1] = 1;
        let kept_cards = 2usize;
        let mut rem = [0u32; 13];
        rem[0] = 2;
        rem[1] = 2;
        rem[2] = 1;
        let draws = 2usize;
        let got = rank_category_distribution(&kept, kept_cards, &rem, draws);

        let mut brute = [0.0f64; 7];
        let mut total = 0.0f64;
        for x0 in 0..=rem[0].min(draws as u32) {
            for x1 in 0..=rem[1].min(draws as u32) {
                let used = (x0 + x1) as usize;
                if used > draws {
                    continue;
                }
                let x2 = (draws - used) as u32;
                if x2 > rem[2] {
                    continue;
                }
                let weight = comb(rem[0] as usize, x0 as usize)
                    * comb(rem[1] as usize, x1 as usize)
                    * comb(rem[2] as usize, x2 as usize);
                let mut counts = [0usize; 13];
                counts[0] = kept[0] as usize + x0 as usize;
                counts[1] = kept[1] as usize + x1 as usize;
                counts[2] = x2 as usize;
                let mut c = [0usize; 6];
                for &n in &counts {
                    if n >= 5 {
                        c[5] += 1;
                    } else {
                        c[n] += 1;
                    }
                }
                let slot = if c[5] > 0 {
                    6
                } else if c[4] > 0 {
                    5
                } else if c[3] > 0 && (c[2] > 0 || c[3] >= 2) {
                    4
                } else if c[3] > 0 {
                    3
                } else if c[2] >= 2 {
                    2
                } else if c[2] == 1 {
                    1
                } else {
                    0
                };
                brute[slot] += weight;
                total += weight;
            }
        }
        for p in &mut brute {
            *p /= total;
        }
        for i in 0..7 {
            assert!(
                (got[i] - brute[i]).abs() < 1e-12,
                "slot {i}: got {} brute {}",
                got[i],
                brute[i]
            );
        }
    }

    #[test]
    fn discard_features_sentinel_when_unavailable() {
        let mut snap = feature_snapshot();
        let picks = [2usize, 3];
        let input = DiscardFeatureInput {
            snapshot: &snap,
            expected_score: 20.0,
            current_hand_type: "Pair",
            discard_picks: &picks,
        };
        let (ev, prob) = estimate_discard_features(&input);
        assert!(ev > 0.0);
        assert!((0.0..=1.0).contains(&prob));

        assert_eq!(
            estimate_discard_features(&DiscardFeatureInput {
                snapshot: &snap,
                expected_score: 20.0,
                current_hand_type: "Pair",
                discard_picks: &[],
            }),
            (0.0, 0.0)
        );

        snap.discards_left = 0;
        assert_eq!(
            estimate_discard_features(&DiscardFeatureInput {
                snapshot: &snap,
                expected_score: 20.0,
                current_hand_type: "Pair",
                discard_picks: &picks,
            }),
            (0.0, 0.0)
        );

        snap.discards_left = 2;
        snap.phase = PhaseKind::Shop;
        assert_eq!(
            estimate_discard_features(&DiscardFeatureInput {
                snapshot: &snap,
                expected_score: 20.0,
                current_hand_type: "Pair",
                discard_picks: &picks,
            }),
            (0.0, 0.0)
        );
    }

    #[test]
    fn discard_features_no_draw_keeps_upgrade_zero() {
        let mut snap = feature_snapshot();
        snap.deck_remaining = 0;
        snap.deck_summary.remaining_rank_counts = [0; 13];
        snap.deck_summary.remaining_suit_counts = [0; 4];
        let picks = [2usize, 3];
        let (ev, prob) = estimate_discard_features(&DiscardFeatureInput {
            snapshot: &snap,
            expected_score: 20.0,
            current_hand_type: "Pair",
            discard_picks: &picks,
        });
        assert!(ev >= 0.0);
        assert_eq!(prob, 0.0);
    }

    #[test]
    fn discard_features_have_no_joker_key_heuristic() {
        let base_snap = feature_snapshot();
        let picks = [2usize, 3];
        let (base_ev, base_prob) = estimate_discard_features(&DiscardFeatureInput {
            snapshot: &base_snap,
            expected_score: 20.0,
            current_hand_type: "Pair",
            discard_picks: &picks,
        });
        assert!(base_prob > 0.0);

        // Pure-physics discard features must not branch on joker identity/key.
        let mut joker_snap = base_snap.clone();
        joker_snap.jokers = vec![discard_joker("discard_test_placeholder", 60.0, 4.0)];
        let (joker_ev, joker_prob) = estimate_discard_features(&DiscardFeatureInput {
            snapshot: &joker_snap,
            expected_score: 20.0,
            current_hand_type: "Pair",
            discard_picks: &picks,
        });
        assert_eq!(joker_ev, base_ev);
        assert_eq!(joker_prob, base_prob);
    }

    #[test]
    fn discard_features_respect_eye_and_mouth_bosses() {
        let mut snap = feature_snapshot();
        let picks = [2usize, 3];
        snap.blind = Some(balatro_core::BlindView {
            key: Some("bl_eye".to_string().into()),
            name: "The Eye".to_string().into(),
            slot: None,
            chips_required: 300.0,
            is_boss: true,
            disabled: false,
            ..Default::default()
        });
        snap.round_played_hands = vec![true; 12];
        let (ev, prob) = estimate_discard_features(&DiscardFeatureInput {
            snapshot: &snap,
            expected_score: 20.0,
            current_hand_type: "Pair",
            discard_picks: &picks,
        });
        assert_eq!(ev, 0.0);
        assert_eq!(prob, 0.0);

        // Disabled The Eye ignores the per-hand restriction.
        if let Some(b) = snap.blind.as_mut() {
            b.disabled = true;
        }
        let (ev, _) = estimate_discard_features(&DiscardFeatureInput {
            snapshot: &snap,
            expected_score: 20.0,
            current_hand_type: "Pair",
            discard_picks: &picks,
        });
        assert!(ev > 0.0);

        let mut mouth = feature_snapshot();
        mouth.blind = Some(balatro_core::BlindView {
            key: Some("bl_mouth".to_string().into()),
            name: "The Mouth".to_string().into(),
            slot: None,
            chips_required: 300.0,
            is_boss: true,
            disabled: false,
            ..Default::default()
        });
        let mut played = vec![false; 12];
        played[0] = true; // Flush Five locked: unreachable in one discard from pair.
        mouth.round_played_hands = played;
        let (ev, prob) = estimate_discard_features(&DiscardFeatureInput {
            snapshot: &mouth,
            expected_score: 20.0,
            current_hand_type: "Pair",
            discard_picks: &picks,
        });
        assert_eq!(ev, 0.0);
        assert_eq!(prob, 0.0);
    }

    #[test]
    fn discard_features_include_forced_selection_pick() {
        let mut snap = feature_snapshot();
        snap.hand[4].forced_selection = true;
        let picks = [2usize, 3, 4];
        let (ev, prob) = estimate_discard_features(&DiscardFeatureInput {
            snapshot: &snap,
            expected_score: 20.0,
            current_hand_type: "Pair",
            discard_picks: &picks,
        });
        assert!(ev > 0.0);
        assert!((0.0..=1.0).contains(&prob));
    }

    #[test]
    fn rank_category_distribution_full_house_kept_is_not_overflowed() {
        let mut kept = [0u8; 13];
        kept[2] = 2;
        kept[12] = 3;
        let rem = [4, 4, 2, 4, 4, 3, 4, 3, 4, 4, 3, 4, 1];
        let dist = rank_category_distribution(&kept, 5, &rem, 3);
        assert!(dist[4] > 0.5, "full house dist {dist:?}");
        assert!(dist[5] < 0.1, "quad dist {dist:?}");
        let total: f64 = dist.iter().sum();
        assert!((total - 1.0).abs() < 1e-12, "sum {total}");
    }

    fn boss_impact_snapshot() -> StateSnapshot {
        let mut snap = feature_snapshot();
        snap.phase = PhaseKind::Shop;
        snap.blind = None;
        snap.blind_chips = 0.0;
        snap.upcoming_boss_key = Some("bl_ox".to_string().into());
        snap.ante = 2;
        snap.stake = 1;
        snap.hands_left = 4;
        snap.jokers = Vec::new();
        snap.deck_total = 52;
        snap.deck_remaining = 40;
        snap.deck_summary = balatro_core::schema::DeckSummaryView {
            suit_counts: [13, 13, 13, 13],
            face_cards: 12,
            full_deck_rank_counts: [4; 13],
            ..Default::default()
        };
        snap.poker_hands = HAND_NAMES
            .iter()
            .map(|name| balatro_core::schema::PokerHandView {
                name: (*name).to_string().into(),
                level: 1,
                chips: 1000.0,
                mult: 10.0,
                played: 0,
            })
            .collect();
        snap
    }

    fn boss_impact_blind(
        key: &str,
        chips_required: f64,
        disabled: bool,
    ) -> balatro_core::BlindView {
        balatro_core::BlindView {
            key: Some(key.to_string().into()),
            name: key.to_string().into(),
            slot: Some("Boss".to_string().into()),
            chips_required,
            is_boss: true,
            disabled,
            ..Default::default()
        }
    }

    #[test]
    fn boss_impact_wall_needle_and_no_effect_bosses() {
        let base = boss_impact_snapshot();
        let base_score: f64 = (1000.0 + 5.0 * 380.0 / 52.0) * 10.0;
        let amount_ante2 = jackdaw_data::blind_amount(1, 2);

        let ox = estimate_boss_impact(&base);
        assert_eq!(ox.boss_score_ratio, 1.0);
        let expected_ox = (amount_ante2 * 2.0 / base_score / 4.0).clamp(0.0, 4.0);
        assert!((ox.boss_expected_hands_ratio - expected_ox).abs() < 1e-12);

        let mut wall_snap = base.clone();
        wall_snap.upcoming_boss_key = Some("bl_wall".to_string().into());
        let wall = estimate_boss_impact(&wall_snap);
        assert_eq!(wall.boss_score_ratio, 1.0);
        let expected_wall = (amount_ante2 * 4.0 / base_score / 4.0).clamp(0.0, 4.0);
        assert!((wall.boss_expected_hands_ratio - expected_wall).abs() < 1e-12);
        assert!(
            (wall.boss_expected_hands_ratio - 2.0 * ox.boss_expected_hands_ratio).abs() < 1e-12
        );

        let mut needle_snap = base.clone();
        needle_snap.upcoming_boss_key = Some("bl_needle".to_string().into());
        let needle = estimate_boss_impact(&needle_snap);
        assert_eq!(needle.boss_score_ratio, 1.0);
        let expected_needle = (amount_ante2 / base_score / 1.0).clamp(0.0, 4.0);
        assert!((needle.boss_expected_hands_ratio - expected_needle).abs() < 1e-12);

        let mut no_boss = base.clone();
        no_boss.upcoming_boss_key = None;
        let none = estimate_boss_impact(&no_boss);
        assert_eq!(none, BossImpactHint::default());
        assert_eq!(none.boss_score_ratio, 1.0);
        assert_eq!(none.boss_expected_hands_ratio, 0.0);

        // A neutral boss (The Fish) leaves the score ratio at 1.0.
        let mut fish_snap = base.clone();
        fish_snap.upcoming_boss_key = Some("bl_fish".to_string().into());
        assert_eq!(estimate_boss_impact(&fish_snap).boss_score_ratio, 1.0);
    }

    #[test]
    fn boss_impact_flint_disabled_and_active_chip_priority() {
        let mut base = boss_impact_snapshot();
        base.ante = 4;
        let base_score: f64 = (1000.0 + 5.0 * 380.0 / 52.0) * 10.0;

        let mut flint_snap = base.clone();
        flint_snap.blind = Some(boss_impact_blind("bl_flint", 1600.0, false));
        flint_snap.upcoming_boss_key = Some("bl_flint".to_string().into());
        let flint = estimate_boss_impact(&flint_snap);
        assert!(
            (flint.boss_score_ratio - 0.25).abs() < 0.01,
            "flint ratio {}",
            flint.boss_score_ratio
        );
        // Flint halves the base hand chips/mult first; played card chips apply afterwards.
        let flint_chips: f64 = (1000.0f64 * 0.5 + 0.5).floor();
        let flint_mult: f64 = (10.0f64 * 0.5 + 0.5).floor();
        let flint_one_hand = (flint_chips + 5.0 * 380.0 / 52.0) * flint_mult;
        let expected = (1600.0 / flint_one_hand / 4.0).clamp(0.0, 4.0);
        assert!((flint.boss_expected_hands_ratio - expected).abs() < 1e-9);

        let mut disabled = flint_snap.clone();
        disabled.blind = Some(boss_impact_blind("bl_flint", 1600.0, true));
        let off = estimate_boss_impact(&disabled);
        assert_eq!(off.boss_score_ratio, 1.0);
        let expected_off = (1600.0 / base_score / 4.0).clamp(0.0, 4.0);
        assert!((off.boss_expected_hands_ratio - expected_off).abs() < 1e-12);
        assert!(off.boss_expected_hands_ratio < flint.boss_expected_hands_ratio);

        // Active boss chips_required takes precedence over the upcoming Wall estimate.
        let mut active = base.clone();
        active.blind = Some(boss_impact_blind("bl_water", 777.0, false));
        active.upcoming_boss_key = Some("bl_wall".to_string().into());
        active.hands_left = 2;
        let active_impact = estimate_boss_impact(&active);
        assert_eq!(active_impact.boss_score_ratio, 1.0);
        let expected_active = (777.0 / base_score / 2.0).clamp(0.0, 4.0);
        assert!((active_impact.boss_expected_hands_ratio - expected_active).abs() < 1e-12);
    }

    #[test]
    fn boss_impact_arm_eye_mouth_and_card_debuffs() {
        let base = boss_impact_snapshot();
        let base_score: f64 = (1000.0 + 5.0 * 380.0 / 52.0) * 10.0;

        // The Arm: Pair is leveled to 2 but snapshot score is artificial; level-1 stats come
        // from the canonical HANDS table (Pair base 10 chips / 2 mult). All other hands stay
        // at a low level-1 baseline so the leveled Pair dominates without the boss.
        let mut arm_snap = base.clone();
        for ph in &mut arm_snap.poker_hands {
            ph.chips = 10.0;
            ph.mult = 2.0;
        }
        arm_snap.poker_hands[10] = balatro_core::schema::PokerHandView {
            name: "Pair".to_string().into(),
            level: 2,
            chips: 1025.0,
            mult: 11.0,
            played: 0,
        };
        arm_snap.blind = Some(boss_impact_blind("bl_arm", 1000.0, false));
        let arm = estimate_boss_impact(&arm_snap);
        let expected_arm_ratio =
            ((10.0 + 5.0 * 380.0 / 52.0) * 2.0) / ((1025.0 + 5.0 * 380.0 / 52.0) * 11.0);
        assert!((arm.boss_score_ratio - expected_arm_ratio).abs() < 1e-9);
        assert!(arm.boss_score_ratio < 0.2);

        // The Eye zeroes all hands once every hand type was played this round.
        let mut eye_snap = base.clone();
        eye_snap.blind = Some(boss_impact_blind("bl_eye", 1000.0, false));
        eye_snap.round_played_hands = vec![true; 12];
        let eye = estimate_boss_impact(&eye_snap);
        assert_eq!(eye.boss_score_ratio, 0.0);
        assert_eq!(eye.boss_expected_hands_ratio, 4.0);

        // The Mouth locks to the already played hand type.
        let mut mouth_snap = base.clone();
        mouth_snap.blind = Some(boss_impact_blind("bl_mouth", 1000.0, false));
        mouth_snap.poker_hands[10] = balatro_core::schema::PokerHandView {
            name: "Pair".to_string().into(),
            level: 1,
            chips: 2000.0,
            mult: 20.0,
            played: 0,
        };
        mouth_snap.round_played_hands = vec![false; 12];
        mouth_snap.round_played_hands[0] = true;
        let mouth = estimate_boss_impact(&mouth_snap);
        let expected_mouth_ratio = base_score / ((2000.0 + 5.0 * 380.0 / 52.0) * 20.0);
        assert!((mouth.boss_score_ratio - expected_mouth_ratio).abs() < 1e-9);
        assert!(mouth.boss_score_ratio < 1.0);

        // Suit (The Head -> Hearts), face (The Plant) and Verdant Leaf card debuffs.
        for (key, min_ratio) in [
            ("bl_head", 0.90),
            ("bl_plant", 0.90),
            ("bl_final_leaf", 0.90),
        ] {
            let mut snap = base.clone();
            snap.blind = Some(boss_impact_blind(key, 1000.0, false));
            let impact = estimate_boss_impact(&snap);
            assert!(
                impact.boss_score_ratio < 1.0 && impact.boss_score_ratio > min_ratio,
                "{key} ratio {}",
                impact.boss_score_ratio
            );
        }

        // Crimson Heart reduces average joker contributions.
        let mut heart_snap = base.clone();
        heart_snap.blind = Some(boss_impact_blind("bl_final_heart", 1000.0, false));
        heart_snap.jokers = vec![
            discard_joker("j_joker", 50.0, 2.0),
            discard_joker("j_joker", 50.0, 2.0),
        ];
        let heart = estimate_boss_impact(&heart_snap);
        assert!(heart.boss_score_ratio < 1.0 && heart.boss_score_ratio > 0.8);
    }

    #[test]
    fn boss_impact_ante_scaling_plasma_and_perishable_expiry() {
        let base = boss_impact_snapshot();
        let card_chips = 5.0 * 380.0 / 52.0;
        let normal_score = (1000.0 + card_chips) * 10.0;
        let amount = jackdaw_data::blind_amount(1, 2);

        // Plasma Deck ante_scaling 2x raises the target chips and boss expected-hands ratio.
        let mut scaled = base.clone();
        scaled.ante_scaling = 2.0;
        let scaled_impact = estimate_boss_impact(&scaled);
        let expected_scaled = (amount * 2.0 * 2.0 / normal_score / 4.0).clamp(0.0, 4.0);
        assert!((scaled_impact.boss_expected_hands_ratio - expected_scaled).abs() < 1e-12);

        // Plasma Deck balances chips and mult with floor average before scoring.
        let mut plasma = base.clone();
        plasma.back = "b_plasma".to_string().into();
        let plasma_score = {
            let avg = ((1000.0 + card_chips + 10.0) / 2.0).floor();
            avg * avg
        };
        let plasma_impact = estimate_boss_impact(&plasma);
        let expected_plasma = (amount * 2.0 / plasma_score / 4.0).clamp(0.0, 4.0);
        assert!(
            (plasma_impact.boss_expected_hands_ratio - expected_plasma).abs() < 1e-12,
            "plasma ratio {} expected {}",
            plasma_impact.boss_expected_hands_ratio,
            expected_plasma
        );

        // Perishable Jokers expiring by boss time (tally <= rounds until boss) are excluded
        // from the boss expected score, while the current unrestricted score includes them.
        let mut perish_snap = base.clone();
        let mut joker = discard_joker("j_joker", 100.0, 0.0);
        joker.perishable = true;
        joker.perish_tally = 2.0;
        perish_snap.jokers = vec![joker];
        perish_snap.blind_on_deck = Some("Small".to_string().into()); // 2 rounds until boss
        let expired = estimate_boss_impact(&perish_snap);
        let expected_expired = (amount * 2.0 / normal_score / 4.0).clamp(0.0, 4.0);
        assert!((expired.boss_expected_hands_ratio - expected_expired).abs() < 1e-12);
        let with_joker_score = (1000.0 + card_chips + 100.0) * 10.0;
        assert!((expired.boss_score_ratio - normal_score / with_joker_score).abs() < 1e-12);

        let mut big = perish_snap.clone();
        big.blind_on_deck = Some("Big".to_string().into()); // 1 round until boss: tally 2 survives
        let alive = estimate_boss_impact(&big);
        let expected_alive = (amount * 2.0 / with_joker_score / 4.0).clamp(0.0, 4.0);
        assert!((alive.boss_expected_hands_ratio - expected_alive).abs() < 1e-12);
        assert_eq!(alive.boss_score_ratio, 1.0);

        let mut boss = perish_snap.clone();
        boss.blind_on_deck = Some("Boss".to_string().into()); // 0 rounds: tally 2 survives
        let boss_impact = estimate_boss_impact(&boss);
        assert!((boss_impact.boss_expected_hands_ratio - expected_alive).abs() < 1e-12);
        boss.jokers[0].perish_tally = 0.0; // spent already at boss (0 <= 0)
        let boss_spent = estimate_boss_impact(&boss);
        assert!((boss_spent.boss_expected_hands_ratio - expected_expired).abs() < 1e-12);
    }

    #[test]
    fn f1_stake_ante_small_blind_targets_match_jackdaw() {
        let mut mismatches = 0usize;
        let mut checked = 0usize;
        for stake in 1u8..=8 {
            let base = Game::new_run(&RunSpec {
                back: centers::B_RED,
                stake,
                seed: format!("V1_STAKE_{stake}"),
                challenge: None,
            })
            .expect("new_run");
            for ante in 1u32..=8 {
                let mut game = base.clone();
                game.gs.round_resets.ante = ante as f64;
                game.step(&Action::SelectBlind).expect("select blind");
                let actual = game.gs.blind.as_ref().map_or(0.0, |b| b.chips);
                let expected = jackdaw_data::blind_amount(
                    balatro_core::rules::stake_scaling_level(stake),
                    i64::from(ante),
                );
                checked += 1;
                if (actual - expected).abs() > 1e-9 {
                    mismatches += 1;
                    eprintln!("stake {stake} ante {ante}: actual {actual} expected {expected}");
                }
            }
        }
        assert_eq!(checked, 64);
        assert_eq!(mismatches, 0, "stake x ante Small Blind target mismatches");

        // Boss multipliers: The Wall 4x, Violet Vessel 6x, The Needle 1x, standard 2x.
        let mut game = Game::new_run(&RunSpec {
            back: centers::B_RED,
            stake: 1,
            seed: "V1_BOSS_MULT".to_string(),
            challenge: None,
        })
        .expect("new_run");
        game.step(&Action::SelectBlind).expect("select blind");
        let snap = extract_snapshot(&game);
        let base = jackdaw_data::blind_amount(
            balatro_core::rules::stake_scaling_level(snap.stake),
            i64::from(snap.ante),
        );
        for (key, mult) in [
            ("bl_wall", 4.0),
            ("bl_final_vessel", 6.0),
            ("bl_needle", 1.0),
            ("bl_hook", 2.0),
        ] {
            let target =
                balatro_core::encoder::boss_target_chips(&snap, snap.ante, Some(key), None);
            assert!(
                (target - base * mult).abs() < 1e-6,
                "{key}: {target} vs {}",
                base * mult
            );
        }
    }

    #[test]
    fn f1_best_chips_and_mult_match_last_score() {
        for seed in ["F1_CHIPS_0", "F1_CHIPS_1", "F1_CHIPS_2"] {
            let mut game = new_selecting_hand_game(seed);
            let sol = solve_combat(&game).expect("combat solution");
            assert!(sol.best_chips > 0.0 && sol.best_mult > 0.0);
            game.step(&Action::PlayHand(sol.play_indices))
                .expect("play");
            let last = game.gs.sim.last_score.expect("last score");
            assert!((last.chips - sol.best_chips).abs() < 1e-6);
            assert!((last.mult - sol.best_mult).abs() < 1e-6);
            assert!((last.total - sol.expected_score).abs() < 1e-6);
        }
    }

    #[test]
    fn f3_physics_probe_public_state_shuffle_invariant_and_cache() {
        let mut game = new_selecting_hand_game("F3_PROBE_1");
        let ctx = CostContext::default();
        let held = Card::new(game.gs.next_sort_id(), centers::J_JOKER, None, 0.0, &ctx);
        game.gs.areas.emplace(AreaId::Jokers, held, false, false);
        let shop = Card::new(game.gs.next_sort_id(), centers::J_JOKER, None, 0.0, &ctx);
        game.gs
            .areas
            .emplace(AreaId::ShopJokers, shop, false, false);
        let pack = Card::new(game.gs.next_sort_id(), centers::J_JOKER, None, 0.0, &ctx);
        game.gs.areas.emplace(AreaId::PackCards, pack, false, false);

        let h1 = compute_physics_hint(&game);
        for v in h1
            .joker_drop_delta_score
            .iter()
            .chain(h1.joker_drop_delta_chips.iter())
            .chain(h1.joker_drop_delta_mult.iter())
            .chain(h1.shop_delta_score.iter())
            .chain(h1.shop_delta_chips.iter())
            .chain(h1.shop_delta_mult.iter())
            .chain(h1.pack_delta_score.iter())
            .chain(h1.pack_delta_chips.iter())
            .chain(h1.pack_delta_mult.iter())
        {
            assert!(v.is_finite(), "non-finite physics delta");
            assert!((-2.0..=2.0).contains(v), "delta out of range: {v}");
        }
        assert!(
            h1.shop_delta_score[0] > 0.0,
            "expected +4 Mult shop joker delta > 0"
        );
        assert!(
            h1.pack_delta_score[0] > 0.0,
            "expected +4 Mult pack joker delta > 0"
        );
        assert!(
            h1.joker_drop_delta_score[0] < 0.0,
            "dropping +4 Mult joker should lower score"
        );

        // Shuffle only the hidden deck-area order (same public multiset) -> identical hint.
        let deck_len = game.gs.areas.deck().len();
        let reversed: Vec<usize> = (0..deck_len).rev().collect();
        let snap_before = extract_snapshot(&game);
        let sol_before = solve_combat(&game).expect("combat before shuffle");
        let combat_before = balatro_core::encoder::CombatHint {
            expected_score: sol_before.expected_score,
            clears_blind: sol_before.clears_blind,
            hand_type: sol_before.hand_type.clone(),
            best_discard_ev: sol_before.best_discard_ev,
            discard_upgrade_prob: sol_before.discard_upgrade_prob,
            best_chips: sol_before.best_chips,
            best_mult: sol_before.best_mult,
        };
        let boss_before = estimate_boss_impact(&snap_before);
        let tok_before = balatro_core::token_encoder::encode_entity_tokens_for(
            balatro_core::token_encoder::TokenVersion::V8Physics,
            &snap_before,
            Some(&combat_before),
            Some(&boss_before),
            Some(&h1),
        );
        game.gs.areas.reorder(AreaId::Deck, &reversed);
        let h2 = compute_physics_hint(&game);
        assert_eq!(
            h1, h2,
            "physics probe must be invariant to hidden deck order"
        );
        let snap_after = extract_snapshot(&game);
        let sol_after = solve_combat(&game).expect("combat after shuffle");
        let combat_after = balatro_core::encoder::CombatHint {
            expected_score: sol_after.expected_score,
            clears_blind: sol_after.clears_blind,
            hand_type: sol_after.hand_type.clone(),
            best_discard_ev: sol_after.best_discard_ev,
            discard_upgrade_prob: sol_after.discard_upgrade_prob,
            best_chips: sol_after.best_chips,
            best_mult: sol_after.best_mult,
        };
        let boss_after = estimate_boss_impact(&snap_after);
        let tok_after = balatro_core::token_encoder::encode_entity_tokens_for(
            balatro_core::token_encoder::TokenVersion::V8Physics,
            &snap_after,
            Some(&combat_after),
            Some(&boss_after),
            Some(&h2),
        );
        assert_eq!(
            tok_before.global_active(),
            tok_after.global_active(),
            "v8 global tensor must be invariant to hidden deck order"
        );
        assert_eq!(
            tok_before.group_active(),
            tok_after.group_active(),
            "v8 group tensor must be invariant to hidden deck order"
        );
        let global_max_diff = tok_before
            .global_active()
            .iter()
            .zip(tok_after.global_active().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let group_max_diff = tok_before
            .group_active()
            .iter()
            .zip(tok_after.group_active().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            global_max_diff, 0.0,
            "v8 global tensor changed after deck shuffle"
        );
        assert_eq!(
            group_max_diff, 0.0,
            "v8 group tensor changed after deck shuffle"
        );
        assert_eq!(tok_before.cat_ids, tok_after.cat_ids);
        assert_eq!(tok_before.pad_mask, tok_after.pad_mask);

        // Cache: same key -> hit; shop offer change -> recompute.
        let mut cache = PhysicsProbeCache::default();
        let c1 = compute_physics_hint_cached(&game, &mut cache);
        assert_eq!(c1, h1);
        let key1 = cache.key.expect("cached key");
        let c2 = compute_physics_hint_cached(&game, &mut cache);
        assert_eq!(c2, h1);
        assert_eq!(cache.key, Some(key1));
        let extra = Card::new(
            game.gs.next_sort_id(),
            centers::J_CREDIT_CARD,
            None,
            0.0,
            &ctx,
        );
        game.gs
            .areas
            .emplace(AreaId::ShopJokers, extra, false, false);
        let _c3 = compute_physics_hint_cached(&game, &mut cache);
        assert_ne!(cache.key, Some(key1));
    }

    #[test]
    fn f3_physics_probe_full_joker_slots_replaces_sellable_joker() {
        let mut game = new_selecting_hand_game("F3_FULL_SLOTS");
        let ctx = CostContext::default();
        let held = Card::new(game.gs.next_sort_id(), centers::J_JOKER, None, 0.0, &ctx);
        game.gs.areas.emplace(AreaId::Jokers, held, false, false);
        game.gs.joker_slots = 1.0;
        let shop = Card::new(
            game.gs.next_sort_id(),
            centers::J_CREDIT_CARD,
            None,
            0.0,
            &ctx,
        );
        game.gs
            .areas
            .emplace(AreaId::ShopJokers, shop, false, false);
        let hint = compute_physics_hint(&game);
        // Buying a utility shop joker while full requires selling the held +4 Mult joker:
        // the best replaceable-joker delta is therefore negative (never a slot-limit raise).
        assert!(hint.shop_delta_score[0] < 0.0);
        assert!(hint.shop_delta_chips[0].is_finite());
        assert!(hint.shop_delta_mult[0].is_finite());
        assert!(hint.joker_drop_delta_score[0] < 0.0);
        // A scoring shop joker replaces the held +4 Mult joker and improves score.
        let scoring = Card::new(
            game.gs.next_sort_id(),
            centers::J_CAVENDISH,
            None,
            0.0,
            &ctx,
        );
        game.gs
            .areas
            .emplace(AreaId::ShopJokers, scoring, false, false);
        let hint2 = compute_physics_hint(&game);
        assert!(
            hint2.shop_delta_score[1] > 0.0,
            "full-slot scoring shop joker delta must be > 0"
        );
        for v in hint2
            .shop_delta_score
            .iter()
            .chain(hint2.shop_delta_chips.iter())
            .chain(hint2.shop_delta_mult.iter())
        {
            assert!(v.is_finite(), "non-finite full-slot delta: {v}");
        }
    }

    #[test]
    fn f3_physics_probe_eternal_negative_and_all_eternal_slots() {
        let ctx = CostContext::default();
        let mut game = new_selecting_hand_game("F3_ETERNAL_NEGATIVE");
        let mut held = Card::new(game.gs.next_sort_id(), centers::J_JOKER, None, 0.0, &ctx);
        held.ability.eternal = true;
        let held_id = held.sort_id;
        game.gs.areas.emplace(AreaId::Jokers, held, false, false);
        game.gs.joker_slots = 1.0;
        let shop = Card::new(
            game.gs.next_sort_id(),
            centers::J_CAVENDISH,
            None,
            0.0,
            &ctx,
        );
        game.gs
            .areas
            .emplace(AreaId::ShopJokers, shop, false, false);
        let hint = compute_physics_hint(&game);
        assert_eq!(hint.joker_drop_delta_score[0], 0.0);
        assert_eq!(hint.joker_drop_delta_chips[0], 0.0);
        assert_eq!(hint.joker_drop_delta_mult[0], 0.0);
        // All held jokers are Eternal while slots are full -> cannot buy non-Negative offer.
        assert_eq!(hint.shop_delta_score[0], 0.0);
        assert_eq!(hint.shop_delta_chips[0], 0.0);
        assert_eq!(hint.shop_delta_mult[0], 0.0);
        assert!(probe_drop_joker(&game, held_id).is_none());

        // Direct probe_add_joker: never raises joker_slots; non-Negative full add is a no-op;
        // Negative editions are allowed to exceed the slot count.
        let added = probe_add_joker(&game, shop);
        assert_eq!(added.gs.joker_slots, 1.0);
        assert_eq!(added.gs.areas.jokers().len(), 1);
        let mut negative = shop;
        negative.edition = Some(jackdaw_core::card::Edition::new(EditionKind::Negative));
        let added_negative = probe_add_joker(&game, negative);
        assert_eq!(added_negative.gs.joker_slots, 1.0);
        assert_eq!(added_negative.gs.areas.jokers().len(), 2);

        // One non-Eternal held joker plus one Eternal: the sellable one is replaced.
        let mut mixed = new_selecting_hand_game("F3_MIXED_ETERNAL");
        let mut eternal = Card::new(mixed.gs.next_sort_id(), centers::J_JOKER, None, 0.0, &ctx);
        eternal.ability.eternal = true;
        mixed
            .gs
            .areas
            .emplace(AreaId::Jokers, eternal, false, false);
        let sellable = Card::new(mixed.gs.next_sort_id(), centers::J_JOKER, None, 0.0, &ctx);
        mixed
            .gs
            .areas
            .emplace(AreaId::Jokers, sellable, false, false);
        mixed.gs.joker_slots = 2.0;
        let cavendish = Card::new(
            mixed.gs.next_sort_id(),
            centers::J_CAVENDISH,
            None,
            0.0,
            &ctx,
        );
        mixed
            .gs
            .areas
            .emplace(AreaId::ShopJokers, cavendish, false, false);
        let mixed_hint = compute_physics_hint(&mixed);
        assert!(mixed_hint.shop_delta_score[0] > 0.0);
        assert_eq!(mixed_hint.joker_drop_delta_score[0], 0.0);
        assert!(mixed_hint.joker_drop_delta_score[1] < 0.0);
    }

    #[test]
    fn f3_physics_probe_scoring_vs_utility_joker_sample_table() {
        let ctx = CostContext::default();
        for (label, center) in [
            ("+Chips Blue Joker", centers::J_BLUE_JOKER),
            ("+Mult Joker", centers::J_JOKER),
            ("xMult Cavendish", centers::J_CAVENDISH),
            ("Utility Credit Card", centers::J_CREDIT_CARD),
        ] {
            let mut game = new_selecting_hand_game("F3_JOKER_TABLE");
            let held = Card::new(game.gs.next_sort_id(), center, None, 0.0, &ctx);
            game.gs.areas.emplace(AreaId::Jokers, held, false, false);
            let shop = Card::new(game.gs.next_sort_id(), center, None, 0.0, &ctx);
            game.gs
                .areas
                .emplace(AreaId::ShopJokers, shop, false, false);
            let hint = compute_physics_hint(&game);
            if label.starts_with("Utility") {
                assert_eq!(hint.shop_delta_score[0], 0.0);
                assert_eq!(hint.shop_delta_chips[0], 0.0);
                assert_eq!(hint.shop_delta_mult[0], 0.0);
                assert_eq!(hint.joker_drop_delta_score[0], 0.0);
            } else {
                assert!(
                    hint.shop_delta_score[0] > 0.0,
                    "{label}: shop delta must be > 0"
                );
                assert!(
                    hint.joker_drop_delta_score[0] < 0.0,
                    "{label}: drop delta must be < 0"
                );
            }
        }
    }

    fn tests_poker_hands() -> Vec<balatro_core::schema::PokerHandView> {
        [
            ("Flush Five", 160.0, 16.0),
            ("Flush House", 140.0, 14.0),
            ("Five of a Kind", 120.0, 12.0),
            ("Straight Flush", 100.0, 8.0),
            ("Four of a Kind", 60.0, 7.0),
            ("Full House", 40.0, 4.0),
            ("Flush", 35.0, 4.0),
            ("Straight", 30.0, 4.0),
            ("Three of a Kind", 30.0, 3.0),
            ("Two Pair", 20.0, 2.0),
            ("Pair", 10.0, 2.0),
            ("High Card", 5.0, 1.0),
        ]
        .into_iter()
        .map(|(name, chips, mult)| balatro_core::schema::PokerHandView {
            name: name.to_string().into(),
            level: 1,
            chips,
            mult,
            played: 0,
        })
        .collect()
    }

    #[test]
    fn physics_plan_key_includes_deck_back_and_cache_is_thread_local_safe() {
        let red = new_selecting_hand_game("R1_CACHE_BACK_RED");
        let mut plasma = new_selecting_hand_game("R1_CACHE_BACK_PLASMA");
        plasma.gs.back = centers::B_PLASMA;
        let (_, red_key) = probe_public_inputs(&red).expect("red probe inputs");
        let (_, plasma_key) = probe_public_inputs(&plasma).expect("plasma probe inputs");
        let red_plan = probe_plan_key(&red, &red_key);
        let plasma_plan = probe_plan_key(&plasma, &plasma_key);
        assert_ne!(red_plan.back, plasma_plan.back);
        assert_ne!(red_plan, plasma_plan);

        // Ante/round (probe PRNG seed) and auxiliary public scoring state must invalidate
        // solved plans instead of reusing an incompatible global-cache entry.
        let mut next_ante = red.clone();
        next_ante.gs.round_resets.ante += 1.0;
        let (_, next_ante_key) = probe_public_inputs(&next_ante).expect("next ante inputs");
        let next_ante_plan = probe_plan_key(&next_ante, &next_ante_key);
        assert_ne!(next_ante_plan.ante, red_plan.ante);
        assert_ne!(next_ante_plan, red_plan);

        let mut next_round = red.clone();
        next_round.gs.round += 1.0;
        let (_, next_round_key) = probe_public_inputs(&next_round).expect("next round inputs");
        let next_round_plan = probe_plan_key(&next_round, &next_round_key);
        assert_ne!(next_round_plan.round, red_plan.round);
        assert_ne!(next_round_plan, red_plan);

        let mut next_aux = red.clone();
        next_aux.gs.hands[0].played += 1.0;
        let (_, next_aux_key) = probe_public_inputs(&next_aux).expect("next aux inputs");
        let next_aux_plan = probe_plan_key(&next_aux, &next_aux_key);
        assert_ne!(next_aux_plan.aux_hash, red_plan.aux_hash);
        assert_ne!(next_aux_plan, red_plan);

        let mut cache = PhysicsProbeCache::default();
        let cached_plasma = compute_physics_hint_cached(&plasma, &mut cache);
        let direct_plasma = compute_physics_hint(&plasma);
        assert_eq!(cached_plasma, direct_plasma);

        let cached_red = compute_physics_hint_cached(&red, &mut cache);
        let direct_red = compute_physics_hint(&red);
        assert_eq!(cached_red, direct_red);

        // Switching public aux/ante state between calls must match an uncached solve.
        let cached_next_ante = compute_physics_hint_cached(&next_ante, &mut cache);
        assert_eq!(cached_next_ante, compute_physics_hint(&next_ante));
        let cached_next_aux = compute_physics_hint_cached(&next_aux, &mut cache);
        assert_eq!(cached_next_aux, compute_physics_hint(&next_aux));
    }

    #[test]
    fn v34_play_subset_summary_matches_solution_and_entries() {
        let game = new_selecting_hand_game("V34_SUBSET_SUMMARY_1");
        let mut buf = SolverScratch::default();
        let mut subsets = PlaySubsets::default();
        let (sol, _cands) =
            solve_combat_with_subsets_and_candidates(&game, true, &mut buf, &mut subsets);
        let sol = sol.expect("combat solution");
        let summary = subsets.summary;
        assert_eq!(summary.total_subsets as usize, subsets.items.len());
        let expected_clearing = subsets.items.iter().filter(|s| s.feats[2] >= 0.5).count() as u32;
        assert_eq!(summary.clearing_subsets, expected_clearing);
        assert!((summary.best_score - sol.expected_score).abs() < 1e-9);
        assert!((summary.best_chips - sol.best_chips).abs() < 1e-9);
        assert!((summary.best_mult - sol.best_mult).abs() < 1e-9);
        assert_eq!(summary.best_len as usize, sol.play_indices.len());
        let expected_ht = balatro_core::token_encoder::POKER_HAND_NAMES
            .iter()
            .position(|&n| n == sol.hand_type)
            .expect("known hand type");
        assert_eq!(summary.best_ht_id as usize, expected_ht);
        let best_feat_score = subsets
            .items
            .iter()
            .map(|s| f64::from(s.feats[0]))
            .fold(f64::NEG_INFINITY, f64::max);
        let expected_feat_score = sol.expected_score.max(0.0).ln_1p() / 20.0;
        assert!((best_feat_score - expected_feat_score).abs() < 1e-5);
    }

    #[test]
    fn v34_physics_probe_cached_with_detail_matches_direct_hint_and_cache() {
        let mut game = new_selecting_hand_game("V34_PROBE_DETAIL_1");
        let ctx = CostContext::default();
        let held = Card::new(game.gs.next_sort_id(), centers::J_JOKER, None, 0.0, &ctx);
        game.gs.areas.emplace(AreaId::Jokers, held, false, false);
        let shop = Card::new(game.gs.next_sort_id(), centers::J_JOKER, None, 0.0, &ctx);
        game.gs
            .areas
            .emplace(AreaId::ShopJokers, shop, false, false);
        let direct = compute_physics_hint(&game);
        let mut cache = PhysicsProbeCache::default();
        let (cached, detail) = compute_physics_hint_cached_with_detail(&game, &mut cache);
        assert_eq!(cached, direct);
        assert_eq!(compute_physics_hint_cached(&game, &mut cache), direct);
        for v in [
            detail.base_score_mean,
            detail.base_chips_mean,
            detail.base_mult_mean,
            detail.shop_delta_score_min,
            detail.shop_delta_score_max,
            detail.shop_delta_score_mean,
        ] {
            assert!(v.is_finite(), "probe detail must be finite: {v}");
        }
        assert!(detail.base_score_mean > 0.0);
        assert!(detail.base_mult_mean > 0.0);
        assert!(detail.shop_delta_score_min <= detail.shop_delta_score_max);
        assert!(detail.shop_delta_score_mean >= detail.shop_delta_score_min);
        assert!(detail.shop_delta_score_mean <= detail.shop_delta_score_max);
        assert_eq!(detail.shop_delta_score_min, direct.shop_delta_score[0]);
        assert_eq!(detail.shop_delta_score_max, direct.shop_delta_score[0]);
        assert!(!detail.shop_sell_required);

        // Fast-path cache hit returns the identical detail without re-running the probe.
        let (cached2, detail2) = compute_physics_hint_cached_with_detail(&game, &mut cache);
        assert_eq!(cached2, cached);
        assert_eq!(detail2, detail);

        // Full joker slots mark sell_required for a non-Negative offer.
        game.gs.joker_slots = 1.0;
        let (full_hint, full_detail) = compute_physics_hint_cached_with_detail(&game, &mut cache);
        assert_eq!(full_hint, compute_physics_hint(&game));
        assert!(full_detail.shop_sell_required);
        assert!(full_detail.shop_delta_score_min <= full_detail.shop_delta_score_max);
    }

    #[test]
    fn restore_mutable_run_state_matches_full_clone_after_playhand() {
        let mut base = new_selecting_hand_game("RESTORE_PARITY_1");
        let ctx = CostContext::default();
        for center in [centers::J_JOKER, centers::J_HALF, centers::J_WEE] {
            let card = Card::new(base.gs.next_sort_id(), center, None, 0.0, &ctx);
            base.gs.areas.emplace(AreaId::Jokers, card, false, false);
        }
        let mut scratch = base.clone();
        let mut play_buf = Vec::new();
        let subsets: &[&[usize]] = &[&[0, 1], &[2, 3, 4], &[0, 1, 2, 3, 4]];
        for subset in subsets {
            restore_mutable_run_state(&mut scratch, &base);
            let _ = evaluate_subset_on_base(&mut scratch, &mut play_buf, subset);
            let mut fresh = base.clone();
            let _ = evaluate_subset_on_base(&mut fresh, &mut play_buf, subset);
            assert_eq!(scratch.gs, fresh.gs);
            assert_eq!(
                format!("{:?}", scratch.rt),
                format!("{:?}", fresh.rt),
                "runtime mismatch"
            );
            assert_eq!(scratch.trace, fresh.trace);
        }
    }

    #[test]
    fn v34_boss_impact_detail_matches_hint_and_zero_without_boss() {
        use balatro_core::physics_summary::BossImpactDetail;

        let base = boss_impact_snapshot();
        let mut no_boss = base.clone();
        no_boss.upcoming_boss_key = None;
        no_boss.blind = None;
        let (hint_none, detail_none) = estimate_boss_impact_detail(&no_boss);
        assert_eq!(hint_none, BossImpactHint::default());
        assert_eq!(detail_none, BossImpactDetail::default());

        let mut snap = base.clone();
        snap.blind = Some(boss_impact_blind("bl_wall", 1600.0, false));
        snap.upcoming_boss_key = Some("bl_wall".to_string().into());
        let hint_direct = estimate_boss_impact(&snap);
        let (hint_detail, detail) = estimate_boss_impact_detail(&snap);
        assert_eq!(hint_detail, hint_direct);
        assert_eq!(hint_detail, estimate_boss_impact_detail(&snap).0);
        assert!(detail.unrestricted_score.is_finite() && detail.unrestricted_score > 0.0);
        assert!(detail.under_boss_score.is_finite() && detail.under_boss_score > 0.0);
        assert!(detail.chips_target.is_finite() && detail.chips_target > 0.0);
        assert!(detail.available_hands.is_finite() && detail.available_hands >= 1.0);
        assert!(detail.rounds_until_boss.is_finite() && detail.rounds_until_boss >= 0.0);
        assert!(detail.joker_chips.is_finite() && detail.joker_chips >= 0.0);
        assert!(detail.joker_mult.is_finite() && detail.joker_mult >= 0.0);
        assert!(detail.joker_x_mult.is_finite() && detail.joker_x_mult >= 0.0);
        assert_eq!(detail.joker_count, snap.jokers.len() as f64);
    }

    #[test]
    #[ignore]
    fn bench_restore_vs_clone() {
        let mut base = Game::new_run(&RunSpec {
            back: centers::B_RED,
            stake: 8,
            seed: "BENCH_RESTORE_VS_CLONE".to_string(),
            challenge: None,
        })
        .expect("new_run");
        base.step_in_place(&Action::SelectBlind)
            .expect("select blind");
        let ctx = CostContext::default();
        for center in [
            centers::J_JOKER,
            centers::J_HALF,
            centers::J_WEE,
            centers::J_ABSTRACT,
        ] {
            let card = Card::new(base.gs.next_sort_id(), center, None, 0.0, &ctx);
            base.gs.areas.emplace(AreaId::Jokers, card, false, false);
        }
        let mut g = base.clone();
        let it = 100_000usize;
        let t = Instant::now();
        for _ in 0..it {
            g.clone_from(&base);
        }
        let clone_us = t.elapsed().as_secs_f64() * 1e6 / it as f64;
        let t = Instant::now();
        for _ in 0..it {
            restore_mutable_run_state(&mut g, &base);
        }
        let restore_us = t.elapsed().as_secs_f64() * 1e6 / it as f64;
        println!(
            "BENCH restore_vs_clone: clone_from_us={clone_us:.4} restore_mutable_us={restore_us:.4}"
        );
    }
}
