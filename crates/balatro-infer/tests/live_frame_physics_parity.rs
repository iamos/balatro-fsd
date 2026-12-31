//! Full-fidelity `PlayerView -> restore_game_from_public_view -> jackdaw_core` parity tests.
//!
//! Verifies that `balatro_infer::live_frame` entry points match direct `jackdaw_core`
//! execution bit-for-bit on hand-type-conditional jokers, retriggers, vouchers, blinds,
//! debuffed perishable jokers, and Amber Acorn hidden jokers.

use balatro_core::physics_summary::PHYSICS_SUMMARY_DIM;
use balatro_core::public_reseed::{DEFAULT_VIEW_KEY, public_player_view};
use balatro_infer::live_frame::{
    build_play_subsets_from_player_view_json, encode_live_frame_from_player_view_json,
    score_hand_subset_from_player_view_json,
};
use jackdaw_core::action::Action;
use jackdaw_core::area::AreaId;
use jackdaw_core::card::{Base, Card, CostContext, EditionKind, Facing, Rank, Seal, Suit};
use jackdaw_core::game::Game;
use jackdaw_core::hand_eval::HandType;
use jackdaw_core::run::RunSpec;
use jackdaw_core::state::BlindState;
use jackdaw_data::{blinds, center_by_key, centers};
use serde_json::Value;

fn new_combat_game(seed: &str) -> Game {
    let mut g = Game::new_run(&RunSpec {
        back: centers::B_RED,
        stake: 1,
        seed: seed.to_string(),
        challenge: None,
    })
    .expect("new_run");
    g.step(&Action::SelectBlind).expect("select blind");
    g
}

type HandCardSpec = (
    Suit,
    Rank,
    Option<&'static str>,
    Option<EditionKind>,
    Option<Seal>,
);
type CondJokerCase = (
    &'static str,
    &'static [(Suit, Rank)],
    &'static [usize],
    &'static [(Suit, Rank)],
    &'static [usize],
);
type NamedHandCase = (&'static str, Vec<(Suit, Rank)>, Vec<usize>);

fn set_hand(g: &mut Game, cards: &[HandCardSpec]) {
    let cost = CostContext::default();
    g.gs.areas.clear(AreaId::Hand);
    for (suit, rank, enh, edition, seal) in cards {
        let sort_id = g.gs.sim.next_sort_id;
        g.gs.sim.next_sort_id += 1;
        let center = enh.and_then(center_by_key).unwrap_or(centers::C_BASE);
        let mut c = Card::new(
            sort_id,
            center,
            Some(Base::front_for(*suit, *rank)),
            0.0,
            &cost,
        );
        if let Some(ed) = *edition {
            c.set_edition(Some(ed), &cost);
        }
        c.seal = *seal;
        g.gs.areas.push(AreaId::Hand, c);
    }
}

fn push_joker(g: &mut Game, key: &str) -> usize {
    let cost = CostContext::default();
    let sort_id = g.gs.sim.next_sort_id;
    g.gs.sim.next_sort_id += 1;
    let center = center_by_key(key).expect("joker center");
    let c = Card::new(
        sort_id,
        center,
        None,
        g.gs.current_round.hands_played,
        &cost,
    );
    let idx = g.gs.areas.jokers().len();
    g.gs.areas.push(AreaId::Jokers, c);
    idx
}

fn direct_play_score(g: &Game, indices: &[usize]) -> (f64, String, f64, f64) {
    let mut clone = g.clone();
    clone
        .step(&Action::PlayHand(indices.to_vec()))
        .expect("direct PlayHand");
    let last = clone.gs.sim.last_score.expect("last_score");
    (
        last.total,
        last.hand_type.name().to_string(),
        last.chips,
        last.mult,
    )
}

fn assert_player_view_matches_direct(g: &Game, indices: &[usize], label: &str) -> Value {
    let (exp_score, exp_ht, exp_chips, exp_mult) = direct_play_score(g, indices);
    let view_json = serde_json::to_string(&public_player_view(g, DEFAULT_VIEW_KEY))
        .expect("serialize PlayerView");
    let got_str = score_hand_subset_from_player_view_json(&view_json, indices)
        .unwrap_or_else(|e| panic!("{label}: score failed: {e}"));
    let got: Value = serde_json::from_str(&got_str).expect("parse score json");
    assert_eq!(
        got["hand_type"].as_str().expect("ht"),
        exp_ht,
        "{label}: hand_type mismatch"
    );
    assert_eq!(
        got["score"].as_f64().expect("score").to_bits(),
        exp_score.to_bits(),
        "{label}: score mismatch (got {} vs exp {})",
        got["score"],
        exp_score
    );
    assert_eq!(
        got["chips"].as_f64().expect("chips").to_bits(),
        exp_chips.to_bits(),
        "{label}: chips mismatch"
    );
    assert_eq!(
        got["mult"].as_f64().expect("mult").to_bits(),
        exp_mult.to_bits(),
        "{label}: mult mismatch"
    );
    got
}

#[test]
fn all_15_hand_type_conditional_jokers_match_exact() {
    let cases: &[CondJokerCase] = &[
        // t_mult (5)
        (
            "j_jolly",
            &[(Suit::Spades, Rank::King), (Suit::Hearts, Rank::King)],
            &[0, 1],
            &[(Suit::Spades, Rank::King), (Suit::Hearts, Rank::Queen)],
            &[0, 1],
        ),
        (
            "j_zany",
            &[
                (Suit::Spades, Rank::Seven),
                (Suit::Hearts, Rank::Seven),
                (Suit::Clubs, Rank::Seven),
            ],
            &[0, 1, 2],
            &[(Suit::Spades, Rank::Seven), (Suit::Hearts, Rank::Seven)],
            &[0, 1],
        ),
        (
            "j_mad",
            &[
                (Suit::Spades, Rank::Five),
                (Suit::Hearts, Rank::Five),
                (Suit::Clubs, Rank::Nine),
                (Suit::Diamonds, Rank::Nine),
            ],
            &[0, 1, 2, 3],
            &[(Suit::Spades, Rank::Five), (Suit::Hearts, Rank::Five)],
            &[0, 1],
        ),
        (
            "j_crazy",
            &[
                (Suit::Spades, Rank::Five),
                (Suit::Hearts, Rank::Six),
                (Suit::Clubs, Rank::Seven),
                (Suit::Diamonds, Rank::Eight),
                (Suit::Spades, Rank::Nine),
            ],
            &[0, 1, 2, 3, 4],
            &[(Suit::Spades, Rank::Five), (Suit::Hearts, Rank::Six)],
            &[0, 1],
        ),
        (
            "j_droll",
            &[
                (Suit::Hearts, Rank::Two),
                (Suit::Hearts, Rank::Four),
                (Suit::Hearts, Rank::Six),
                (Suit::Hearts, Rank::Eight),
                (Suit::Hearts, Rank::Ten),
            ],
            &[0, 1, 2, 3, 4],
            &[(Suit::Hearts, Rank::Two), (Suit::Spades, Rank::Four)],
            &[0, 1],
        ),
        // t_chips (5)
        (
            "j_sly",
            &[(Suit::Spades, Rank::Eight), (Suit::Hearts, Rank::Eight)],
            &[0, 1],
            &[(Suit::Spades, Rank::Eight), (Suit::Hearts, Rank::Ten)],
            &[0, 1],
        ),
        (
            "j_wily",
            &[
                (Suit::Spades, Rank::Four),
                (Suit::Hearts, Rank::Four),
                (Suit::Clubs, Rank::Four),
            ],
            &[0, 1, 2],
            &[(Suit::Spades, Rank::Four), (Suit::Hearts, Rank::Four)],
            &[0, 1],
        ),
        (
            "j_clever",
            &[
                (Suit::Spades, Rank::Three),
                (Suit::Hearts, Rank::Three),
                (Suit::Clubs, Rank::Ten),
                (Suit::Diamonds, Rank::Ten),
            ],
            &[0, 1, 2, 3],
            &[(Suit::Spades, Rank::Three), (Suit::Hearts, Rank::Three)],
            &[0, 1],
        ),
        (
            "j_devious",
            &[
                (Suit::Spades, Rank::Four),
                (Suit::Hearts, Rank::Five),
                (Suit::Clubs, Rank::Six),
                (Suit::Diamonds, Rank::Seven),
                (Suit::Spades, Rank::Eight),
            ],
            &[0, 1, 2, 3, 4],
            &[(Suit::Spades, Rank::Four), (Suit::Hearts, Rank::Five)],
            &[0, 1],
        ),
        (
            "j_crafty",
            &[
                (Suit::Clubs, Rank::Two),
                (Suit::Clubs, Rank::Five),
                (Suit::Clubs, Rank::Seven),
                (Suit::Clubs, Rank::Nine),
                (Suit::Clubs, Rank::Jack),
            ],
            &[0, 1, 2, 3, 4],
            &[(Suit::Clubs, Rank::Two), (Suit::Diamonds, Rank::Five)],
            &[0, 1],
        ),
        // Xmult (5)
        (
            "j_duo",
            &[(Suit::Spades, Rank::Ace), (Suit::Hearts, Rank::Ace)],
            &[0, 1],
            &[(Suit::Spades, Rank::Ace), (Suit::Hearts, Rank::Two)],
            &[0, 1],
        ),
        (
            "j_trio",
            &[
                (Suit::Spades, Rank::Six),
                (Suit::Hearts, Rank::Six),
                (Suit::Clubs, Rank::Six),
            ],
            &[0, 1, 2],
            &[(Suit::Spades, Rank::Six), (Suit::Hearts, Rank::Six)],
            &[0, 1],
        ),
        (
            "j_family",
            &[
                (Suit::Spades, Rank::Queen),
                (Suit::Hearts, Rank::Queen),
                (Suit::Clubs, Rank::Queen),
                (Suit::Diamonds, Rank::Queen),
            ],
            &[0, 1, 2, 3],
            &[
                (Suit::Spades, Rank::Queen),
                (Suit::Hearts, Rank::Queen),
                (Suit::Clubs, Rank::Queen),
            ],
            &[0, 1, 2],
        ),
        (
            "j_order",
            &[
                (Suit::Spades, Rank::Seven),
                (Suit::Hearts, Rank::Eight),
                (Suit::Clubs, Rank::Nine),
                (Suit::Diamonds, Rank::Ten),
                (Suit::Spades, Rank::Jack),
            ],
            &[0, 1, 2, 3, 4],
            &[(Suit::Spades, Rank::Seven), (Suit::Hearts, Rank::Eight)],
            &[0, 1],
        ),
        (
            "j_tribe",
            &[
                (Suit::Spades, Rank::Two),
                (Suit::Spades, Rank::Five),
                (Suit::Spades, Rank::Seven),
                (Suit::Spades, Rank::Nine),
                (Suit::Spades, Rank::King),
            ],
            &[0, 1, 2, 3, 4],
            &[(Suit::Spades, Rank::Two), (Suit::Hearts, Rank::Five)],
            &[0, 1],
        ),
    ];

    for (joker_key, trig_cards, trig_idx, non_cards, non_idx) in cases {
        let mut g_base = new_combat_game(&format!("COND_BASE_{joker_key}"));
        let mut g_joker = g_base.clone();
        push_joker(&mut g_joker, joker_key);

        let trig: Vec<_> = trig_cards
            .iter()
            .map(|&(s, r)| (s, r, None, None, None))
            .collect();
        set_hand(&mut g_base, &trig);
        set_hand(&mut g_joker, &trig);
        let base_trig = direct_play_score(&g_base, trig_idx).0;
        let got_trig =
            assert_player_view_matches_direct(&g_joker, trig_idx, &format!("{joker_key}_trig"));
        assert!(
            got_trig["score"].as_f64().unwrap() > base_trig,
            "{joker_key} should trigger on matching hand"
        );

        let non: Vec<_> = non_cards
            .iter()
            .map(|&(s, r)| (s, r, None, None, None))
            .collect();
        set_hand(&mut g_base, &non);
        set_hand(&mut g_joker, &non);
        let base_non = direct_play_score(&g_base, non_idx).0;
        let got_non =
            assert_player_view_matches_direct(&g_joker, non_idx, &format!("{joker_key}_nontrig"));
        assert_eq!(
            got_non["score"].as_f64().unwrap().to_bits(),
            base_non.to_bits(),
            "{joker_key} must contribute 1.00x (zero inflation) on non-triggering hand"
        );
    }
}

#[test]
fn mad_madness_egg_no_inflation_on_non_two_pair_and_triggers_on_two_pair_full_house() {
    let mut g_base = new_combat_game("MAD_MADNESS_EGG");
    let mut g = g_base.clone();
    push_joker(&mut g, "j_mad");
    push_joker(&mut g, "j_madness");
    push_joker(&mut g, "j_egg");

    // Non-trigger hands: exact 1.00x ratio vs jokerless baseline (madness starts at x1.0).
    let non_triggers: &[NamedHandCase] = &[
        (
            "Flush",
            vec![
                (Suit::Spades, Rank::Two),
                (Suit::Spades, Rank::Four),
                (Suit::Spades, Rank::Six),
                (Suit::Spades, Rank::Eight),
                (Suit::Spades, Rank::Ten),
            ],
            vec![0, 1, 2, 3, 4],
        ),
        (
            "Three of a Kind",
            vec![
                (Suit::Spades, Rank::Seven),
                (Suit::Hearts, Rank::Seven),
                (Suit::Clubs, Rank::Seven),
            ],
            vec![0, 1, 2],
        ),
        ("High Card", vec![(Suit::Spades, Rank::Ace)], vec![0]),
    ];
    for (name, cards, idx) in non_triggers {
        let hand: Vec<_> = cards
            .iter()
            .map(|&(s, r)| (s, r, None, None, None))
            .collect();
        set_hand(&mut g_base, &hand);
        set_hand(&mut g, &hand);
        let base_score = direct_play_score(&g_base, idx).0;
        let got = assert_player_view_matches_direct(&g, idx, name);
        let ratio = got["score"].as_f64().unwrap() / base_score;
        assert_eq!(
            ratio.to_bits(),
            1.0f64.to_bits(),
            "j_mad+j_madness+j_egg on {name} must be exact 1.00x, got {ratio}"
        );
    }

    // Trigger hands: Two Pair and Full House both contain Two Pair -> +10 mult.
    let triggers: &[NamedHandCase] = &[
        (
            "Two Pair",
            vec![
                (Suit::Spades, Rank::Five),
                (Suit::Hearts, Rank::Five),
                (Suit::Clubs, Rank::Nine),
                (Suit::Diamonds, Rank::Nine),
            ],
            vec![0, 1, 2, 3],
        ),
        (
            "Full House",
            vec![
                (Suit::Spades, Rank::Five),
                (Suit::Hearts, Rank::Five),
                (Suit::Clubs, Rank::Five),
                (Suit::Diamonds, Rank::Nine),
                (Suit::Spades, Rank::Nine),
            ],
            vec![0, 1, 2, 3, 4],
        ),
    ];
    for (name, cards, idx) in triggers {
        let hand: Vec<_> = cards
            .iter()
            .map(|&(s, r)| (s, r, None, None, None))
            .collect();
        set_hand(&mut g_base, &hand);
        set_hand(&mut g, &hand);
        let (base_score, _, base_chips, base_mult) = direct_play_score(&g_base, idx);
        let got = assert_player_view_matches_direct(&g, idx, name);
        assert_eq!(
            got["score"].as_f64().unwrap().to_bits(),
            (base_chips * (base_mult + 10.0)).to_bits(),
            "j_mad on {name} should add exactly +10 mult"
        );
        assert!(got["score"].as_f64().unwrap() > base_score);
    }
}

#[test]
fn high_parity_jokers_retriggers_boss_voucher_and_perishable_match_exact() {
    // 1. j_photograph + j_hanging_chad
    {
        let mut g = new_combat_game("PHOTO_CHAD");
        push_joker(&mut g, "j_photograph");
        push_joker(&mut g, "j_hanging_chad");
        set_hand(&mut g, &[(Suit::Spades, Rank::King, None, None, None)]);
        assert_player_view_matches_direct(&g, &[0], "photo_chad");
    }

    // 2. j_baron + j_mime (King held in hand)
    {
        let mut g = new_combat_game("BARON_MIME");
        push_joker(&mut g, "j_baron");
        push_joker(&mut g, "j_mime");
        set_hand(
            &mut g,
            &[
                (Suit::Spades, Rank::Two, None, None, None),
                (Suit::Hearts, Rank::King, None, None, None),
            ],
        );
        assert_player_view_matches_direct(&g, &[0], "baron_mime");
    }

    // 3. j_blackboard (all held cards Spades/Clubs -> x3)
    {
        let mut g = new_combat_game("BLACKBOARD");
        push_joker(&mut g, "j_blackboard");
        set_hand(
            &mut g,
            &[
                (Suit::Hearts, Rank::Two, None, None, None),
                (Suit::Spades, Rank::Five, None, None, None),
                (Suit::Clubs, Rank::Nine, None, None, None),
            ],
        );
        assert_player_view_matches_direct(&g, &[0], "blackboard_trig");
        set_hand(
            &mut g,
            &[
                (Suit::Spades, Rank::Two, None, None, None),
                (Suit::Hearts, Rank::Five, None, None, None),
            ],
        );
        assert_player_view_matches_direct(&g, &[0], "blackboard_nontrig");
    }

    // 4. j_card_sharp (same hand played twice this round -> x3)
    {
        let mut g = new_combat_game("CARD_SHARP");
        push_joker(&mut g, "j_card_sharp");
        g.gs.hands[HandType::HighCard.index()].played_this_round = 1.0;
        set_hand(&mut g, &[(Suit::Spades, Rank::Ace, None, None, None)]);
        let got = assert_player_view_matches_direct(&g, &[0], "card_sharp");
        assert_eq!(got["mult"].as_f64().unwrap(), 3.0);
    }

    // 5. Red Seal + Polychrome card retrigger (x1.5 * x1.5 = x2.25)
    {
        let mut g = new_combat_game("RED_POLY");
        set_hand(
            &mut g,
            &[(
                Suit::Spades,
                Rank::Ace,
                None,
                Some(EditionKind::Polychrome),
                Some(Seal::Red),
            )],
        );
        let got = assert_player_view_matches_direct(&g, &[0], "red_seal_polychrome");
        assert!(
            (got["mult"].as_f64().unwrap() - 2.25).abs() < 1e-9,
            "Red Seal + Polychrome must multiply by 2.25, got {}",
            got["mult"]
        );
    }

    // 6. bl_arm (The Arm -1 hand level before scoring)
    {
        let mut g = new_combat_game("BL_ARM");
        g.gs.hands[HandType::Pair.index()].level = 3.0;
        g.gs.hands[HandType::Pair.index()].chips = 40.0;
        g.gs.hands[HandType::Pair.index()].mult = 4.0;
        g.gs.blind = Some(BlindState {
            key: Some(blinds::BL_ARM),
            chips: 1000.0,
            mult: 2.0,
            dollars: 5.0,
            boss: true,
            disabled: false,
            triggered: false,
            prepped: false,
            eye_hands: Vec::new(),
            mouth_hand: None,
            discards_sub: None,
            hands_sub: None,
        });
        set_hand(
            &mut g,
            &[
                (Suit::Spades, Rank::Eight, None, None, None),
                (Suit::Hearts, Rank::Eight, None, None, None),
            ],
        );
        assert_player_view_matches_direct(&g, &[0, 1], "bl_arm");
    }

    // 7. v_observatory voucher (x1.5 per matching held Planet)
    {
        let mut g = new_combat_game("V_OBSERVATORY");
        g.gs.sets.used_vouchers.insert(centers::V_OBSERVATORY);
        let cost = CostContext::default();
        let sort_id = g.gs.sim.next_sort_id;
        g.gs.sim.next_sort_id += 1;
        let planet = Card::new(sort_id, centers::C_PLUTO, None, 0.0, &cost);
        g.gs.areas.push(AreaId::Consumables, planet);
        set_hand(&mut g, &[(Suit::Spades, Rank::Ace, None, None, None)]);
        let got = assert_player_view_matches_direct(&g, &[0], "v_observatory");
        assert!(
            (got["mult"].as_f64().unwrap() - 1.5).abs() < 1e-9,
            "v_observatory + Pluto should give x1.5 mult on High Card, got {}",
            got["mult"]
        );
    }

    // 8. Perishable debuffed joker (debuff=true / perish_tally=0 contributes 0)
    {
        let mut g_base = new_combat_game("PERISH_DEBUFF");
        let mut g = g_base.clone();
        let idx = push_joker(&mut g, "j_joker");
        g.gs.areas
            .jokers_mut()
            .get_mut(idx)
            .unwrap()
            .ability
            .perishable = true;
        g.gs.areas
            .jokers_mut()
            .get_mut(idx)
            .unwrap()
            .ability
            .perish_tally = Some(0.0).into();
        g.gs.areas.jokers_mut().get_mut(idx).unwrap().debuff = true;
        set_hand(&mut g_base, &[(Suit::Spades, Rank::Ace, None, None, None)]);
        set_hand(&mut g, &[(Suit::Spades, Rank::Ace, None, None, None)]);
        let base_score = direct_play_score(&g_base, &[0]).0;
        let got = assert_player_view_matches_direct(&g, &[0], "perishable_debuffed");
        assert_eq!(
            got["score"].as_f64().unwrap().to_bits(),
            base_score.to_bits(),
            "debuffed perishable joker must contribute 0"
        );
    }
}

#[test]
fn amber_acorn_hidden_jokers_and_strip_jokers_are_safe() {
    let mut g = new_combat_game("AMBER_ACORN_SAFETY");
    let idx0 = push_joker(&mut g, "j_joker");
    let idx1 = push_joker(&mut g, "j_mad");
    g.gs.areas.jokers_mut().get_mut(idx0).unwrap().facing = Facing::Back;
    g.gs.areas.jokers_mut().get_mut(idx1).unwrap().facing = Facing::Back;
    g.gs.blind = Some(BlindState {
        key: Some(blinds::BL_FINAL_ACORN),
        chips: 10000.0,
        mult: 2.0,
        dollars: 8.0,
        boss: true,
        disabled: false,
        triggered: false,
        prepped: false,
        eye_hands: Vec::new(),
        mouth_hand: None,
        discards_sub: None,
        hands_sub: None,
    });
    let view_json = serde_json::to_string(&public_player_view(&g, DEFAULT_VIEW_KEY))
        .expect("serialize PlayerView");
    let frame_str =
        encode_live_frame_from_player_view_json(&view_json, "v11_zero_drop_p2", true, true)
            .expect("amber acorn frame");
    let frame: Value = serde_json::from_str(&frame_str).expect("parse frame");
    assert_eq!(
        frame["physics_summary"].as_array().expect("ps").len(),
        PHYSICS_SUMMARY_DIM
    );
    for v in frame["physics_summary"].as_array().expect("ps") {
        assert!(v.as_f64().expect("finite").is_finite());
    }
    for j in frame["snapshot"]["jokers"].as_array().expect("jokers") {
        assert_eq!(j["key"], "hidden");
    }

    // strip_jokers=true must match a jokerless run's best play subset exactly.
    let mut g_with_joker = new_combat_game("STRIP_JOKERS");
    let g_no_joker = g_with_joker.clone();
    push_joker(&mut g_with_joker, "j_joker");
    let v_with =
        serde_json::to_string(&public_player_view(&g_with_joker, DEFAULT_VIEW_KEY)).unwrap();
    let v_none = serde_json::to_string(&public_player_view(&g_no_joker, DEFAULT_VIEW_KEY)).unwrap();
    let stripped: Value = serde_json::from_str(
        &build_play_subsets_from_player_view_json(&v_with, true).expect("stripped"),
    )
    .unwrap();
    let baseline: Value = serde_json::from_str(
        &build_play_subsets_from_player_view_json(&v_none, false).expect("baseline"),
    )
    .unwrap();
    assert_eq!(
        stripped["combat"]["expected_score"]
            .as_f64()
            .unwrap()
            .to_bits(),
        baseline["combat"]["expected_score"]
            .as_f64()
            .unwrap()
            .to_bits(),
        "strip_jokers=true must match jokerless baseline"
    );
}
