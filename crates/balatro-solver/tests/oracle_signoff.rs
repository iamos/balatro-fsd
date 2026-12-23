//! Independent release sign-off oracles for the Rust solver.
//!
//! These tests only use public solver/core/jackdaw APIs and never modify production code.

use std::collections::BTreeMap;

use balatro_core::encoder::PhysicsHint;
use balatro_core::rules;
use balatro_core::{PhaseKind, extract_snapshot};
use balatro_solver::{
    CombatSolution, PhysicsProbeCache, PlaySubsets, SolverScratch, compute_physics_hint,
    compute_physics_hint_cached, has_order_sensitive_joker, solve_combat,
    solve_combat_with_subsets_and_candidates_opt,
};
use jackdaw_core::action::Action;
use jackdaw_core::area::AreaId;
use jackdaw_core::card::{Card, CostContext, Rank, Suit};
use jackdaw_core::game::Game;
use jackdaw_core::run::RunSpec;
use jackdaw_core::state::{BlindSlot, Phase};
use jackdaw_core::trace::CashOutKind;
use jackdaw_data::{CENTERS, CenterId, CenterSet, center_by_key};

const DECKS: [&str; 15] = [
    "b_red",
    "b_blue",
    "b_yellow",
    "b_green",
    "b_black",
    "b_magic",
    "b_nebula",
    "b_ghost",
    "b_abandoned",
    "b_checkered",
    "b_zodiac",
    "b_painted",
    "b_anaglyph",
    "b_plasma",
    "b_erratic",
];

fn back_id(key: &str) -> CenterId {
    center_by_key(key).unwrap_or_else(|| panic!("missing deck center {key}"))
}

fn new_run(deck: &str, stake: u8, seed: &str) -> Game {
    Game::new_run(&RunSpec {
        back: back_id(deck),
        stake,
        seed: seed.to_string(),
        challenge: None,
    })
    .unwrap_or_else(|e| panic!("new_run failed for {deck} stake {stake}: {e}"))
}

fn new_selecting_hand_game(deck: &str, stake: u8, seed: &str) -> Game {
    let mut game = new_run(deck, stake, seed);
    game.step(&Action::SelectBlind)
        .unwrap_or_else(|e| panic!("SelectBlind failed for {deck}/{stake}: {e}"));
    assert_eq!(game.gs.phase, Phase::SelectingHand);
    game
}

fn trim_hand(game: &mut Game, n: usize) {
    while game.gs.areas.hand().len() > n {
        let last = game.gs.areas.hand().len() - 1;
        let _ = game.gs.areas.remove(AreaId::Hand, last);
    }
    assert_eq!(game.gs.areas.hand().len(), n);
}

fn set_card(game: &mut Game, idx: usize, rank: Rank, suit: Suit) {
    let mut hand = game.gs.areas.hand_mut();
    let base = hand[idx].base.as_mut().expect("playing card base");
    base.value = rank;
    base.suit = suit;
}

fn set_enhancement(game: &mut Game, idx: usize, key: &str) {
    let center = center_by_key(key).unwrap_or_else(|| panic!("missing enhancement {key}"));
    let mut hand = game.gs.areas.hand_mut();
    hand[idx].set_ability(center, 0.0);
}

fn add_joker(game: &mut Game, key: &str) {
    let center = center_by_key(key).unwrap_or_else(|| panic!("missing joker {key}"));
    let card = Card::new(
        game.gs.next_sort_id(),
        center,
        None,
        game.gs.hands_played,
        &CostContext::default(),
    );
    game.gs.areas.emplace(AreaId::Jokers, card, false, false);
}

fn add_shop_joker(game: &mut Game, key: &str) {
    let center = center_by_key(key).unwrap_or_else(|| panic!("missing joker {key}"));
    let card = Card::new(
        game.gs.next_sort_id(),
        center,
        None,
        game.gs.hands_played,
        &CostContext::default(),
    );
    game.gs
        .areas
        .emplace(AreaId::ShopJokers, card, false, false);
}

#[derive(Clone, Copy, Debug)]
enum HandKind {
    Flush,
    Pair,
    Face,
    Straight,
    SteelGlass,
}

fn set_hand_kind(game: &mut Game, kind: HandKind) {
    match kind {
        HandKind::Flush => {
            trim_hand(game, 5);
            for (i, rank) in [Rank::Two, Rank::Three, Rank::Four, Rank::Five, Rank::Six]
                .into_iter()
                .enumerate()
            {
                set_card(game, i, rank, Suit::Hearts);
            }
        }
        HandKind::Pair => {
            trim_hand(game, 2);
            set_card(game, 0, Rank::Ace, Suit::Hearts);
            set_card(game, 1, Rank::Ace, Suit::Spades);
        }
        HandKind::Face => {
            trim_hand(game, 4);
            set_card(game, 0, Rank::Jack, Suit::Hearts);
            set_card(game, 1, Rank::Queen, Suit::Diamonds);
            set_card(game, 2, Rank::King, Suit::Clubs);
            set_card(game, 3, Rank::Jack, Suit::Spades);
        }
        HandKind::Straight => {
            trim_hand(game, 5);
            for (i, (rank, suit)) in [
                (Rank::Three, Suit::Spades),
                (Rank::Four, Suit::Hearts),
                (Rank::Five, Suit::Diamonds),
                (Rank::Six, Suit::Clubs),
                (Rank::Seven, Suit::Spades),
            ]
            .into_iter()
            .enumerate()
            {
                set_card(game, i, rank, suit);
            }
        }
        HandKind::SteelGlass => {
            trim_hand(game, 4);
            set_card(game, 0, Rank::Ace, Suit::Hearts);
            set_card(game, 1, Rank::King, Suit::Spades);
            set_card(game, 2, Rank::Queen, Suit::Diamonds);
            set_card(game, 3, Rank::Jack, Suit::Clubs);
            set_enhancement(game, 0, "m_steel");
            set_enhancement(game, 1, "m_glass");
            set_enhancement(game, 2, "m_mult");
        }
    }
}

fn solve_combat_opt(game: &Game) -> Option<CombatSolution> {
    let mut buf = SolverScratch::default();
    let mut subsets = PlaySubsets::default();
    solve_combat_with_subsets_and_candidates_opt(game, true, true, &mut buf, &mut subsets).0
}

fn play_solution_score(game: &Game, sol: &CombatSolution) -> f64 {
    let mut played = game.clone();
    for &idx in &sol.joker_swaps {
        played
            .step_in_place(&Action::SwapJokersRight(idx))
            .unwrap_or_else(|e| panic!("solver joker swap {idx} illegal: {e}"));
    }
    played
        .step_in_place(&Action::PlayHand(sol.play_indices.clone()))
        .unwrap_or_else(|e| panic!("solver play {:?} illegal: {e}", sol.play_indices));
    played.gs.sim.last_score.expect("engine last_score").total
}

fn physics_max_abs_diff(a: &PhysicsHint, b: &PhysicsHint) -> f64 {
    let mut m = 0.0f64;
    for (x, y) in a
        .joker_drop_delta_score
        .iter()
        .zip(b.joker_drop_delta_score.iter())
        .chain(
            a.joker_drop_delta_chips
                .iter()
                .zip(b.joker_drop_delta_chips.iter()),
        )
        .chain(
            a.joker_drop_delta_mult
                .iter()
                .zip(b.joker_drop_delta_mult.iter()),
        )
        .chain(a.shop_delta_score.iter().zip(b.shop_delta_score.iter()))
        .chain(a.shop_delta_chips.iter().zip(b.shop_delta_chips.iter()))
        .chain(a.shop_delta_mult.iter().zip(b.shop_delta_mult.iter()))
        .chain(a.pack_delta_score.iter().zip(b.pack_delta_score.iter()))
        .chain(a.pack_delta_chips.iter().zip(b.pack_delta_chips.iter()))
        .chain(a.pack_delta_mult.iter().zip(b.pack_delta_mult.iter()))
    {
        let d = (*x - *y).abs();
        if !d.is_finite() {
            return f64::INFINITY;
        }
        if d > m {
            m = d;
        }
    }
    m
}

#[test]
fn oracle_combat_score_matches_engine() {
    let mut checked = 0usize;
    let mut mismatches = Vec::new();
    let mut worst = 0.0f64;

    for (d_idx, deck) in DECKS.iter().enumerate() {
        for stake in 1..=8u8 {
            let seed = format!("ORACLE_COMBAT_{deck}_{stake}");
            let mut game = new_selecting_hand_game(deck, stake, &seed);
            let hand_kind = match (d_idx + stake as usize) % 4 {
                0 => HandKind::Flush,
                1 => HandKind::Pair,
                2 => HandKind::Face,
                _ => HandKind::Straight,
            };
            set_hand_kind(&mut game, hand_kind);
            match (d_idx + stake as usize) % 5 {
                0 => {}
                1 => add_joker(&mut game, "j_joker"),
                2 => {
                    add_joker(&mut game, "j_cavendish");
                    add_joker(&mut game, "j_joker");
                }
                3 => {
                    add_joker(&mut game, "j_joker");
                    add_joker(&mut game, "j_cavendish");
                }
                _ => {
                    add_joker(&mut game, "j_joker");
                    add_joker(&mut game, "j_cavendish");
                    add_joker(&mut game, "j_blue_joker");
                }
            }
            let sol = solve_combat_opt(&game)
                .unwrap_or_else(|| panic!("no combat solution for {deck}/stake {stake}"));
            let actual = play_solution_score(&game, &sol);
            let diff = (actual - sol.expected_score).abs();
            if actual != sol.expected_score {
                worst = worst.max(diff);
                mismatches.push(format!(
                    "{deck}/stake={stake}/hand={hand_kind:?}: predicted={} actual={} diff={diff:e}",
                    sol.expected_score, actual
                ));
            }
            checked += 1;
        }
    }
    println!(
        "oracle_combat_score_matches_engine checked={checked} mismatches={} worst_abs_diff={worst:e}",
        mismatches.len()
    );
    assert_eq!(checked, 120, "must test all 15 decks x 8 stakes");
    assert!(
        mismatches.is_empty(),
        "combat predicted score != actual engine score:\n{}",
        mismatches.join("\n")
    );
}

fn all_standard_joker_centers() -> Vec<&'static str> {
    let mut keys: Vec<&'static str> = CENTERS
        .iter()
        .filter(|c| c.set == CenterSet::Joker && c.key.starts_with("j_"))
        .map(|c| c.key)
        .collect();
    keys.sort_unstable();
    keys.dedup();
    keys
}

fn permutations(n: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let mut cur: Vec<usize> = (0..n).collect();
    fn rec(k: usize, cur: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if k == cur.len() {
            out.push(cur.clone());
            return;
        }
        for i in k..cur.len() {
            cur.swap(k, i);
            rec(k + 1, cur, out);
            cur.swap(k, i);
        }
    }
    rec(0, &mut cur, &mut out);
    out
}

fn brute_force_best(game: &Game) -> f64 {
    let hand_len = game.gs.areas.hand().len();
    let n_jokers = game.gs.areas.jokers().len();
    let perms = permutations(n_jokers);
    let mut best = 0.0f64;
    let mut trial = game.clone();
    for perm in &perms {
        let mut ordered = game.clone();
        ordered.gs.areas.reorder(AreaId::Jokers, perm);
        for mask in 1u32..(1u32 << hand_len) {
            if mask.count_ones() > 5 {
                continue;
            }
            let indices: Vec<usize> = (0..hand_len).filter(|&i| mask & (1u32 << i) != 0).collect();
            trial.clone_from(&ordered);
            if trial.step_in_place(&Action::PlayHand(indices)).is_ok()
                && let Some(last) = trial.gs.sim.last_score
                && last.total.is_finite()
            {
                best = best.max(last.total);
            }
        }
    }
    best
}

fn joker_game_with(hand: HandKind, order: &[&str]) -> Game {
    let mut game = new_selecting_hand_game("b_red", 1, "ORACLE_JOKER_ORDER");
    set_hand_kind(&mut game, hand);
    for &key in order {
        add_joker(&mut game, key);
    }
    game
}

fn brute_for_order(hand: HandKind, jokers: &[&str]) -> f64 {
    brute_force_best(&joker_game_with(hand, jokers))
}

fn solver_score_info(hand: HandKind, jokers: &[&str]) -> (f64, bool) {
    let game = joker_game_with(hand, jokers);
    let gate = has_order_sensitive_joker(game.gs.areas.jokers().iter());
    let sol =
        solve_combat(&game).unwrap_or_else(|| panic!("no solver result for jokers {:?}", jokers));
    let actual = play_solution_score(&game, &sol);
    assert_eq!(
        actual, sol.expected_score,
        "solve_combat predicted {} != actual {} for hand={hand:?} jokers={jokers:?} swaps={:?} play={:?}",
        sol.expected_score, actual, sol.joker_swaps, sol.play_indices
    );
    (sol.expected_score, gate)
}

#[test]
fn oracle_order_sensitive_joker_completeness() {
    let standard = all_standard_joker_centers();
    assert!(
        standard.len() >= 145,
        "expected ~150 standard jokers, found {}",
        standard.len()
    );
    let mut missing = Vec::new();
    for &key in &standard {
        let center = center_by_key(key).expect("joker center");
        let card = Card::new(0, center, None, 0.0, &CostContext::default());
        if !has_order_sensitive_joker(std::iter::once(&card)) {
            missing.push(key);
        }
    }
    println!(
        "oracle_order_sensitive_joker_completeness total_jokers={} missing_from_gate={} keys={:?}",
        standard.len(),
        missing.len(),
        missing
    );

    const HANDS: [HandKind; 4] = [
        HandKind::Flush,
        HandKind::Pair,
        HandKind::Face,
        HandKind::SteelGlass,
    ];
    const PAIR_ANCHORS: [(&str, &str); 4] = [
        ("j_blueprint", "j_blueprint"),
        ("j_brainstorm", "j_brainstorm"),
        ("j_joker", "representative_+Mult"),
        ("j_cavendish", "representative_xMult"),
    ];
    const TRIPLES: [(&str, &str); 2] =
        [("j_blueprint", "j_joker"), ("j_brainstorm", "j_cavendish")];

    let mut failures: BTreeMap<String, f64> = BTreeMap::new();
    let mut gate_false_failures: BTreeMap<String, f64> = BTreeMap::new();
    let mut max_abs_ok = 0.0f64;
    let mut compared = 0usize;
    let eps = 1e-6;

    for &jkey in &missing {
        for &(anchor, _anchor_name) in &PAIR_ANCHORS {
            for hand in HANDS {
                if jkey == anchor {
                    continue;
                }
                let forward = [anchor, jkey];
                let reverse = [jkey, anchor];
                let brute = brute_for_order(hand, &forward);
                let (s_forward, gate_forward) = solver_score_info(hand, &forward);
                let (s_reverse, gate_reverse) = solver_score_info(hand, &reverse);
                for (arrangement, solver, gate) in [
                    (forward, s_forward, gate_forward),
                    (reverse, s_reverse, gate_reverse),
                ] {
                    compared += 1;
                    let diff = brute - solver;
                    if diff > eps {
                        println!(
                            "FAIL joker={jkey} hand={hand:?} arrangement={arrangement:?} gate_active={gate} solver={solver:.9} brute={brute:.9} diff={diff:.9}"
                        );
                        let entry = failures.entry(jkey.to_string()).or_insert(0.0);
                        *entry = entry.max(diff);
                        if !gate {
                            let g_entry =
                                gate_false_failures.entry(jkey.to_string()).or_insert(0.0);
                            *g_entry = g_entry.max(diff);
                        }
                    } else {
                        max_abs_ok = max_abs_ok.max(diff.abs());
                    }
                }
            }
        }
        for &(a1, a2) in &TRIPLES {
            for hand in HANDS {
                let triple_forward = [a1, jkey, a2];
                let triple_reverse = [jkey, a1, a2];
                let brute = brute_for_order(hand, &triple_forward);
                let (s_forward, gate_forward) = solver_score_info(hand, &triple_forward);
                let (s_reverse, gate_reverse) = solver_score_info(hand, &triple_reverse);
                for (arrangement, solver, gate) in [
                    (triple_forward, s_forward, gate_forward),
                    (triple_reverse, s_reverse, gate_reverse),
                ] {
                    compared += 1;
                    let diff = brute - solver;
                    if diff > eps {
                        println!(
                            "FAIL joker={jkey} hand={hand:?} triple={arrangement:?} gate_active={gate} solver={solver:.9} brute={brute:.9} diff={diff:.9}"
                        );
                        let entry = failures.entry(jkey.to_string()).or_insert(0.0);
                        *entry = entry.max(diff);
                        if !gate {
                            let g_entry =
                                gate_false_failures.entry(jkey.to_string()).or_insert(0.0);
                            *g_entry = g_entry.max(diff);
                        }
                    } else {
                        max_abs_ok = max_abs_ok.max(diff.abs());
                    }
                }
            }
        }
    }
    println!(
        "oracle_order_sensitive_joker_completeness compared={compared} failed_jokers={} gate_false_failed_jokers={} max_pruned_minus_brute_ok={max_abs_ok:e}",
        failures.len(),
        gate_false_failures.len()
    );
    if !failures.is_empty() {
        println!("PRUNING_ON_LOWER_THAN_BRUTE_KEYS_AND_MAX_SCORE_DIFFS:");
        for (key, diff) in &failures {
            println!("  {key}: {diff:.9}");
        }
    }
    if !gate_false_failures.is_empty() {
        println!("GATE_FALSE_MISSING_KEYS_AND_MAX_SCORE_DIFFS:");
        for (key, diff) in &gate_false_failures {
            println!("  {key}: {diff:.9}");
        }
    }
    assert!(
        failures.is_empty(),
        "solve_combat joker-order pruning missed optimal score for {} joker(s): {:?}",
        failures.len(),
        failures
    );
}

#[test]
fn oracle_rules_boss_targets_8x15x8() {
    let boss_keys = ["bl_wall", "bl_needle", "bl_final_vessel", "bl_hook"];
    let mut checked = 0usize;
    let mut mismatches = Vec::new();

    for deck in DECKS {
        for stake in 1..=8u8 {
            let base = new_run(deck, stake, &format!("ORACLE_BOSS_{deck}_{stake}"));
            for ante in 1..=8u32 {
                for &boss_key in &boss_keys {
                    let mut game = base.clone();
                    game.gs.round_resets.ante = f64::from(ante);
                    let blind = jackdaw_data::blind_by_key(boss_key)
                        .unwrap_or_else(|| panic!("missing boss blind {boss_key}"));
                    game.gs.round_resets.blind_choices[BlindSlot::Boss.index()] = Some(blind);
                    game.gs.blind_on_deck = Some(BlindSlot::Boss);
                    let snap = extract_snapshot(&game);
                    game.step(&Action::SelectBlind).unwrap_or_else(|e| {
                        panic!("SelectBlind failed for {deck}/{stake}/ante{ante}/{boss_key}: {e}")
                    });
                    let actual = game
                        .gs
                        .blind
                        .as_ref()
                        .expect("blind after SelectBlind")
                        .chips;
                    let expected = rules::boss_target_chips(&snap, ante, Some(boss_key), None);
                    checked += 1;
                    if actual != expected {
                        mismatches.push(format!(
                            "{deck}/stake={stake}/ante={ante}/boss={boss_key}: rules={expected} engine={actual} diff={:e}",
                            (expected - actual).abs()
                        ));
                    }
                }
            }
        }
    }
    // Explicit representative multiplier assertions.
    let mut snap = extract_snapshot(&new_run("b_red", 1, "ORACLE_BOSS_MULT"));
    snap.ante_scaling = 1.0;
    for (key, mult) in [
        ("bl_wall", 4.0),
        ("bl_needle", 1.0),
        ("bl_final_vessel", 6.0),
        ("bl_hook", 2.0),
    ] {
        let got = rules::boss_target_chips(&snap, 1, Some(key), None);
        let base = jackdaw_data::blind_amount(rules::stake_scaling_level(1), 1);
        assert_eq!(got, base * mult, "boss_chip_mult mismatch for {key}");
    }
    println!(
        "oracle_rules_boss_targets_8x15x8 checked={checked} mismatches={}",
        mismatches.len()
    );
    assert!(
        mismatches.is_empty(),
        "boss target mismatches:\n{}",
        mismatches.join("\n")
    );
}

#[test]
fn oracle_rules_economy_and_interest() {
    let voucher_caps: [(&str, f64); 3] = [
        ("none", 25.0),
        ("v_seed_money", 50.0),
        ("v_money_tree", 100.0),
    ];
    let dollars_values = [0i64, 4, 5, 24, 25, 27, 49, 50, 99, 100];
    let mut cases = 0usize;
    let mut mismatches = Vec::new();
    let mut rental_cases = 0usize;

    for deck in DECKS {
        for &(voucher, cap) in &voucher_caps {
            for &dollars in &dollars_values {
                for rentals in 0..=3usize {
                    let mut game = new_run(
                        deck,
                        1,
                        &format!("ORACLE_ECON_{deck}_{voucher}_{dollars}_{rentals}"),
                    );
                    game.step(&Action::SelectBlind).unwrap_or_else(|e| {
                        panic!(
                            "SelectBlind failed for econ {deck}/{voucher}/{dollars}/{rentals}: {e}"
                        )
                    });
                    game.set_record_scoring(true);
                    game.gs.dollars = dollars as f64;
                    game.gs.interest_cap = cap;
                    if voucher != "none" {
                        let voucher_center = center_by_key(voucher)
                            .unwrap_or_else(|| panic!("missing voucher {voucher}"));
                        let extra = voucher_center
                            .get()
                            .config_num("extra")
                            .expect("voucher extra");
                        assert_eq!(extra, cap, "unexpected voucher cap for {voucher}");
                    }
                    for _ in 0..rentals {
                        let mut card = Card::new(
                            game.gs.next_sort_id(),
                            jackdaw_data::centers::J_JOKER,
                            None,
                            0.0,
                            &CostContext::default(),
                        );
                        card.ability.rental = true;
                        game.gs.areas.emplace(AreaId::Jokers, card, false, false);
                    }
                    game.gs.chips = 1.0e9;
                    game.gs.current_round.hands_left = 1.0;
                    let hand_len = game.gs.areas.hand().len();
                    assert!(hand_len > 0);
                    game.step(&Action::PlayHand(vec![0])).unwrap_or_else(|e| {
                        panic!("PlayHand failed for econ {deck}/{voucher}/{dollars}/{rentals}: {e}")
                    });
                    assert_eq!(
                        game.gs.phase,
                        Phase::RoundEval,
                        "expected RoundEval for econ {deck}/{voucher}/{dollars}/{rentals}"
                    );
                    let expected_effective = dollars as f64 - 3.0 * rentals as f64;
                    if game.gs.dollars != expected_effective {
                        mismatches.push(format!(
                            "{deck}/{voucher}/dollars={dollars}/rentals={rentals}: effective dollars {} != {expected_effective}",
                            game.gs.dollars
                        ));
                    }
                    let actual_interest = game
                        .last_cash_out()
                        .and_then(|trace| {
                            trace
                                .rows
                                .iter()
                                .find(|r| r.kind == CashOutKind::Interest)
                                .map(|r| r.dollars)
                        })
                        .unwrap_or(0.0);
                    let snap = extract_snapshot(&game);
                    let rules_interest = rules::interest_for_dollars(&snap, snap.dollars);
                    if actual_interest != rules_interest {
                        mismatches.push(format!(
                            "{deck}/{voucher}/dollars={dollars}/rentals={rentals}: rules={rules_interest} jackdaw_interest_row={actual_interest} snap_dollars={} no_interest={} cap={}",
                            snap.dollars, snap.no_interest, snap.interest_cap
                        ));
                    }
                    if rentals > 0 {
                        rental_cases += 1;
                    }
                    cases += 1;
                }
            }
        }
    }
    println!(
        "oracle_rules_economy_and_interest cases={cases} rental_cases={rental_cases} mismatches={}",
        mismatches.len()
    );
    assert_eq!(cases, 15 * 3 * 10 * 4);
    assert!(
        mismatches.is_empty(),
        "economy/interest mismatches:\n{}",
        mismatches.join("\n")
    );
}

#[test]
fn oracle_cache_cold_vs_warm_and_hidden_invariance() {
    // 1) Warm cached vs cold non-cached physics hints alternating all 15 decks on one thread.
    let mut shared_cache = PhysicsProbeCache::default();
    let mut cold_warm_max = 0.0f64;
    let mut cold_warm_cases = 0usize;
    for _cycle in 0..3 {
        for deck in DECKS {
            let mut game = new_selecting_hand_game(deck, 1, "ORACLE_CACHE_WARM");
            add_joker(&mut game, "j_joker");
            add_joker(&mut game, "j_cavendish");
            add_shop_joker(&mut game, "j_joker");
            let cold = compute_physics_hint(&game);
            let warm = compute_physics_hint_cached(&game, &mut shared_cache);
            cold_warm_max = cold_warm_max.max(physics_max_abs_diff(&cold, &warm));
            cold_warm_cases += 1;
        }
    }
    assert_eq!(cold_warm_cases, 15 * 3);
    assert_eq!(
        cold_warm_max, 0.0,
        "warm cache != cold physics hint (max_abs_diff={cold_warm_max:e})"
    );

    // 2) Same public state, different hidden draw-pile order and hidden RNG.
    let mut base = new_selecting_hand_game("b_plasma", 8, "ORACLE_HIDDEN_INV");
    set_hand_kind(&mut base, HandKind::Straight);
    add_joker(&mut base, "j_joker");
    add_joker(&mut base, "j_cavendish");
    add_joker(&mut base, "j_blueprint");
    add_shop_joker(&mut base, "j_joker");

    let mut hidden = base.clone();
    let n_deck = hidden.gs.areas.deck().len();
    let reversed: Vec<usize> = (0..n_deck).rev().collect();
    hidden.gs.areas.reorder(AreaId::Deck, &reversed);
    for i in 0..16usize {
        let key = format!("ORACLE_HIDDEN_RNG_{i}");
        let _ = hidden.gs.rng.seed(&key);
    }

    let base_snap = extract_snapshot(&base);
    let hidden_snap = extract_snapshot(&hidden);
    assert_eq!(
        base_snap, hidden_snap,
        "hidden RNG/deck-order mutation changed the public snapshot"
    );
    assert_eq!(base_snap.phase, PhaseKind::SelectingHand);

    let sol_base = solve_combat(&base).expect("base combat solution");
    let sol_hidden = solve_combat(&hidden).expect("hidden combat solution");
    assert_eq!(
        sol_base, sol_hidden,
        "solve_combat changed under hidden RNG/deck-order mutation"
    );

    let mut cache_base = PhysicsProbeCache::default();
    let mut cache_hidden = PhysicsProbeCache::default();
    let hint_base = compute_physics_hint_cached(&base, &mut cache_base);
    let hint_hidden = compute_physics_hint_cached(&hidden, &mut cache_hidden);
    let hidden_diff = physics_max_abs_diff(&hint_base, &hint_hidden);
    assert_eq!(
        hidden_diff, 0.0,
        "compute_physics_hint_cached changed under hidden RNG/deck-order mutation (max_abs_diff={hidden_diff:e})"
    );
    println!(
        "oracle_cache_cold_vs_warm_and_hidden_invariance cold_warm_cases={cold_warm_cases} cold_warm_max_abs_diff={cold_warm_max:e} hidden_max_abs_diff={hidden_diff:e} solve_combat_equal=true"
    );
}
