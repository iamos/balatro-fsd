//! Regression tests for the 15-deck edge-case audit fixes in `balatro-solver`.

use balatro_core::encoder::PhysicsHint;
use balatro_core::extract_snapshot;
use balatro_core::schema::{
    BlindView, CardView, JokerView, PhaseKind, PokerHandView, StateSnapshot,
};
use balatro_solver::{
    DiscardFeatureInput, PhysicsProbeCache, compute_physics_hint, compute_physics_hint_cached,
    estimate_boss_impact, estimate_discard_features, optimize_hand_order, solve_combat,
    solve_from_snapshot,
};
use jackdaw_core::action::Action;
use jackdaw_core::card::Facing;
use jackdaw_core::debug::{AddKey, AddSpec};
use jackdaw_core::game::Game;
use jackdaw_core::run::RunSpec;
use jackdaw_data::center_by_key;
use serde_json::json;

fn new_game(deck: &str, stake: u8, seed: &str) -> Game {
    Game::new_run(&RunSpec {
        back: center_by_key(deck).expect("deck"),
        stake,
        seed: seed.to_string(),
        challenge: None,
    })
    .expect("new_run")
}

fn add_joker(game: &mut Game, key: &str) {
    let id = center_by_key(key).expect("joker");
    let spec = AddSpec::new(AddKey::Joker(id));
    game.debug_add(&spec).expect("add joker");
}

fn add_consumable(game: &mut Game, key: &str) {
    let id = center_by_key(key).expect("consumable");
    let spec = AddSpec::new(AddKey::Consumable(id));
    game.debug_add(&spec).expect("add consumable");
}

fn fixture_snapshot() -> StateSnapshot {
    let raw = include_str!("../../../tests/fixtures/selecting_hand.json");
    let value: serde_json::Value = serde_json::from_str(raw).expect("fixture json");
    serde_json::from_value(value["snapshot"].clone()).expect("snapshot")
}

fn standard_poker_hands() -> Vec<PokerHandView> {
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
    .map(|(name, chips, mult)| PokerHandView {
        name: name.to_string().into(),
        level: 1,
        chips,
        mult,
        played: 0,
    })
    .collect()
}

fn card(index: usize, rank: &str, suit: &str, chips: f64) -> CardView {
    CardView {
        index,
        sort_id: index as u32 + 1,
        rank: Some(rank.to_string().into()),
        suit: Some(suit.to_string().into()),
        enhancement: None,
        edition: None,
        seal: None,
        debuffed: false,
        forced_selection: false,
        base_chips: chips,
    }
}

fn joker(index: usize, key: &str) -> JokerView {
    JokerView {
        index,
        sort_id: index as u32 + 1,
        key: key.to_string().into(),
        name: key.to_string().into(),
        edition: None,
        sell_cost: 2,
        eternal: false,
        perishable: false,
        rental: false,
        debuffed: false,
        chips_val: 0.0,
        mult_val: 0.0,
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

fn max_physics_diff(a: &PhysicsHint, b: &PhysicsHint) -> f64 {
    let mut m = 0.0f64;
    for (x, y) in a
        .joker_drop_delta_score
        .iter()
        .zip(b.joker_drop_delta_score.iter())
    {
        m = m.max((x - y).abs());
    }
    for (x, y) in a
        .joker_drop_delta_chips
        .iter()
        .zip(b.joker_drop_delta_chips.iter())
    {
        m = m.max((x - y).abs());
    }
    for (x, y) in a
        .joker_drop_delta_mult
        .iter()
        .zip(b.joker_drop_delta_mult.iter())
    {
        m = m.max((x - y).abs());
    }
    for (x, y) in a.shop_delta_score.iter().zip(b.shop_delta_score.iter()) {
        m = m.max((x - y).abs());
    }
    for (x, y) in a.shop_delta_chips.iter().zip(b.shop_delta_chips.iter()) {
        m = m.max((x - y).abs());
    }
    for (x, y) in a.shop_delta_mult.iter().zip(b.shop_delta_mult.iter()) {
        m = m.max((x - y).abs());
    }
    for (x, y) in a.pack_delta_score.iter().zip(b.pack_delta_score.iter()) {
        m = m.max((x - y).abs());
    }
    m
}

#[test]
fn p0_face_down_solver_is_invariant_under_hidden_identity_perturbation() {
    // The House: hidden hand card identities must not affect solve_combat.
    let mut game = new_game("b_red", 1, "REG_SOLVER_HOUSE");
    game.apply_setup_op(&json!({"op": "force_boss", "key": "bl_house"}))
        .expect("force house");
    game.step(&Action::SelectBlind).expect("select blind");
    let sol_a = solve_combat(&game).expect("combat a");
    let mut game_b = game.clone();
    let mut idents = Vec::new();
    game_b.gs.areas.hand_mut().for_each(|c| {
        idents.push((c.center, c.base, c.edition, c.seal, c.ability.bonus));
    });
    idents.rotate_left(1);
    let mut idx = 0usize;
    game_b.gs.areas.hand_mut().for_each(|c| {
        let (center, base, edition, seal, bonus) = idents[idx];
        c.center = center;
        c.base = base;
        c.edition = edition;
        c.seal = seal;
        c.ability.bonus = bonus;
        idx += 1;
    });
    let sol_b = solve_combat(&game_b).expect("combat b");
    assert_eq!(sol_a.expected_score, sol_b.expected_score);
    assert_eq!(sol_a.hand_type, sol_b.hand_type);
    assert_eq!(sol_a.play_indices, sol_b.play_indices);

    // Amber Acorn: face-down jokers never drive hidden reorder / physics deltas.
    let mut amber = new_game("b_red", 1, "REG_SOLVER_AMBER");
    add_joker(&mut amber, "j_cavendish");
    add_joker(&mut amber, "j_joker");
    amber
        .apply_setup_op(&json!({"op": "force_boss", "key": "bl_final_acorn"}))
        .expect("force amber acorn");
    amber.step(&Action::SelectBlind).expect("select blind");
    assert!(
        amber
            .gs
            .areas
            .jokers()
            .iter()
            .all(|c| c.facing == Facing::Back)
    );
    let sol = solve_combat(&amber).expect("combat");
    assert!(sol.joker_swaps.is_empty());
    let opt = optimize_hand_order(&amber, &sol.play_indices).expect("order");
    assert!(opt.joker_swaps.is_empty());
    let phys = compute_physics_hint(&amber);
    assert!(phys.joker_drop_delta_score.iter().all(|&v| v == 0.0));
    assert!(phys.joker_drop_delta_chips.iter().all(|&v| v == 0.0));
    assert!(phys.joker_drop_delta_mult.iter().all(|&v| v == 0.0));

    // Perturbing hidden joker identities must not change solver outputs.
    let sol_a = solve_combat(&amber).expect("amber a");
    let mut amber_b = amber.clone();
    amber_b.gs.areas.jokers_mut().for_each(|c| {
        c.center = center_by_key("j_greedy_joker").expect("joker");
    });
    let sol_b = solve_combat(&amber_b).expect("amber b");
    assert_eq!(sol_a.expected_score, sol_b.expected_score);
    assert_eq!(sol_a.play_indices, sol_b.play_indices);
    assert_eq!(sol_a.joker_swaps, sol_b.joker_swaps);
}

#[test]
fn p1_3_flint_proxy_matches_actual_hand_score_ratio() {
    for (deck, seed) in [("b_red", "REG_FLINT_RED"), ("b_plasma", "REG_FLINT_PLASMA")] {
        let mut game = new_game(deck, 1, seed);
        add_joker(&mut game, "j_joker");
        add_joker(&mut game, "j_greedy_joker");
        game.apply_setup_op(&json!({"op": "force_boss", "key": "bl_flint"}))
            .expect("force flint");
        game.step(&Action::SelectBlind).expect("select blind");
        let snap = extract_snapshot(&game);
        let impact = estimate_boss_impact(&snap);
        let under_boss = solve_combat(&game).expect("boss solve");
        let mut unrestricted = game.clone();
        unrestricted
            .debug_set_blind_disabled(true)
            .expect("disable");
        let base = solve_combat(&unrestricted).expect("base solve");
        let actual_ratio = under_boss.expected_score / base.expected_score;
        // Regression (P1-3): the old post-aggregate halving produced ~0.249/0.250;
        // halving base hand chips/mult before card + joker contributions and using the
        // held hand category tracks the actual engine ratio (~0.66-0.70).
        assert!(
            impact.boss_score_ratio > 0.55 && impact.boss_score_ratio < 0.85,
            "{deck}: flint proxy {} (actual hand ratio {})",
            impact.boss_score_ratio,
            actual_ratio
        );
        assert!(
            (impact.boss_score_ratio - actual_ratio).abs() < 0.15,
            "{deck}: flint proxy {} vs actual {}",
            impact.boss_score_ratio,
            actual_ratio
        );
        assert!(actual_ratio > 0.5);
    }
}

#[test]
fn p1_4_crimson_heart_active_proxy_uses_known_debuff_once() {
    let mut game = new_game("b_red", 1, "REG_CRIMSON");
    add_joker(&mut game, "j_joker");
    add_joker(&mut game, "j_joker");
    game.apply_setup_op(&json!({"op": "force_boss", "key": "bl_final_heart"}))
        .expect("force crimson");
    game.step(&Action::SelectBlind).expect("select blind");
    assert!(game.gs.areas.jokers().iter().any(|c| c.debuff));
    let snap = extract_snapshot(&game);
    let impact = estimate_boss_impact(&snap);
    let boss_sol = solve_combat(&game).expect("boss solve");
    let mut unrestricted = game.clone();
    unrestricted
        .debug_set_blind_disabled(true)
        .expect("disable");
    unrestricted
        .gs
        .areas
        .jokers_mut()
        .for_each(|c| c.debuff = false);
    let base_sol = solve_combat(&unrestricted).expect("base solve");
    let actual_ratio = boss_sol.expected_score / base_sol.expected_score;
    assert!(
        actual_ratio > 0.3 && actual_ratio < 0.9,
        "actual {actual_ratio}"
    );
    // Regression (P1-4): old denominator dropped the already-debuffed joker and the
    // expectation double-reduced the rest, yielding 1.0; the fixed proxy reflects the
    // known active debuff (< 1.0).
    assert!(
        impact.boss_score_ratio < 0.9 && impact.boss_score_ratio > 0.5,
        "crimson proxy {} (actual {})",
        impact.boss_score_ratio,
        actual_ratio
    );
}

#[test]
fn p1_5_available_hands_reflects_snapshot_and_burglar_copies() {
    let mut base = fixture_snapshot();
    base.blind = None;
    base.blind_chips = 0.0;
    base.jokers.clear();
    base.hands_left = 4;
    base.upcoming_boss_key = Some("bl_needle".to_string().into());
    let needle_base = estimate_boss_impact(&base);

    let mut with_burglar = base.clone();
    with_burglar.jokers = vec![joker(0, "j_burglar")];
    let burglar = estimate_boss_impact(&with_burglar);
    assert!(
        (burglar.boss_expected_hands_ratio - needle_base.boss_expected_hands_ratio / 4.0).abs()
            < 1e-9,
        "Needle + Burglar must use 4 hands"
    );

    // Blueprint left of Burglar copies it (+6 extra): 7 hands.
    let mut bp_left = base.clone();
    bp_left.jokers = vec![joker(0, "j_blueprint"), joker(1, "j_burglar")];
    let bp_left_impact = estimate_boss_impact(&bp_left);
    assert!(
        (bp_left_impact.boss_expected_hands_ratio - needle_base.boss_expected_hands_ratio / 7.0)
            .abs()
            < 1e-9
    );

    // Blueprint right of Burglar copies nothing: 4 hands.
    let mut bp_right = base.clone();
    bp_right.jokers = vec![joker(0, "j_burglar"), joker(1, "j_blueprint")];
    let bp_right_impact = estimate_boss_impact(&bp_right);
    assert!(
        (bp_right_impact.boss_expected_hands_ratio - needle_base.boss_expected_hands_ratio / 4.0)
            .abs()
            < 1e-9
    );

    // Black Deck upcoming non-Needle boss: use snapshot hands_left=3 (not max(4)).
    let mut black3 = base.clone();
    black3.upcoming_boss_key = Some("bl_wall".to_string().into());
    black3.hands_left = 3;
    let black4 = StateSnapshot {
        hands_left: 4,
        ..black3.clone()
    };
    let r3 = estimate_boss_impact(&black3).boss_expected_hands_ratio;
    let r4 = estimate_boss_impact(&black4).boss_expected_hands_ratio;
    assert!((r3 - r4 * 4.0 / 3.0).abs() < 1e-9, "r3={r3} r4={r4}");
}

#[test]
fn p1_6_discard_ev_handles_more_than_four_rank_copies_and_five_of_a_kind() {
    let mut snap = fixture_snapshot();
    snap.phase = PhaseKind::SelectingHand;
    snap.blind_chips = 10_000.0;
    snap.chips = 0.0;
    snap.discards_left = 1;
    snap.hands_left = 4;
    snap.deck_remaining = 9;
    snap.deck_total = 52;
    snap.deck_summary.remaining_rank_counts = [8, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0];
    snap.deck_summary.remaining_suit_counts = [3, 2, 2, 2];
    snap.deck_summary.full_deck_rank_counts = [12, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 0];
    snap.hand = vec![
        card(0, "2", "Hearts", 2.0),
        card(1, "3", "Hearts", 3.0),
        card(2, "4", "Hearts", 4.0),
        card(3, "5", "Hearts", 5.0),
        card(4, "6", "Hearts", 6.0),
    ];
    snap.poker_hands = standard_poker_hands();
    snap.blind = Some(BlindView {
        key: Some("bl_small".to_string().into()),
        name: "Small Blind".to_string().into(),
        slot: None,
        chips_required: 10_000.0,
        is_boss: false,
        disabled: false,
        ..Default::default()
    });
    let picks = [1usize, 2, 3, 4];
    let (ev, prob) = estimate_discard_features(&DiscardFeatureInput {
        snapshot: &snap,
        expected_score: 20.0,
        current_hand_type: "Pair",
        discard_picks: &picks,
    });
    let expected = (70.0 * 120.0 * 12.0 + 56.0 * 60.0 * 7.0) / 126.0;
    assert!((ev - expected).abs() < 1e-6, "ev={ev} expected={expected}");
    assert!((prob - 1.0).abs() < 1e-9, "prob={prob}");
}

#[test]
fn p1_8_physics_cache_invalidates_on_hermit_dollar_change() {
    let mut game = new_game("b_red", 1, "REG_PHYS_CACHE");
    add_joker(&mut game, "j_bull");
    add_consumable(&mut game, "c_hermit");
    game.step(&Action::SelectBlind).expect("select blind");
    let mut cache = PhysicsProbeCache::default();
    let _h0 = compute_physics_hint_cached(&game, &mut cache);
    game.step(&Action::UseConsumable {
        index: 0,
        targets: None,
    })
    .expect("use hermit");
    let cached = compute_physics_hint_cached(&game, &mut cache);
    let fresh = compute_physics_hint(&game);
    let diff = max_physics_diff(&cached, &fresh);
    assert!(diff < 1e-12, "stale physics cache diff={diff}");
}

#[test]
fn p2_13_fallback_respects_eye_and_mouth_restrictions() {
    let base = fixture_snapshot();
    let unconstrained = solve_from_snapshot(&base).expect("base fallback");
    let forbidden = unconstrained.hand_type.clone();
    let forbidden_idx = balatro_core::token_encoder::POKER_HAND_NAMES
        .iter()
        .position(|n| *n == forbidden)
        .expect("hand type index");

    let mut eye = base.clone();
    eye.blind = Some(BlindView {
        key: Some("bl_eye".to_string().into()),
        name: "The Eye".to_string().into(),
        slot: Some("Boss".to_string().into()),
        chips_required: 1000.0,
        is_boss: true,
        disabled: false,
        eye_hands: vec![forbidden.clone().into()],
        ..Default::default()
    });
    eye.round_played_hands = vec![false; 12];
    eye.round_played_hands[forbidden_idx] = true;
    if let Some(sol) = solve_from_snapshot(&eye) {
        assert_ne!(sol.hand_type, forbidden);
    }

    let mut eye_all = eye.clone();
    eye_all.blind.as_mut().unwrap().eye_hands.clear();
    eye_all.round_played_hands = vec![true; 12];
    assert!(
        solve_from_snapshot(&eye_all).is_none(),
        "all Eye hand types forbidden must not return a forbidden hand"
    );

    let mut mouth = base.clone();
    mouth.blind = Some(BlindView {
        key: Some("bl_mouth".to_string().into()),
        name: "The Mouth".to_string().into(),
        slot: Some("Boss".to_string().into()),
        chips_required: 1000.0,
        is_boss: true,
        disabled: false,
        mouth_hand: Some("Flush Five".to_string().into()),
        ..Default::default()
    });
    mouth.round_played_hands = vec![false; 12];
    assert!(
        solve_from_snapshot(&mouth).is_none(),
        "Mouth locked hand with no matching subset must return None"
    );
}

#[test]
fn p2_16_mouth_discard_does_not_apply_strategy_weights() {
    let mut snap = fixture_snapshot();
    snap.phase = PhaseKind::SelectingHand;
    snap.discards_left = 2;
    snap.hand = vec![
        card(0, "2", "Hearts", 2.0),
        card(1, "2", "Diamonds", 2.0),
        card(2, "3", "Clubs", 3.0),
        card(3, "7", "Spades", 7.0),
        card(4, "9", "Hearts", 9.0),
    ];
    snap.poker_hands = standard_poker_hands();
    snap.round_played_hands = vec![false; 12];
    snap.only_blind_unlocked();
    let picks = [2usize, 3];
    let neutral = StateSnapshot {
        blind: None,
        ..snap.clone()
    };
    let (ev_neutral, prob_neutral) = estimate_discard_features(&DiscardFeatureInput {
        snapshot: &neutral,
        expected_score: 20.0,
        current_hand_type: "Pair",
        discard_picks: &picks,
    });
    let (ev_mouth, prob_mouth) = estimate_discard_features(&DiscardFeatureInput {
        snapshot: &snap,
        expected_score: 20.0,
        current_hand_type: "Pair",
        discard_picks: &picks,
    });
    assert!((ev_mouth - ev_neutral).abs() < 1e-12);
    assert!((prob_mouth - prob_neutral).abs() < 1e-12);
}

trait TestSnapshotExt {
    fn only_blind_unlocked(&mut self);
}

impl TestSnapshotExt for StateSnapshot {
    fn only_blind_unlocked(&mut self) {
        self.blind = Some(BlindView {
            key: Some("bl_mouth".to_string().into()),
            name: "The Mouth".to_string().into(),
            slot: Some("Boss".to_string().into()),
            chips_required: 1000.0,
            is_boss: true,
            disabled: false,
            ..Default::default()
        });
    }
}
