//! Regression tests for the 15-deck edge-case audit P0/P1/P2 fixes in `balatro-core`.

use balatro_core::action_map::{ActionPolicy, resolve_pointer_action};
use balatro_core::encoder::encode_macro_mask;
use balatro_core::extract::{extract_action_mask, extract_snapshot};
use balatro_core::pointer::{POINTER_ACT_USE_CONSUMABLE, extract_pointer_mask};
use balatro_core::schema::{ActionMask, PhaseKind, StateSnapshot, TargetedActionChoice};
use balatro_core::token_encoder::{TokenVersion, encode_entity_tokens_for};
use jackdaw_core::action::Action;
use jackdaw_core::card::Facing;
use jackdaw_core::debug::{AddKey, AddSpec};
use jackdaw_core::game::Game;
use jackdaw_core::run::RunSpec;
use jackdaw_data::{card_by_key, center_by_key};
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

fn add_playing(game: &mut Game, key: &str) -> u32 {
    let front = card_by_key(key).expect("card front");
    let spec = AddSpec::new(AddKey::Playing(front));
    game.debug_add(&spec).expect("add playing card")
}

fn fixture_snapshot_and_mask() -> (StateSnapshot, ActionMask) {
    let raw = include_str!("../../../tests/fixtures/selecting_hand.json");
    let value: serde_json::Value = serde_json::from_str(raw).expect("fixture json");
    let snap: StateSnapshot = serde_json::from_value(value["snapshot"].clone()).expect("snapshot");
    let mask: ActionMask = serde_json::from_value(value["mask"].clone()).expect("mask");
    (snap, mask)
}

struct DummyPolicy;

impl ActionPolicy for DummyPolicy {
    fn play_indices(
        &self,
        _snapshot: &StateSnapshot,
        _mask: &ActionMask,
        _phase: jackdaw_core::state::Phase,
    ) -> Vec<usize> {
        vec![0]
    }

    fn discard_picks(
        &self,
        _snapshot: &StateSnapshot,
        _mask: &ActionMask,
        _phase: jackdaw_core::state::Phase,
    ) -> Vec<usize> {
        vec![0]
    }

    fn consumable_targets(
        &self,
        _snapshot: &StateSnapshot,
        _mask: &ActionMask,
        _index: usize,
    ) -> Option<Vec<usize>> {
        None
    }

    fn pack_targets(
        &self,
        _snapshot: &StateSnapshot,
        _mask: &ActionMask,
        _index: usize,
    ) -> Option<Vec<usize>> {
        None
    }
}

#[test]
fn p0_face_down_house_hides_hand_identity_in_snapshot_and_tokens() {
    let mut game = new_game("b_red", 1, "REG_FACE_HOUSE");
    game.apply_setup_op(&json!({"op": "force_boss", "key": "bl_house"}))
        .expect("force house");
    game.step(&Action::SelectBlind).expect("select blind");
    assert!(!game.gs.areas.hand().is_empty());
    assert!(
        game.gs
            .areas
            .hand()
            .iter()
            .all(|c| c.facing == Facing::Back && c.wheel_flipped)
    );

    let snap = extract_snapshot(&game);
    assert!(snap.hand.iter().all(|c| c.rank.is_none()
        && c.suit.is_none()
        && c.enhancement.is_none()
        && c.edition.is_none()
        && c.seal.is_none()
        && c.base_chips == 0.0));
    for version in [TokenVersion::V8Physics, TokenVersion::V9AllDeck] {
        let tokens = encode_entity_tokens_for(version, &snap, None, None, None);
        for slot in 0..snap.hand.len() {
            // v8 hand group starts at slot 0, dim 8; rank feature is index 0, suit flags 1..4.
            let base = slot * 8;
            assert!(tokens.group_feats[base..base + 5].iter().all(|&v| v == 0.0));
            let cat_base = slot * 7;
            assert_eq!(tokens.cat_ids[cat_base + 2], 0, "rank cat id masked");
            assert_eq!(tokens.cat_ids[cat_base + 3], 0, "suit cat id masked");
        }
    }
}

#[test]
fn p0_face_down_house_hidden_identity_perturbation_is_invariant() {
    let mut game = new_game("b_red", 1, "REG_FACE_HOUSE_PERTURB");
    game.apply_setup_op(&json!({"op": "force_boss", "key": "bl_house"}))
        .expect("force house");
    game.step(&Action::SelectBlind).expect("select blind");

    let snap_a = extract_snapshot(&game);
    let tokens_a = encode_entity_tokens_for(TokenVersion::V9AllDeck, &snap_a, None, None, None);

    // Swap hidden card identities; public snapshot/tokens must not change.
    let mut game_b = game.clone();
    let mut idents = Vec::new();
    game_b.gs.areas.hand_mut().for_each(|c| {
        idents.push((c.center, c.base, c.edition, c.seal, c.ability.bonus));
    });
    if idents.len() >= 2 {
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
    }
    let snap_b = extract_snapshot(&game_b);
    let tokens_b = encode_entity_tokens_for(TokenVersion::V9AllDeck, &snap_b, None, None, None);
    assert_eq!(
        serde_json::to_vec(&snap_a).expect("json a"),
        serde_json::to_vec(&snap_b).expect("json b")
    );
    assert_eq!(tokens_a.global, tokens_b.global);
    assert_eq!(tokens_a.group_feats, tokens_b.group_feats);
    assert_eq!(tokens_a.cat_ids, tokens_b.cat_ids);
}

#[test]
fn p0_face_down_amber_acorn_jokers_mask_and_disable_hidden_reorder() {
    let mut game = new_game("b_red", 1, "REG_FACE_AMBER");
    add_joker(&mut game, "j_cavendish");
    add_joker(&mut game, "j_joker");
    game.apply_setup_op(&json!({"op": "force_boss", "key": "bl_final_acorn"}))
        .expect("force amber acorn");
    game.step(&Action::SelectBlind).expect("select blind");
    assert!(
        game.gs
            .areas
            .jokers()
            .iter()
            .all(|c| c.facing == Facing::Back)
    );
    let snap = extract_snapshot(&game);
    assert_eq!(snap.jokers.len(), 2);
    for j in &snap.jokers {
        assert_eq!(j.key, "hidden");
        assert_eq!(j.name, "Hidden Joker");
        assert_eq!(j.chips_val, 0.0);
        assert_eq!(j.mult_val, 0.0);
        assert_eq!(j.x_mult_val, 1.0);
        assert_eq!(j.sell_cost, 0);
    }
    let tokens = encode_entity_tokens_for(TokenVersion::V9AllDeck, &snap, None, None, None);
    // Jokers group starts after hand group (16 * 8 = 128), dim 15 in v8/v9.
    for slot in 0..2 {
        let base = 128 + slot * 15;
        assert!(
            tokens.group_feats[base..base + 15]
                .iter()
                .all(|&v| v == 0.0)
        );
        let cat_base = (16 + slot) * 7;
        assert_eq!(tokens.cat_ids[cat_base], 0, "hidden joker item id masked");
    }
}

#[test]
fn p0_2_stone_card_snapshot_and_token_mask_underlying_base() {
    let mut game = new_game("b_red", 1, "REG_STONE");
    game.step(&Action::SelectBlind).expect("select blind");
    let front = card_by_key("S_A").expect("S_A");
    let stone = center_by_key("m_stone").expect("m_stone");
    let mut spec = AddSpec::new(AddKey::Playing(front));
    spec.enhancement = Some(stone);
    game.debug_add(&spec).expect("add stone");
    let snap = extract_snapshot(&game);
    let stone_card = snap.hand.last().expect("stone hand card");
    assert_eq!(stone_card.rank, None);
    assert_eq!(stone_card.suit, None);
    assert_eq!(stone_card.enhancement.as_deref(), Some("m_stone"));
    assert_eq!(stone_card.base_chips, 50.0);

    let tokens = encode_entity_tokens_for(TokenVersion::V9AllDeck, &snap, None, None, None);
    let slot = snap.hand.len() - 1;
    let feats = &tokens.group_feats[slot * 8..slot * 8 + 8];
    assert_eq!(feats[0], 0.0, "stone rank feature masked");
    assert!(feats[1..5].iter().all(|&v| v == 0.0));
    assert!((feats[5] - 1.0).abs() < 1e-6, "stone base_chips 50 -> 1.0");
    let cats = &tokens.cat_ids[slot * 7..slot * 7 + 7];
    assert_eq!(cats[2], 0, "stone rank cat masked");
    assert_eq!(cats[3], 0, "stone suit cat masked");
    assert_eq!(cats[5], 6, "stone enhancement id preserved");
}

#[test]
fn p1_1_macro_mask_phase_gate_keeps_legal_sell_and_use() {
    let (mut snap, mut mask) = fixture_snapshot_and_mask();
    snap.phase = PhaseKind::BlindSelect;
    mask.phase = PhaseKind::BlindSelect;
    mask.can_select_blind = true;
    mask.sellable_joker_indices = vec![0];
    mask.sellable_consumable_indices = vec![0];
    mask.usable_consumable_choices = vec![TargetedActionChoice {
        index: 0,
        targets: None,
    }];
    let amask = encode_macro_mask(&snap, &mask, None, 36);
    assert!(amask[26], "joker sell must not be hidden in BlindSelect");
    assert!(
        amask[31],
        "consumable use must not be hidden in BlindSelect"
    );
    assert!(
        amask[34],
        "consumable sell must not be hidden in BlindSelect"
    );
}

#[test]
fn p1_2_pointer_forces_cerulean_bell_target_and_rejects_omission() {
    let mut game = new_game("b_red", 1, "REG_PTR_FORCED");
    game.apply_setup_op(&json!({"op": "force_boss", "key": "bl_final_bell"}))
        .expect("force cerulean bell");
    game.step(&Action::SelectBlind).expect("select blind");
    add_consumable(&mut game, "c_strength");

    let snap = extract_snapshot(&game);
    let mask = extract_action_mask(&game);
    let pointer_mask = extract_pointer_mask(&game);
    let hand_len = snap.hand.len();
    let forced_pos = snap
        .hand
        .iter()
        .position(|c| c.forced_selection)
        .expect("forced card");
    let forced_bit = 1u32 << forced_pos;
    let mut nonforced = 0u32;
    let mut picked = 0usize;
    for i in 0..hand_len {
        if i != forced_pos && picked < 2 {
            nonforced |= 1u32 << i;
            picked += 1;
        }
    }
    assert_eq!(pointer_mask.card_max[0], 2);
    assert_eq!(pointer_mask.card_forced_mask[0], forced_bit);

    let mut rerolls = 0usize;
    let err = resolve_pointer_action(
        POINTER_ACT_USE_CONSUMABLE,
        27,
        0,
        nonforced,
        game.gs.phase,
        &snap,
        &mask,
        &pointer_mask,
        &DummyPolicy,
        &mut rerolls,
    );
    assert!(
        err.is_err(),
        "forced card omitted from target mask must be rejected"
    );

    let escape = (1u32 << hand_len) | forced_bit;
    let err = resolve_pointer_action(
        POINTER_ACT_USE_CONSUMABLE,
        27,
        0,
        escape,
        game.gs.phase,
        &snap,
        &mask,
        &pointer_mask,
        &DummyPolicy,
        &mut rerolls,
    );
    assert!(err.is_err(), "out-of-bounds target bit must be rejected");

    let other_bit = 1u32 << (0..hand_len).find(|&i| i != forced_pos).expect("other");
    let valid = resolve_pointer_action(
        POINTER_ACT_USE_CONSUMABLE,
        27,
        0,
        forced_bit | other_bit,
        game.gs.phase,
        &snap,
        &mask,
        &pointer_mask,
        &DummyPolicy,
        &mut rerolls,
    )
    .expect("forced + one extra target is legal");
    let mut stepped = game.clone();
    stepped
        .step(&valid.action)
        .expect("resolved forced pointer action must be accepted by engine");
}

#[test]
fn p1_10_mouth_and_eye_snapshot_expose_exact_locked_history() {
    let mut game = new_game("b_red", 1, "REG_MOUTH_LOCK");
    game.apply_setup_op(&json!({"op": "force_boss", "key": "bl_mouth"}))
        .expect("force mouth");
    game.step(&Action::SelectBlind).expect("select blind");
    for key in ["H_2", "H_4", "H_7", "H_9", "H_J"] {
        add_playing(&mut game, key);
    }
    if let Some(blind) = game.gs.blind.as_mut() {
        blind.chips = 1e12;
    }
    game.step(&Action::PlayHand(vec![0])).expect("high card");
    let snap1 = extract_snapshot(&game);
    let blind1 = snap1.blind.as_ref().expect("blind");
    assert_eq!(blind1.mouth_hand.as_deref(), Some("High Card"));
    let played1: Vec<usize> = snap1
        .round_played_hands
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| p.then_some(i))
        .collect();
    assert_eq!(played1, vec![11], "only locked High Card is exposed");

    let hearts: Vec<usize> = snap1
        .hand
        .iter()
        .enumerate()
        .filter(|(_, c)| c.suit.as_deref() == Some("Hearts"))
        .map(|(i, _)| i)
        .take(5)
        .collect();
    assert_eq!(hearts.len(), 5);
    game.step(&Action::PlayHand(hearts))
        .expect("flush (debuffed)");
    let snap2 = extract_snapshot(&game);
    let blind2 = snap2.blind.as_ref().expect("blind");
    assert_eq!(blind2.mouth_hand.as_deref(), Some("High Card"));
    let played2: Vec<usize> = snap2
        .round_played_hands
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| p.then_some(i))
        .collect();
    assert_eq!(
        played2,
        vec![11],
        "disallowed Flush must not replace Mouth locked hand"
    );

    // Eye: public list and round_played_hands reflect actually played hand types.
    let mut eye_game = new_game("b_red", 1, "REG_EYE_SNAP");
    eye_game
        .apply_setup_op(&json!({"op": "force_boss", "key": "bl_eye"}))
        .expect("force eye");
    eye_game.step(&Action::SelectBlind).expect("select blind");
    if let Some(blind) = eye_game.gs.blind.as_mut() {
        blind.chips = 1e12;
    }
    eye_game
        .step(&Action::PlayHand(vec![0]))
        .expect("high card");
    let eye_snap = extract_snapshot(&eye_game);
    let eye_blind = eye_snap.blind.as_ref().expect("eye blind");
    assert!(eye_blind.eye_hands.iter().any(|h| h == "High Card"));
    let eye_played: Vec<usize> = eye_snap
        .round_played_hands
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| p.then_some(i))
        .collect();
    assert_eq!(eye_played, vec![11]);
}

#[test]
fn p2_14_v9_rule_scalars_are_clamped_finite() {
    let (mut snap, _mask) = fixture_snapshot_and_mask();
    snap.back = "b_plasma".to_string().into();
    snap.ante_scaling = 1e308;
    snap.money_per_hand = 100;
    snap.money_per_discard = 100;
    let tokens = encode_entity_tokens_for(TokenVersion::V9AllDeck, &snap, None, None, None);
    assert!(
        tokens.global_active().iter().all(|v| v.is_finite()),
        "v9 global tokens must never contain Inf/NaN"
    );
    assert_eq!(tokens.global_active()[190 + 16], 4.0);
    assert_eq!(tokens.global_active()[190 + 17], 2.0);
    assert_eq!(tokens.global_active()[190 + 18], 4.0);
}

#[test]
fn p2_15_interest_cap_uses_engine_f64_formula() {
    let (mut snap, _mask) = fixture_snapshot_and_mask();
    snap.no_interest = false;
    snap.interest_amount = 1;
    snap.interest_cap = 7;
    assert!((balatro_core::rules::interest_for_dollars(&snap, 10) - 1.4).abs() < 1e-12);
    assert!((balatro_core::rules::interest_for_dollars(&snap, 5) - 1.0).abs() < 1e-12);
    assert_eq!(balatro_core::rules::interest_for_dollars(&snap, 0), 0.0);
}
