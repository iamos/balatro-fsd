//! CPU-only microbenchmark for `from_player_view` public restore cost (Phase 0).
//! Run with: `cargo test -p balatro-core --release --test public_reseed_bench -- --ignored --nocapture`

use std::time::Instant;

use balatro_core::public_reseed::{
    DEFAULT_VIEW_KEY, PublicSnapshot, restore_game_from_public_view,
};
use jackdaw_core::action::Action;
use jackdaw_core::debug::{AddKey, AddSpec, SetField};
use jackdaw_core::game::Game;
use jackdaw_core::rebuild::from_player_view;
use jackdaw_core::run::RunSpec;
use jackdaw_data::{card_by_key, center_by_key, centers};

fn new_game(seed: &str) -> Game {
    Game::new_run(&RunSpec {
        back: centers::B_RED,
        stake: 8,
        seed: seed.to_owned(),
        challenge: None,
    })
    .expect("new run")
}

fn add_joker(game: &mut Game, key: &str) {
    let spec = AddSpec::new(AddKey::Joker(center_by_key(key).expect("joker center")));
    game.debug_add(&spec).expect("add joker");
}

fn add_consumable(game: &mut Game, key: &str) {
    let spec = AddSpec::new(AddKey::Consumable(
        center_by_key(key).expect("consumable center"),
    ));
    game.debug_add(&spec).expect("add consumable");
}

fn enter_shop(game: &mut Game) {
    game.step(&Action::SelectBlind).expect("select blind");
    game.debug_set(SetField::Chips(1_000_000.0));
    game.step(&Action::PlayHand(vec![0])).expect("score hand");
    if game.gs.phase.name() == "round_eval" {
        game.step(&Action::CashOut).expect("cash out");
    }
    assert_eq!(game.gs.phase.name(), "shop", "expected shop phase");
}

fn bench_state(label: &str, game: &Game, iterations: usize) {
    let snapshot = PublicSnapshot::capture(game, DEFAULT_VIEW_KEY);
    let view_bytes = serde_json::to_vec(snapshot.view())
        .expect("serialize view")
        .len();
    let view = snapshot.view().clone();

    // Warmup.
    for i in 0..8 {
        let seed = format!("BENCH_WARM_{label}_{i}");
        let restored = restore_game_from_public_view(&view, &seed).expect("warm restore");
        assert!(snapshot.matches_game(&restored, DEFAULT_VIEW_KEY));
    }

    let t_restore = Instant::now();
    for i in 0..iterations {
        let seed = format!("BENCH_RESTORE_{label}_{i}");
        let restored: Game = snapshot.restore(&seed).expect("snapshot restore");
        std::hint::black_box(&restored);
    }
    let restore_s = t_restore.elapsed().as_secs_f64();

    let t_raw = Instant::now();
    for i in 0..iterations {
        let seed = format!("BENCH_RAW_{label}_{i}");
        let restored = from_player_view(&view, None, Some(&seed))
            .expect("raw from_player_view")
            .game;
        std::hint::black_box(&restored);
    }
    let raw_s = t_raw.elapsed().as_secs_f64();

    let t_seed_string = Instant::now();
    for i in 0..iterations {
        let seed = format!("BENCH_RESTORE_{label}_{i}");
        std::hint::black_box(&seed);
    }
    let seed_string_s = t_seed_string.elapsed().as_secs_f64();

    println!(
        "BENCH {label}: view_bytes={view_bytes} iterations={iterations} \
         snapshot_restore_ms_per_call={:.3} from_player_view_ms_per_call={:.3} \
         seed_format_ms_per_call={:.4}",
        restore_s * 1000.0 / iterations as f64,
        raw_s * 1000.0 / iterations as f64,
        seed_string_s * 1000.0 / iterations as f64,
    );
}

#[test]
#[ignore]
fn public_restore_microbenchmark() {
    // Representative early-Ante selecting-hand state with jokers/consumables.
    let mut hand = new_game("BENCH_HAND_SEED");
    hand.step(&Action::SelectBlind).expect("select blind");
    add_joker(&mut hand, "j_joker");
    add_joker(&mut hand, "j_half");
    add_joker(&mut hand, "j_wee");
    add_consumable(&mut hand, "c_fool");
    let playing = AddSpec::new(AddKey::Playing(card_by_key("S_A").expect("card")));
    hand.debug_add(&playing).expect("add playing card");
    hand.debug_set(SetField::Money(23.0));
    hand.debug_set(SetField::Ante(2.0));
    hand.debug_set(SetField::Round(3.0));

    // Representative early-Ante shop state.
    let mut shop = new_game("BENCH_SHOP_SEED");
    enter_shop(&mut shop);
    add_joker(&mut shop, "j_greedy_joker");
    add_consumable(&mut shop, "c_pluto");
    shop.debug_set(SetField::Money(31.0));
    shop.debug_set(SetField::Ante(3.0));
    shop.debug_set(SetField::Round(6.0));

    // Warmup whole code paths (also first-time data lazy init) before timing.
    let warm = PublicSnapshot::capture(&hand, DEFAULT_VIEW_KEY);
    let _ = warm.restore("BENCH_GLOBAL_WARM").expect("global warm");

    let iterations = 200usize;
    bench_state("selecting_hand", &hand, iterations);
    bench_state("shop", &shop, iterations);
}
