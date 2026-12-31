//! CPU-only microbenchmarks for the combat subset solver hot path.
//! Run with:
//! `cargo test -p balatro-solver --release --test combat_perf_bench -- --ignored --nocapture`

use std::time::Instant;

use balatro_solver::{PlaySubsets, SolverScratch, solve_combat_with_subsets_opt};
use jackdaw_core::action::Action;
use jackdaw_core::debug::{AddKey, AddSpec};
use jackdaw_core::game::Game;
use jackdaw_core::run::RunSpec;
use jackdaw_data::{card_by_key, center_by_key, centers};

fn add_joker(game: &mut Game, key: &str) {
    let spec = AddSpec::new(AddKey::Joker(center_by_key(key).expect("joker center")));
    game.debug_add(&spec).expect("add joker");
}

fn add_hand_card(game: &mut Game, key: &str) {
    let spec = AddSpec::new(AddKey::Playing(card_by_key(key).expect("card")));
    game.debug_add(&spec).expect("add playing card");
}

fn selecting_hand_game(seed: &str, extra_hand_cards: usize) -> Game {
    let mut game = Game::new_run(&RunSpec {
        back: centers::B_RED,
        stake: 8,
        seed: seed.to_string(),
        challenge: None,
    })
    .expect("new_run");
    game.step_in_place(&Action::SelectBlind)
        .expect("select blind");
    add_joker(&mut game, "j_joker");
    add_joker(&mut game, "j_half");
    add_joker(&mut game, "j_wee");
    add_joker(&mut game, "j_abstract");
    let extra = ["S_A", "H_K", "D_Q", "C_J", "S_10", "H_9", "D_8", "C_7"];
    for key in extra.iter().take(extra_hand_cards) {
        add_hand_card(&mut game, key);
    }
    game
}

fn bench_solve(label: &str, game: &Game, iterations: usize) {
    let mut scratch = SolverScratch::default();
    let mut subsets = PlaySubsets::default();
    for _ in 0..4 {
        let _ = solve_combat_with_subsets_opt(game, false, false, &mut scratch, &mut subsets);
    }
    let hand_len = game.gs.areas.hand().len();
    let t = Instant::now();
    let mut total_subsets = 0usize;
    for _ in 0..iterations {
        let sol = solve_combat_with_subsets_opt(game, false, false, &mut scratch, &mut subsets);
        std::hint::black_box(&sol);
        total_subsets += subsets.items.len();
    }
    let s = t.elapsed().as_secs_f64();
    println!(
        "BENCH solve {label}: hand={hand_len} iterations={iterations} \
         ms_per_solve={:.4} subsets_scored_per_solve={} ms_per_100_subsets={:.4}",
        s * 1000.0 / iterations as f64,
        total_subsets / iterations,
        s * 1000.0 * 100.0 / total_subsets.max(1) as f64,
    );
}

#[test]
#[ignore]
fn solve_subset_microbenchmark() {
    let game8 = selecting_hand_game("BENCH_COMBAT_8", 0);
    let game10 = selecting_hand_game("BENCH_COMBAT_10", 2);
    bench_solve("hand8", &game8, 120);
    bench_solve("hand10", &game10, 60);
}
