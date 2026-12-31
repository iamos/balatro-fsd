//! CPU-only microbenchmark for the `Game::step` -> `Game::step_in_place` hot-path clone removal.
//! Run with:
//! `cargo test -p balatro-infer --release --test step_clone_perf_bench -- --ignored --nocapture`

use std::time::Instant;

use jackdaw_core::action::Action;
use jackdaw_core::game::Game;
use jackdaw_core::run::RunSpec;
use jackdaw_data::centers;

fn selecting_hand_game() -> Game {
    let mut game = Game::new_run(&RunSpec {
        back: centers::B_RED,
        stake: 8,
        seed: "STEP_CLONE_BENCH".to_string(),
        challenge: None,
    })
    .expect("new run");
    game.step_in_place(&Action::SelectBlind)
        .expect("select blind");
    game
}

#[test]
#[ignore]
fn game_step_clone_microbenchmark() {
    let base = selecting_hand_game();
    let action = Action::PlayHand(vec![0, 1]);
    let iterations = 20_000usize;

    // Warmup.
    for _ in 0..100 {
        let mut g = base.clone();
        g.step_in_place(&action).expect("warm in place");
    }

    // Old hot path: reset from base + Game::step (which clones the whole run internally).
    let mut g_clone_step = base.clone();
    let t = Instant::now();
    for _ in 0..iterations {
        g_clone_step.clone_from(&base);
        g_clone_step.step(&action).expect("step");
    }
    let old_us = t.elapsed().as_secs_f64() * 1e6 / iterations as f64;

    // New hot path: reset from base + step_in_place (no full-run clone inside the step).
    let mut g_in_place = base.clone();
    let t = Instant::now();
    for _ in 0..iterations {
        g_in_place.clone_from(&base);
        g_in_place.step_in_place(&action).expect("step in place");
    }
    let new_us = t.elapsed().as_secs_f64() * 1e6 / iterations as f64;

    println!(
        "BENCH game_step_vs_in_place: iterations={iterations} \
         reset_plus_step_us={old_us:.3} reset_plus_step_in_place_us={new_us:.3} \
         saved_us_per_step={:.3}",
        old_us - new_us
    );
    assert!(old_us > new_us, "step_in_place must avoid the extra clone");
}
