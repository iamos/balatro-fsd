//! CPU-only microbenchmark for cached PlayerView JSON restore reuse.
//! Run with:
//! `cargo test -p balatro-infer --release --test live_frame_perf_bench -- --ignored --nocapture`

use std::time::Instant;

use balatro_core::public_reseed::{DEFAULT_VIEW_KEY, public_player_view};
use balatro_infer::live_frame::{
    build_play_subsets_from_player_view_json, build_play_subsets_from_player_view_value,
    encode_live_frame_from_player_view_json, encode_live_frame_from_player_view_value,
    score_hand_subset_from_player_view_json_opt, score_hand_subset_from_player_view_value_opt,
};
use jackdaw_core::action::Action;
use jackdaw_core::game::Game;
use jackdaw_core::run::RunSpec;
use jackdaw_data::centers;

fn selecting_hand_view_json() -> (serde_json::Value, String) {
    let mut game = Game::new_run(&RunSpec {
        back: centers::B_RED,
        stake: 8,
        seed: "LF_BENCH_SEED".to_string(),
        challenge: None,
    })
    .expect("new run");
    game.step_in_place(&Action::SelectBlind)
        .expect("select blind");
    let view = public_player_view(&game, DEFAULT_VIEW_KEY);
    let json = serde_json::to_string(&view).expect("serialize view");
    (view, json)
}

#[test]
#[ignore]
fn player_view_restore_reuse_microbenchmark() {
    let (view, view_json) = selecting_hand_view_json();

    // Warm thread-local scratch + game cache.
    let _ = encode_live_frame_from_player_view_json(&view_json, "v11_zero_drop_p2", false, true)
        .expect("warm encode");
    let _ =
        score_hand_subset_from_player_view_json_opt(&view_json, &[0, 1], true).expect("warm score");

    let iterations = 60usize;
    let t = Instant::now();
    for _ in 0..iterations {
        let out =
            encode_live_frame_from_player_view_json(&view_json, "v11_zero_drop_p2", false, true)
                .expect("cached encode");
        std::hint::black_box(&out);
    }
    let cached_encode_ms = t.elapsed().as_secs_f64() * 1000.0 / iterations as f64;

    let t = Instant::now();
    for _ in 0..iterations {
        let out = serde_json::to_string(
            &encode_live_frame_from_player_view_value(&view, "v11_zero_drop_p2", false, true)
                .expect("value encode"),
        )
        .expect("serialize encode");
        std::hint::black_box(&out);
    }
    let uncached_encode_ms = t.elapsed().as_secs_f64() * 1000.0 / iterations as f64;

    let score_iters = 200usize;
    let t = Instant::now();
    for _ in 0..score_iters {
        let out = score_hand_subset_from_player_view_json_opt(&view_json, &[0, 1], true)
            .expect("cached score");
        std::hint::black_box(&out);
    }
    let cached_score_ms = t.elapsed().as_secs_f64() * 1000.0 / score_iters as f64;

    let t = Instant::now();
    for _ in 0..score_iters {
        let out = score_hand_subset_from_player_view_value_opt(&view, &[0, 1], true)
            .expect("value score");
        std::hint::black_box(&out);
    }
    let uncached_score_ms = t.elapsed().as_secs_f64() * 1000.0 / score_iters as f64;

    let subset_iters = 40usize;
    let t = Instant::now();
    for _ in 0..subset_iters {
        let out =
            build_play_subsets_from_player_view_json(&view_json, false).expect("cached subsets");
        std::hint::black_box(&out);
    }
    let cached_subsets_ms = t.elapsed().as_secs_f64() * 1000.0 / subset_iters as f64;

    let t = Instant::now();
    for _ in 0..subset_iters {
        let out = build_play_subsets_from_player_view_value(&view, false).expect("value subsets");
        std::hint::black_box(&out);
    }
    let uncached_subsets_ms = t.elapsed().as_secs_f64() * 1000.0 / subset_iters as f64;

    println!(
        "BENCH live_frame encode: cached_ms_per_call={cached_encode_ms:.4} \
         uncached_value_ms_per_call={uncached_encode_ms:.4}"
    );
    println!(
        "BENCH live_frame score(strip_jokers): cached_ms_per_call={cached_score_ms:.4} \
         uncached_value_ms_per_call={uncached_score_ms:.4}"
    );
    println!(
        "BENCH live_frame build_subsets: cached_ms_per_call={cached_subsets_ms:.4} \
         uncached_value_ms_per_call={uncached_subsets_ms:.4}"
    );
}
