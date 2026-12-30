//! Executable Order-0 integrity & performance contract skeletons
//! (`docs/architecture/RUST_OPTIMIZATION_AND_INTEGRITY_AUDIT.md` Section 3.2).
//!
//! No production code is modified by this file. Tests referencing missing ORDER5
//! contracts use `#[should_panic(expected = "...")]` so they fail cleanly only
//! until the corresponding contract is implemented, or `#[ignore = "..."]` when
//! the target helper is not publicly visible / requires a release benchmark.

use balatro_core::encoder::{HYBRID_OBS_DIM, NUM_MACRO_ACTIONS};
use balatro_core::pointer::{
    NUM_POINTER_ACTION_TYPES, POINTER_ACT_PLAY_SUBSET, POINTER_ACT_SELECT_BLIND,
    POINTER_NUM_CARD_ENTITIES, pointer_card_entity_index,
};
use balatro_core::privileged::PRIV_DIM;
use balatro_core::token_encoder::{
    EntityTokens, TOKEN_SEQ_LEN, TokenVersion, encode_entity_tokens_into,
};
use balatro_core::{extract_snapshot, extract_snapshot_into};
use balatro_infer::eval_arena::NativeEvalArenaCore;
use balatro_infer::hybrid_env::{
    HybridVecEnvCore, PrivilegedBatchOut, RewardConfig, TOKEN_CAT_STRIDE, TokenBatchOut,
};
use balatro_infer::joker_reorder_from_snapshot;
use balatro_solver::{SUBSET_FEAT_DIM, SUBSET_MAX, estimate_boss_impact_detail};
use jackdaw_core::action::Action;
use jackdaw_core::game::Game;
use jackdaw_core::run::RunSpec;
use jackdaw_data::centers;
use serde_json::Value;
use std::time::Instant;

fn pick_first_set_bit_u32(mask: u32) -> Option<usize> {
    if mask == 0 {
        None
    } else {
        Some(mask.trailing_zeros() as usize)
    }
}

fn pick_first_set_bit_u64(mask: u64) -> Option<usize> {
    if mask == 0 {
        None
    } else {
        Some(mask.trailing_zeros() as usize)
    }
}

/// Drive a single-game `NativeEvalArenaCore` until at least one shop/pack card
/// telemetry entry is recorded (or the game finishes), returning parsed
/// `summary_json()`.
fn collect_eval_arena_card_telemetry(seed_prefix: &str, n_games: usize) -> Value {
    let mut arena = NativeEvalArenaCore::new_with_order(
        n_games,
        0,
        seed_prefix.to_string(),
        1,
        1,
        1,
        200,
        NUM_MACRO_ACTIONS,
        true,
        false,
        TokenVersion::V8Physics,
    )
    .expect("eval arena init");

    let mut action_type_mask = vec![0u32; 1];
    let mut entity_mask = vec![0u64; NUM_POINTER_ACTION_TYPES];
    let mut card_active = vec![0u8; POINTER_NUM_CARD_ENTITIES];
    let mut card_min = vec![0u8; POINTER_NUM_CARD_ENTITIES];
    let mut card_max = vec![0u8; POINTER_NUM_CARD_ENTITIES];
    let mut card_allowed = vec![0u32; POINTER_NUM_CARD_ENTITIES];
    let mut card_forced = vec![0u32; POINTER_NUM_CARD_ENTITIES];
    let mut play_mask = vec![0u32; 1];
    let mut disc_mask = vec![0u32; 1];

    for _ in 0..500 {
        if arena.is_done() {
            break;
        }
        arena
            .write_pointer_mask_batch_into(
                &mut action_type_mask,
                &mut entity_mask,
                &mut card_active,
                &mut card_min,
                &mut card_max,
                &mut card_allowed,
                &mut card_forced,
            )
            .expect("write_pointer_mask_batch_into");
        arena
            .write_solver_card_masks_into(&mut play_mask, &mut disc_mask)
            .expect("write_solver_card_masks_into");

        let at_mask = action_type_mask[0];
        let Some(action_type) = pick_first_set_bit_u32(at_mask) else {
            break;
        };
        let entity_slot = pick_first_set_bit_u64(entity_mask[action_type]).unwrap_or(0);
        let card_mask = if action_type == POINTER_ACT_PLAY_SUBSET {
            play_mask[0]
        } else {
            0
        };
        let target_mask = if let Some(c_idx) = pointer_card_entity_index(entity_slot)
            && card_active[c_idx] != 0
        {
            let need = usize::from(card_min[c_idx]);
            let mut chosen = card_forced[c_idx];
            let mut remaining = card_allowed[c_idx] & !chosen;
            while (chosen.count_ones() as usize) < need && remaining != 0 {
                let bit = remaining.trailing_zeros();
                chosen |= 1u32 << bit;
                remaining &= !(1u32 << bit);
            }
            chosen
        } else {
            0u32
        };

        arena
            .step_batch_pointer(
                &[action_type as u8],
                &[entity_slot as u8],
                &[card_mask],
                &[target_mask],
                0.0,
            )
            .expect("step_batch_pointer");
    }

    let raw = arena.summary_json();
    serde_json::from_str(&raw).expect("parse summary_json")
}

/// ORDER5 `[P0-Integrity]`: When `max_steps = 0`, `compute_obs_v4 = false`,
/// and `auto_reset = true`, `HybridEnvCore` preserves the pre-reset
/// observation on `TimeLimit.truncated` transitions.
#[test]
fn timelimit_truncated_must_preserve_pre_reset_obs_for_bootstrap() {
    let version = TokenVersion::V8Physics;
    let mut vec_env = HybridVecEnvCore::new(
        1,
        1,
        1,
        Vec::new(),
        "ORDER5_TRUNC_".to_string(),
        0,
        "pure_win",
        RewardConfig::default(),
        Vec::new(),
        NUM_MACRO_ACTIONS,
        false,
        false,
        version,
    )
    .expect("HybridVecEnvCore init");

    let mut obs_buf = vec![0.0f32; HYBRID_OBS_DIM];
    let mut mask_buf = vec![0u8; NUM_MACRO_ACTIONS];
    let mut global_buf = vec![0.0f32; version.global_dim()];
    let mut group_buf = vec![0.0f32; version.group_flat_dim()];
    let mut cat_buf = vec![0i64; TOKEN_CAT_STRIDE];
    let mut pad_buf = vec![0u8; TOKEN_SEQ_LEN];
    let mut priv_buf = vec![0.0f32; PRIV_DIM];

    vec_env
        .reset_all_with_tokens_and_priv_into(
            &mut obs_buf,
            &mut mask_buf,
            TokenBatchOut {
                global: &mut global_buf,
                group_feats: &mut group_buf,
                cat_ids: &mut cat_buf,
                pad_mask: &mut pad_buf,
            },
            PrivilegedBatchOut {
                privileged: &mut priv_buf,
            },
        )
        .expect("reset_all_with_tokens_and_priv_into");

    let subset_feat_row = SUBSET_MAX * SUBSET_FEAT_DIM;
    let mut play_masks = vec![0u16; SUBSET_MAX];
    let mut play_feats = vec![0.0f32; subset_feat_row];
    let mut play_count = vec![0i32; 1];
    let mut disc_masks = vec![0u16; SUBSET_MAX];
    let mut disc_feats = vec![0.0f32; subset_feat_row];
    let mut disc_count = vec![0i32; 1];
    let mut action_type_mask = vec![0u32; 1];
    let mut entity_mask = vec![0u64; NUM_POINTER_ACTION_TYPES];
    let mut card_active = vec![0u8; POINTER_NUM_CARD_ENTITIES];
    let mut card_min = vec![0u8; POINTER_NUM_CARD_ENTITIES];
    let mut card_max = vec![0u8; POINTER_NUM_CARD_ENTITIES];
    let mut card_allowed = vec![0u32; POINTER_NUM_CARD_ENTITIES];
    let mut card_forced = vec![0u32; POINTER_NUM_CARD_ENTITIES];

    // Pass `obs_out = None, mask_out = None` so `compute_obs_v4 = false` while
    // `auto_reset = true` inside `HybridVecEnvCore`.
    let outcomes = vec_env
        .step_batch_pointer_full_into(
            &[POINTER_ACT_SELECT_BLIND as u8],
            &[0u8],
            &[0u32],
            &[0u32],
            None,
            None,
            TokenBatchOut {
                global: &mut global_buf,
                group_feats: &mut group_buf,
                cat_ids: &mut cat_buf,
                pad_mask: &mut pad_buf,
            },
            PrivilegedBatchOut {
                privileged: &mut priv_buf,
            },
            &mut play_masks,
            &mut play_feats,
            &mut play_count,
            &mut disc_masks,
            &mut disc_feats,
            &mut disc_count,
            &mut action_type_mask,
            &mut entity_mask,
            &mut card_active,
            &mut card_min,
            &mut card_max,
            &mut card_allowed,
            &mut card_forced,
        )
        .expect("step_batch_pointer_full_into");

    let out = &outcomes[0];
    assert!(
        out.truncated && !out.done,
        "expected truncated && !done for max_steps=0, got truncated={} done={}",
        out.truncated,
        out.done
    );
    assert!(
        out.terminal_obs.is_some(),
        "ORDER5: TimeLimit.truncated pre-reset obs/tokens capture missing (got terminal_obs=None when compute_obs_v4=false, auto_reset=true)"
    );
    let term_tok = out
        .terminal_token_obs
        .as_ref()
        .expect("ORDER5: TimeLimit.truncated pre-reset terminal_token_obs capture missing");
    assert_eq!(term_tok.obs_version, version);
    assert_eq!(term_tok.global.len(), version.global_dim());
    assert_eq!(term_tok.group_feats.len(), version.group_flat_dim());
    assert_eq!(
        term_tok.pad_mask[0], 0,
        "GLOBAL token pad_mask[0] must be 0"
    );
    assert!(
        term_tok.global.iter().all(|v| v.is_finite()),
        "terminal_token_obs.global must be finite"
    );
    assert!(
        term_tok.group_feats.iter().all(|v| v.is_finite()),
        "terminal_token_obs.group_feats must be finite"
    );
    assert!(
        term_tok.physics_summary.iter().all(|v| v.is_finite()),
        "terminal_token_obs.physics_summary must be finite"
    );
    assert!(
        term_tok.global.iter().any(|&v| v != 0.0),
        "terminal_token_obs.global must contain non-zero state features"
    );
    assert!(
        term_tok.group_feats.iter().any(|&v| v != 0.0),
        "terminal_token_obs.group_feats must contain non-zero entity features"
    );
    assert!(
        term_tok.privileged.is_some(),
        "terminal_token_obs.privileged must be populated when compute_privileged=true"
    );
}

/// ORDER5 `[P0-Integrity]`: Directly generated and used consumables can have
/// `picks == 0` while `used > 0`. `ArenaMetrics` / `summary_json()` separates
/// a `card_generated` (`"generated"`) counter so `used <= picks + generated`.
///
/// Note: `eval_arena::metrics::ArenaMetrics` and `record_card_used` are
/// `pub(super)`, so this integration test checks the public `summary_json()`
/// contract directly.
#[test]
fn eval_arena_card_used_bounded_by_picks_plus_generated() {
    let summary = collect_eval_arena_card_telemetry("ORDER5_CONS_", 4);
    let consumables = summary
        .get("card_telemetry")
        .and_then(|v| v.get("consumables"))
        .and_then(Value::as_object)
        .expect("card_telemetry.consumables object");

    if consumables.is_empty() {
        // Still fail on missing schema field if we inspect any joker entry below,
        // or assert explicitly that the contract requires `"generated"`.
        let has_schema_field = summary
            .get("card_telemetry")
            .and_then(|v| v.get("jokers"))
            .and_then(Value::as_object)
            .and_then(|m| m.values().next())
            .is_some_and(|e| e.get("generated").is_some());
        assert!(
            has_schema_field,
            "ORDER5: eval_arena card_generated counter missing from card_telemetry schema"
        );
    }

    for (key, entry) in consumables {
        let picks = entry.get("picks").and_then(Value::as_u64).unwrap_or(0);
        let used = entry.get("used").and_then(Value::as_u64).unwrap_or(0);
        let generated = entry.get("generated").and_then(Value::as_u64).expect(
            "ORDER5: eval_arena card_generated counter missing from card_telemetry.consumables",
        );
        assert!(
            used <= picks + generated,
            "consumable {key}: used ({used}) > picks ({picks}) + generated ({generated})"
        );
    }
}

/// ORDER5 `[P1-Parity]`: Generated jokers (e.g., Judgement/Soul) are tracked
/// separately in `card_generated` (`"generated"`) so
/// `picks <= offers + generated` holds for every joker entry.
#[test]
fn eval_arena_joker_picks_bounded_by_offers_plus_generated() {
    let summary = collect_eval_arena_card_telemetry("ORDER5_JOKER_", 4);
    let jokers = summary
        .get("card_telemetry")
        .and_then(|v| v.get("jokers"))
        .and_then(Value::as_object)
        .expect("card_telemetry.jokers object");
    assert!(
        !jokers.is_empty(),
        "expected at least one joker telemetry entry across 4 games"
    );

    for (key, entry) in jokers {
        let offers = entry.get("offers").and_then(Value::as_u64).unwrap_or(0);
        let picks = entry.get("picks").and_then(Value::as_u64).unwrap_or(0);
        let generated = entry
            .get("generated")
            .and_then(Value::as_u64)
            .expect("ORDER5: eval_arena card_generated counter missing from card_telemetry.jokers");
        assert!(
            picks <= offers + generated,
            "joker {key}: picks ({picks}) > offers ({offers}) + generated ({generated})"
        );
    }
}

/// ORDER5 `[P0-Integrity]`: `reward.rs` `loss_terminal_score_penalty` is
/// `pub(super)` (not directly callable from integration tests).
/// Required signature if exported later:
/// `pub fn loss_terminal_score_penalty(coef: f64, blind_required: f64, chips_scored: f64) -> f64`
///
/// Note on baseline `45a507f`: the `is_finite()` guard against
/// `chips = f64::INFINITY, required = f64::INFINITY` (and NaN/neg-inf) is
/// already implemented and covered in-crate by
/// `hybrid_env::reward::tests::loss_terminal_score_penalty_never_leaks_nan_for_nonfinite_progress`.
#[test]
#[ignore = "ORDER5: reward.rs loss_terminal_score_penalty is pub(super) (is_finite guard already present at 45a507f)"]
fn loss_terminal_score_penalty_handles_inf_safely() {
    // Once exported as `balatro_infer::hybrid_env::loss_terminal_score_penalty`:
    // let penalty = loss_terminal_score_penalty(0.01, f64::INFINITY, f64::INFINITY);
    // assert!(penalty.is_finite(), "expected finite penalty, got {penalty}");
    // assert!((-0.01 - 1e-12..=1e-12).contains(&penalty));
}

/// BACKLOG `[P1-Perf]`: Steady-state `encode_entity_tokens_into` must perform
/// 0 heap allocations after warmup (measured under a counting global allocator).
#[test]
#[ignore = "BACKLOG: requires counting global allocator harness for zero-alloc assertion"]
fn hot_loop_encode_alloc_ceiling() {
    let mut game = Game::new_run(&RunSpec {
        back: centers::B_RED,
        stake: 1,
        seed: "ORDER5_ALLOC_BENCH".to_string(),
        challenge: None,
    })
    .expect("new_run");
    game.step(&Action::SelectBlind).expect("select blind");

    let mut snap = extract_snapshot(&game);
    let mut tokens = EntityTokens::zeroed_for(TokenVersion::V8Physics);

    for _ in 0..500 {
        extract_snapshot_into(&game, &mut snap);
        encode_entity_tokens_into(
            TokenVersion::V8Physics,
            &snap,
            None,
            None,
            None,
            &mut tokens,
        );
    }

    // Target contract once wired to a counting allocator:
    // let before = alloc_count();
    for _ in 0..2_000 {
        encode_entity_tokens_into(
            TokenVersion::V8Physics,
            &snap,
            None,
            None,
            None,
            &mut tokens,
        );
    }
    // assert_eq!(alloc_count() - before, 0, "encode_entity_tokens_into must be zero-alloc");
}

/// BACKLOG `[P1-Perf]`: Live single-frame encode + boss impact + joker reorder
/// latency SLA target (`p95 <= 5.0ms` in `--release`).
#[test]
#[ignore = "BACKLOG: release-mode latency SLA benchmark (target p95 <= 5.0ms)"]
fn live_encode_pipeline_p95_latency_budget() {
    let mut game = Game::new_run(&RunSpec {
        back: centers::B_RED,
        stake: 1,
        seed: "ORDER5_LATENCY_BENCH".to_string(),
        challenge: None,
    })
    .expect("new_run");
    game.step(&Action::SelectBlind).expect("select blind");

    let mut snap = extract_snapshot(&game);
    let mut tokens = EntityTokens::zeroed_for(TokenVersion::V8Physics);

    for _ in 0..20 {
        extract_snapshot_into(&game, &mut snap);
        let (boss_hint, _boss_detail) = estimate_boss_impact_detail(&snap);
        encode_entity_tokens_into(
            TokenVersion::V8Physics,
            &snap,
            None,
            Some(&boss_hint),
            None,
            &mut tokens,
        );
        let _plan = joker_reorder_from_snapshot(&snap).expect("joker_reorder_from_snapshot");
    }

    let mut samples_ms = Vec::with_capacity(200);
    for _ in 0..200 {
        let t0 = Instant::now();
        extract_snapshot_into(&game, &mut snap);
        let (boss_hint, _boss_detail) = estimate_boss_impact_detail(&snap);
        encode_entity_tokens_into(
            TokenVersion::V8Physics,
            &snap,
            None,
            Some(&boss_hint),
            None,
            &mut tokens,
        );
        let _plan = joker_reorder_from_snapshot(&snap).expect("joker_reorder_from_snapshot");
        samples_ms.push(t0.elapsed().as_secs_f64() * 1_000.0);
    }

    samples_ms.sort_by(|a, b| a.total_cmp(b));
    let p95_idx = (((samples_ms.len() - 1) as f64) * 0.95).round() as usize;
    let p95_ms = samples_ms[p95_idx];
    assert!(
        p95_ms <= 5.0,
        "live encode + boss impact + reorder p95={p95_ms:.3}ms exceeded 5.0ms SLA"
    );
}
