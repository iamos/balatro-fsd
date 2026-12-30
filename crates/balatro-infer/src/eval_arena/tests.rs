use super::*;
use crate::hybrid_env::parse_deck_back;
use crate::lookahead::{
    SHOP_LA_FLAG_INVALID, SHOP_LA_FLAG_STOCHASTIC, ShopLookaheadRowState, lookahead_eval_one,
    lookahead_public_seed, write_shop_lookahead_into,
};
use balatro_core::token_encoder::encode_entity_tokens_for;

#[test]
fn eval_arena_write_physics_summary_rows_are_finite_and_h3_public_state() {
    let mut arena = NativeEvalArenaCore::new_with_order(
        2,
        0,
        "ARENA_PHYS_SUM_".to_string(),
        8,
        2,
        1,
        1500,
        36,
        true,
        true,
        TokenVersion::V9AllDeck,
    )
    .expect("arena init");
    let max_slots = arena.max_slots();
    let mut obs = vec![0.0f32; max_slots * HYBRID_OBS_DIM];
    let mut masks = vec![0u8; max_slots * 36];
    let k = arena.write_batch_into(&mut obs, &mut masks).expect("write");
    assert!(k > 0);
    let mut summary = vec![-123.0f32; k * PHYSICS_SUMMARY_DIM];
    assert_eq!(
        arena
            .write_physics_summary_into(&mut summary)
            .expect("write summary"),
        k
    );
    for row in summary.as_chunks::<PHYSICS_SUMMARY_DIM>().0 {
        assert!(row.iter().all(|v| v.is_finite()));
        assert!(row[50..].iter().all(|v| v.is_finite()));
    }
    let acts: Vec<usize> = (0..k)
        .map(|row| {
            masks[row * 36..(row + 1) * 36]
                .iter()
                .position(|&b| b != 0)
                .unwrap_or(0)
        })
        .collect();
    arena.step_batch(&acts, 0.0).expect("step");
    let k2 = arena
        .write_batch_into(&mut obs, &mut masks)
        .expect("write 2");
    if k2 > 0 {
        let mut summary2 = vec![0.0f32; k2 * PHYSICS_SUMMARY_DIM];
        assert_eq!(
            arena
                .write_physics_summary_into(&mut summary2)
                .expect("write summary 2"),
            k2
        );
        for row in summary2.as_chunks::<PHYSICS_SUMMARY_DIM>().0 {
            assert!(row.iter().all(|v| v.is_finite()));
            assert!(row[50..].iter().all(|v| v.is_finite()));
        }
    }
}

#[test]
fn percentile_u32_handles_edges_and_quantiles() {
    assert_eq!(percentile_u32(&[], 0.50), 0);
    assert_eq!(percentile_u32(&[4], 0.99), 4);
    let sample = [1, 2, 2, 3, 4, 4, 5, 6, 7, 8];
    assert_eq!(percentile_u32(&sample, 0.50), 4);
    assert_eq!(percentile_u32(&sample, 0.90), 7);
    assert_eq!(percentile_u32(&sample, 0.99), 8);
}

#[test]
fn native_eval_arena_emits_quantiles_and_crafter_milestones() {
    let mut arena =
        NativeEvalArenaCore::new(6, 0, "ARENA_UNIT_".to_string(), 1, 4, 2, 1500, 36, false)
            .expect("arena init");
    let max_slots = arena.max_slots();
    let mut obs = vec![0.0f32; max_slots * HYBRID_OBS_DIM];
    let mut masks = vec![0u8; max_slots * 36];

    while !arena.is_done() {
        let k = arena.write_batch_into(&mut obs, &mut masks).expect("write");
        if k == 0 {
            break;
        }
        let mut acts = Vec::with_capacity(k);
        for row in 0..k {
            let row_mask = &masks[row * 36..(row + 1) * 36];
            let first_legal = row_mask.iter().position(|&b| b != 0).unwrap_or(19);
            acts.push(first_legal);
        }
        arena.step_batch(&acts, 0.25).expect("step");
    }

    let summary: Value = serde_json::from_str(&arena.summary_json()).expect("valid json");
    assert_eq!(summary["completed"], 6);
    assert_eq!(summary["softlocks"], 0);
    assert_eq!(summary["refused_actions"], 0);
    let outcomes = summary["outcomes"].as_array().expect("per-seed outcomes");
    assert_eq!(outcomes.len(), 6);
    for (idx, outcome) in outcomes.iter().enumerate() {
        assert_eq!(outcome["seed"], format!("ARENA_UNIT_{idx}"));
        assert!(outcome["won"].is_boolean());
        assert!(outcome["ante"].as_u64().unwrap_or(0) >= 1);
    }

    let card_tel = &summary["card_telemetry"];
    assert!(card_tel["jokers"].is_object());
    assert!(card_tel["consumables"].is_object());

    let tel = &summary["failure_telemetry"];
    let q = &tel["ante_quantiles"];
    let p50 = q["p50"].as_u64().expect("p50");
    let p90 = q["p90"].as_u64().expect("p90");
    let p99 = q["p99"].as_u64().expect("p99");
    let max_a = q["max"].as_u64().expect("max");
    assert!(p50 >= 1 && p50 <= p90 && p90 <= p99 && p99 <= max_a);

    let ms = &tel["milestones"];
    for key in [
        "reach_ante4_pct",
        "reach_ante6_pct",
        "interest_cap_run_pct",
        "voucher_run_pct",
        "planet_levelup_run_pct",
        "full_jokers_run_pct",
        "reroll_run_pct",
        "crafter_score_pct",
        "mean_vouchers_per_run",
        "mean_planet_levels_per_run",
    ] {
        let val = ms[key].as_f64().unwrap_or(-1.0);
        assert!(val >= 0.0, "missing or negative milestone {key}: {val}");
    }
    let crafter = ms["crafter_score_pct"].as_f64().unwrap();
    assert!((0.0..=100.0).contains(&crafter));

    let te = &tel["tactical_errors"];
    for key in [
        "missed_oneshot_clear_rate_pct",
        "missed_oneshot_clear_rate_hands_left_1_pct",
        "missed_oneshot_clear_rate_lost_runs_pct",
        "oneshot_opportunities_hands_left_1",
        "missed_oneshot_clears_hands_left_1",
        "oneshot_opportunities_lost_runs",
        "missed_oneshot_clears_lost_runs",
        "zero_score_discard_waste_rate_pct",
        "unused_consumables_at_death_avg",
    ] {
        let val = te[key].as_f64().unwrap_or(-1.0);
        assert!(
            val >= 0.0,
            "missing or negative tactical error {key}: {val}"
        );
    }
    assert!(
        te["missed_oneshot_clears_lost_runs"].as_u64().unwrap_or(0)
            <= te["oneshot_opportunities_lost_runs"].as_u64().unwrap_or(0)
    );
    assert!(
        te["missed_oneshot_clears_hands_left_1"]
            .as_u64()
            .unwrap_or(0)
            <= te["oneshot_opportunities_hands_left_1"]
                .as_u64()
                .unwrap_or(0)
    );

    let db = &tel["death_breakdown"];
    for key in [
        "near_loss_count",
        "near_loss_rate_pct",
        "reroll_boss_available_decisions",
        "reroll_boss_used_decisions",
        "reroll_boss_used_when_available_rate_pct",
        "reroll_boss_available_unused_lost_rate_pct",
        "reroll_boss_boss_deaths_available_unused_rate_pct",
    ] {
        let val = db[key].as_f64().unwrap_or(-1.0);
        assert!(
            val >= 0.0,
            "missing or negative death breakdown {key}: {val}"
        );
    }
    for key in ["lt_0.5", "0.5_to_0.8", "0.8_to_1.0", "ge_1.0"] {
        assert!(db["score_ratio_buckets"][key].is_number());
    }
    for key in ["ante_1_3", "ante_4_5", "ante_6_7", "ante_8plus"] {
        assert!(db["death_ante_buckets"][key].is_number());
    }
    assert!(db["hands_left_at_death"].is_object());
    for bucket in ["won", "lost"] {
        let e = &tel["economy_split"][bucket];
        for key in [
            "mean_dollars_at_shop_exit",
            "mean_rerolls_per_run",
            "mean_buy_and_use_per_run",
            "buy_and_use_share_of_shop_actions_pct",
            "mean_jokers_at_ante4",
            "mean_jokers_at_end",
        ] {
            let val = e[key].as_f64().unwrap_or(-1.0);
            assert!(
                val >= 0.0,
                "missing or negative economy_split.{bucket}.{key}: {val}"
            );
        }
    }
    for outcome in outcomes {
        if !outcome["won"].as_bool().unwrap_or(false) {
            let d = &outcome["death"];
            assert!(d["boss_key"].is_string() || d["boss_key"].is_null());
            assert!(d["final_score"].is_number());
            assert!(d["blind_chips"].is_number());
            assert!(d["score_ratio"].is_number());
            assert!(d["hands_left"].is_number());
            assert!(d["reroll_boss_available"].is_boolean());
            assert!(d["reroll_boss_used"].is_boolean());
        }
    }
}

#[test]
fn native_eval_arena_with_order_optimization_is_safe() {
    let mut arena = NativeEvalArenaCore::new_with_order(
        4,
        0,
        "ARENA_ORDER_".to_string(),
        1,
        2,
        2,
        1500,
        36,
        false,
        true,
        TokenVersion::V7,
    )
    .expect("arena init");
    let max_slots = arena.max_slots();
    let mut obs = vec![0.0f32; max_slots * HYBRID_OBS_DIM];
    let mut masks = vec![0u8; max_slots * 36];
    while !arena.is_done() {
        let k = arena.write_batch_into(&mut obs, &mut masks).expect("write");
        if k == 0 {
            break;
        }
        let mut acts = Vec::with_capacity(k);
        for row in 0..k {
            let row_mask = &masks[row * 36..(row + 1) * 36];
            let first_legal = row_mask.iter().position(|&b| b != 0).unwrap_or(19);
            acts.push(first_legal);
        }
        arena.step_batch(&acts, 0.25).expect("step");
    }
    let summary: Value = serde_json::from_str(&arena.summary_json()).expect("valid json");
    assert_eq!(summary["completed"], 4);
    assert_eq!(summary["softlocks"], 0);
    assert_eq!(summary["refused_actions"], 0);
    assert_eq!(summary["order_optimization"]["enabled"], true);
    assert!(
        summary["order_optimization"]["played_hands"]
            .as_u64()
            .unwrap_or(0)
            > 0
    );
}

fn assert_lookahead_tokens_equal(a: Option<&EntityTokens>, b: Option<&EntityTokens>) {
    match (a, b) {
        (None, None) => {}
        (Some(x), Some(y)) => {
            assert_eq!(x.global_active().len(), y.global_active().len());
            for (av, bv) in x.global_active().iter().zip(y.global_active().iter()) {
                assert_eq!(av.to_bits(), bv.to_bits(), "global token bits differ");
            }
            for (av, bv) in x.group_active().iter().zip(y.group_active().iter()) {
                assert_eq!(av.to_bits(), bv.to_bits(), "group token bits differ");
            }
            assert_eq!(x.cat_ids, y.cat_ids);
            assert_eq!(x.pad_mask, y.pad_mask);
        }
        _ => panic!("one variant terminal and the other non-terminal"),
    }
}

#[test]
fn combat_lookahead_is_hidden_deck_order_invariant_and_public_seed_stable() {
    let mut arena = NativeEvalArenaCore::new_with_order(
        1,
        0,
        "LOOKAHEAD_UNIT_".to_string(),
        8,
        1,
        1,
        1500,
        36,
        true,
        true,
        TokenVersion::V8Physics,
    )
    .expect("arena init");
    let max_slots = arena.max_slots();
    let mut obs = vec![0.0f32; max_slots * HYBRID_OBS_DIM];
    let mut masks = vec![0u8; max_slots * 36];
    let k = arena.write_batch_into(&mut obs, &mut masks).expect("write");
    assert_eq!(k, 1);
    // SelectBlind (macro id 0) advances the first decision to SelectingHand.
    arena.step_batch(&[0], 0.0).expect("select blind");
    let slot = &arena.slots[arena.active_slot_indices[0]];
    let game = slot.game.as_ref().expect("game").clone();
    assert_eq!(game.gs.phase, Phase::SelectingHand);
    let snap = slot.snap.as_ref().expect("snap").clone();
    let physics_hint = slot.physics_cache.hint.clone();

    // Same public state, different hidden remaining-deck order.
    let mut game_perm = game.clone();
    let n = game_perm.gs.areas.deck().len();
    let order: Vec<usize> = (0..n).rev().collect();
    game_perm.gs.areas.reorder(AreaId::Deck, &order);
    let snap_perm = extract_snapshot(&game_perm);
    assert_eq!(
        serde_json::to_vec(&snap).expect("snap json"),
        serde_json::to_vec(&snap_perm).expect("snap perm json"),
        "public snapshot must not depend on hidden deck order"
    );
    let seed_a = lookahead_public_seed(&snap);
    let seed_b = lookahead_public_seed(&snap_perm);
    assert_eq!(seed_a, seed_b);

    let k_shuffles = 4usize;
    let mut scratch_a = SolverScratch::default();
    let mut scratch_b = SolverScratch::default();
    for action_type in [3u8, 4u8] {
        for kk in 0..k_shuffles {
            let out_a = lookahead_eval_one(
                &game,
                seed_a,
                kk,
                action_type,
                &[0usize],
                None,
                &physics_hint,
                TokenVersion::V8Physics,
                &mut scratch_a,
            )
            .expect("eval a");
            let out_b = lookahead_eval_one(
                &game_perm,
                seed_b,
                kk,
                action_type,
                &[0usize],
                None,
                &physics_hint,
                TokenVersion::V8Physics,
                &mut scratch_b,
            )
            .expect("eval b");
            assert_eq!(out_a.0, out_b.0);
            assert_lookahead_tokens_equal(
                out_a.1.as_ref().map(|(t, _)| t),
                out_b.1.as_ref().map(|(t, _)| t),
            );
        }
    }
}

#[test]
fn stop_on_win_exits_prepare_decision_but_flag_off_keeps_playing() {
    let mut slot = EvalSlot::new();
    let mut game = Game::new_run(&RunSpec {
        back: centers::B_RED,
        stake: 1,
        seed: "ARENA_STOPWIN_0".to_string(),
        challenge: None,
    })
    .expect("game init");
    game.gs.won = true;
    let phase = game.gs.phase;
    assert_ne!(
        phase,
        Phase::GameOver,
        "test precondition: phase not GameOver"
    );
    slot.game = Some(game);
    slot.steps = 0;
    slot.active = true;
    // stop_on_win=true: won flag breaks out immediately (no decision requested).
    assert!(!slot.prepare_decision(1500, 36, true).expect("prepare"));
    // stop_on_win=false: legacy path still requests a decision for the same won state.
    assert!(
        slot.prepare_decision(1500, 36, false)
            .expect("prepare legacy")
    );
}

struct ShopLaOut {
    valid: Vec<u8>,
    flags: Vec<u8>,
    g: Vec<f32>,
    grp: Vec<f32>,
    cat: Vec<i64>,
    pad: Vec<u8>,
}

#[allow(clippy::too_many_arguments)]
fn call_shop_la(
    game: &Game,
    snap: &StateSnapshot,
    mask: &ActionMask,
    cache: &PhysicsProbeCache,
    actions: &[(i64, i64)],
    max_candidates: usize,
    version: TokenVersion,
) -> ShopLaOut {
    let k = 1usize;
    let mut actions_flat = vec![-1i64; k * max_candidates * 2];
    for (i, &(a1, a2)) in actions.iter().enumerate() {
        actions_flat[i * 2] = a1;
        actions_flat[i * 2 + 1] = a2;
    }
    let counts = vec![actions.len() as i64];
    let total = k * max_candidates;
    let cat_stride = ENTITY_SLOTS * NUM_CAT_FIELDS;
    let mut valid = vec![0u8; total];
    let mut flags = vec![0u8; total];
    let mut g = vec![0.0f32; total * version.global_dim()];
    let mut grp = vec![0.0f32; total * version.group_flat_dim()];
    let mut cat = vec![0i64; total * cat_stride];
    let mut pad = vec![0u8; total * TOKEN_SEQ_LEN];
    let rows = [ShopLookaheadRowState {
        game: Some(game),
        snap: Some(snap),
        mask: Some(mask),
        physics_cache: Some(cache),
    }];
    let written = write_shop_lookahead_into(
        &rows,
        version,
        1,
        &actions_flat,
        &counts,
        max_candidates,
        1000.0,
        &mut valid,
        Some(&mut flags),
        &mut g,
        &mut grp,
        &mut cat,
        &mut pad,
        None,
    )
    .expect("shop lookahead");
    assert_eq!(written, 1);
    ShopLaOut {
        valid,
        flags,
        g,
        grp,
        cat,
        pad,
    }
}

fn find_shop_fixture(
    prefix: &str,
    stake: u8,
    mut pred: impl FnMut(&Game, &StateSnapshot, &ActionMask, &PhysicsProbeCache) -> bool,
) -> (Game, StateSnapshot, ActionMask, PhysicsProbeCache) {
    for offset in 0..80usize {
        let Ok(mut arena) = NativeEvalArenaCore::new_with_order_and_back(
            1,
            offset,
            prefix.to_string(),
            stake,
            1,
            1,
            400,
            NUM_MACRO_ACTIONS,
            false,
            false,
            TokenVersion::V7,
            Some(centers::B_RED),
        ) else {
            continue;
        };
        for _ in 0..40 {
            if arena.active_count() == 0 {
                break;
            }
            let slot_idx = arena.active_slot_indices[0];
            let found = {
                let slot = &arena.slots[slot_idx];
                match (slot.game.as_ref(), slot.snap.as_ref(), slot.mask.as_ref()) {
                    (Some(g), Some(s), Some(m)) if g.gs.phase == Phase::Shop => {
                        Some((g.clone(), s.clone(), m.clone()))
                    }
                    _ => None,
                }
            };
            if let Some((g, s, m)) = found {
                let mut cache = PhysicsProbeCache::default();
                compute_physics_hint_cached(&g, &mut cache);
                if pred(&g, &s, &m, &cache) {
                    return (g, s, m, cache);
                }
                break;
            }
            let act = (0..NUM_MACRO_ACTIONS)
                .find(|&a| arena.slots[slot_idx].action_mask[a])
                .unwrap_or(19);
            if arena.step_batch(&[act], 0.0).is_err() {
                break;
            }
        }
    }
    panic!("no matching shop fixture for prefix {prefix}");
}

fn float_bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn shop_lookahead_is_hidden_rng_and_deck_order_invariant() {
    let (game, snap, mask, cache) = find_shop_fixture("SHOP_LA_INV_", 8, |_g, _s, m, _c| {
        !m.buyable_shop_indices.is_empty()
    });
    let buy_idx = mask.buyable_shop_indices[0];
    let action = (6 + buy_idx as i64, -1);
    let base = call_shop_la(&game, &snap, &mask, &cache, &[action], 4, TokenVersion::V7);
    assert_eq!(base.valid[0], 1);
    assert!(base.g.iter().all(|v| v.is_finite()));
    assert!(base.grp.iter().all(|v| v.is_finite()));

    // Same public state, different hidden RNG streams and reversed hidden deck order.
    let mut alt = game.clone();
    for i in 0..8usize {
        let key = format!("HIDDEN_RNG_LEAK_{i}");
        let _ = alt.gs.rng.seed(&key);
    }
    let n_deck = alt.gs.areas.deck().len();
    if n_deck > 1 {
        let order: Vec<usize> = (0..n_deck).rev().collect();
        alt.gs.areas.reorder(AreaId::Deck, &order);
    }
    let base_snap = extract_snapshot(&game);
    let alt_snap = extract_snapshot(&alt);
    assert_eq!(
        serde_json::to_vec(&base_snap).expect("snap json"),
        serde_json::to_vec(&alt_snap).expect("alt snap json"),
        "hidden RNG/deck order mutation must not change public snapshot"
    );
    let alt_la = call_shop_la(&alt, &snap, &mask, &cache, &[action], 4, TokenVersion::V7);
    assert_eq!(alt_la.valid[0], 1);
    assert_eq!(alt_la.flags[0], base.flags[0]);
    assert_eq!(float_bits(&alt_la.g), float_bits(&base.g));
    assert_eq!(float_bits(&alt_la.grp), float_bits(&base.grp));
    assert_eq!(alt_la.cat, base.cat);
    assert_eq!(alt_la.pad, base.pad);
}

#[test]
fn shop_lookahead_v9_all_deck_extends_v8_prefix_and_preserves_groups() {
    let (game, snap, mask, cache) = find_shop_fixture("SHOP_LA_V9_", 8, |_g, _s, m, _c| {
        !m.buyable_shop_indices.is_empty()
    });
    let action = (6 + mask.buyable_shop_indices[0] as i64, -1);
    let v8_out = call_shop_la(
        &game,
        &snap,
        &mask,
        &cache,
        &[action],
        4,
        TokenVersion::V8Physics,
    );
    let v9_out = call_shop_la(
        &game,
        &snap,
        &mask,
        &cache,
        &[action],
        4,
        TokenVersion::V9AllDeck,
    );
    assert_eq!(v9_out.valid, v8_out.valid);
    assert_eq!(v9_out.flags, v8_out.flags);
    assert_eq!(v9_out.g.len(), 4 * 211);
    assert_eq!(v9_out.grp.len(), 4 * 825);
    let deck_idx = balatro_core::token_encoder::V9_DECK_KEYS
        .iter()
        .position(|key| *key == snap.back)
        .expect("standard deck key");
    for row in 0..4usize {
        let g8 = &v8_out.g[row * 190..(row + 1) * 190];
        let g9 = &v9_out.g[row * 211..row * 211 + 190];
        let g9_extra = &v9_out.g[row * 211 + 190..(row + 1) * 211];
        assert_eq!(float_bits(g8), float_bits(g9), "v8 prefix row {row}");
        if v9_out.valid[row] != 0 {
            for (slot, &value) in g9_extra[..15].iter().enumerate() {
                assert_eq!(
                    value,
                    if slot == deck_idx { 1.0 } else { 0.0 },
                    "deck one-hot row {row} slot {slot}"
                );
            }
            assert!(g9_extra[15..].iter().all(|v| v.is_finite()));
        }
    }
    assert_eq!(float_bits(&v8_out.grp), float_bits(&v9_out.grp));
    assert_eq!(v9_out.cat, v8_out.cat);
    assert_eq!(v9_out.pad, v8_out.pad);
}

#[test]
fn shop_lookahead_recomputes_fresh_successor_physics_hint() {
    let (game, snap, mask, cache) = find_shop_fixture("SHOP_LA_FRESH_", 1, |g, _s, m, c| {
        let shop = g.gs.areas.shop_jokers();
        m.buyable_shop_indices.iter().any(|&i| {
            i < shop.len() && shop.at(i).is_joker() && c.hint.shop_delta_score[i].abs() > 0.0
        })
    });
    let slot_idx = mask
        .buyable_shop_indices
        .iter()
        .copied()
        .find(|&i| {
            let shop = game.gs.areas.shop_jokers();
            i < shop.len() && shop.at(i).is_joker() && cache.hint.shop_delta_score[i].abs() > 0.0
        })
        .expect("scoring shop joker offer");
    let out = call_shop_la(
        &game,
        &snap,
        &mask,
        &cache,
        &[(6 + slot_idx as i64, -1)],
        1,
        TokenVersion::V7,
    );
    assert_eq!(
        out.valid[0], 1,
        "buying a legal shop item must be simulated"
    );

    let mut succ = game.clone();
    succ.step_in_place(&Action::BuyCard(slot_idx))
        .expect("manual successor buy");
    let succ_snap = extract_snapshot(&succ);
    let mut fresh_cache = PhysicsProbeCache::default();
    let fresh_hint = compute_physics_hint_cached(&succ, &mut fresh_cache);
    assert!(
        fresh_hint.shop_delta_score != cache.hint.shop_delta_score
            || fresh_hint.joker_drop_delta_score != cache.hint.joker_drop_delta_score
            || fresh_hint.shop_delta_chips != cache.hint.shop_delta_chips
            || fresh_hint.shop_delta_mult != cache.hint.shop_delta_mult,
        "successor physics hint must be recomputed, not copied from base cache"
    );
    let boss_impact = estimate_boss_impact(&succ_snap);
    let expected = encode_entity_tokens_for(
        TokenVersion::V7,
        &succ_snap,
        None,
        Some(&boss_impact),
        Some(&fresh_hint),
    );
    assert_eq!(float_bits(&out.g), float_bits(expected.global_active()));
    assert_eq!(float_bits(&out.grp), float_bits(expected.group_active()));
    assert_eq!(out.cat, expected.cat_ids);
    assert_eq!(out.pad, expected.pad_mask);
}

#[test]
fn shop_lookahead_invalid_eternal_funds_and_stochastic_are_safe() {
    let (game, snap, mask, cache) = find_shop_fixture("SHOP_LA_SAFE_", 1, |g, _s, m, _c| {
        !g.gs.areas.shop_jokers().is_empty() && !m.buyable_shop_indices.is_empty()
    });
    // Illegal/out-of-range macro and sells with no owned jokers/consumables are rejected.
    let bad = call_shop_la(
        &game,
        &snap,
        &mask,
        &cache,
        &[(99, -1), (26, -1), (27, -1), (35, -1)],
        4,
        TokenVersion::V7,
    );
    for row in 0..4usize {
        assert_eq!(bad.valid[row], 0, "bad row {row}");
        assert_ne!(bad.flags[row] & SHOP_LA_FLAG_INVALID, 0, "bad row {row}");
    }
    for row in 0..4usize {
        let gdim = TokenVersion::V7.global_dim();
        let gdim_start = row * gdim;
        assert!(
            bad.g[gdim_start..gdim_start + gdim]
                .iter()
                .all(|&v| v == 0.0 && v.is_finite())
        );
        assert!(
            bad.grp[row * TokenVersion::V7.group_flat_dim()
                ..(row + 1) * TokenVersion::V7.group_flat_dim()]
                .iter()
                .all(|&v| v == 0.0 && v.is_finite())
        );
    }

    // Insufficient funds: zero dollars makes the affordable offer illegal.
    let mut broke = game.clone();
    broke.gs.dollars = 0.0;
    let broke_snap = extract_snapshot(&broke);
    let broke_mask = extract_action_mask(&broke);
    let mut broke_cache = PhysicsProbeCache::default();
    compute_physics_hint_cached(&broke, &mut broke_cache);
    let broke_la = call_shop_la(
        &broke,
        &broke_snap,
        &broke_mask,
        &broke_cache,
        &[(6, -1)],
        1,
        TokenVersion::V7,
    );
    assert_eq!(broke_la.valid[0], 0);
    assert_ne!(broke_la.flags[0] & SHOP_LA_FLAG_INVALID, 0);
    assert!(broke_la.g.iter().all(|v| v.is_finite() && *v == 0.0));

    // Eternal joker cannot be sold: move a shop joker to Jokers and mark it eternal.
    let mut eternal = game.clone();
    let eternal_idx = eternal
        .gs
        .areas
        .shop_jokers()
        .iter()
        .position(|c| c.is_joker())
        .expect("shop joker");
    let mut card = eternal.gs.areas.remove(AreaId::ShopJokers, eternal_idx);
    card.ability.eternal = true;
    eternal.gs.areas.push(AreaId::Jokers, card);
    let eternal_snap = extract_snapshot(&eternal);
    let eternal_mask = extract_action_mask(&eternal);
    assert!(
        !eternal_mask.sellable_joker_indices.contains(&0),
        "eternal joker must not be sellable"
    );
    let mut eternal_cache = PhysicsProbeCache::default();
    compute_physics_hint_cached(&eternal, &mut eternal_cache);
    let eternal_la = call_shop_la(
        &eternal,
        &eternal_snap,
        &eternal_mask,
        &eternal_cache,
        &[(26, -1)],
        1,
        TokenVersion::V7,
    );
    assert_eq!(eternal_la.valid[0], 0);
    assert_ne!(eternal_la.flags[0] & SHOP_LA_FLAG_INVALID, 0);
    assert!(eternal_la.g.iter().all(|v| v.is_finite() && *v == 0.0));

    // Stochastic Reroll (macro 18) is marked valid=0 with an explicit stochastic flag.
    if mask.can_reroll {
        let rng_la = call_shop_la(
            &game,
            &snap,
            &mask,
            &cache,
            &[(18, -1)],
            1,
            TokenVersion::V7,
        );
        assert_eq!(rng_la.valid[0], 0);
        assert_ne!(rng_la.flags[0] & SHOP_LA_FLAG_STOCHASTIC, 0);
        assert!(rng_la.g.iter().all(|v| v.is_finite() && *v == 0.0));
    }
}

#[test]
fn all_fifteen_standard_decks_rollout_with_deck_physics_and_no_nan() {
    let decks = [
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
    for key in decks {
        let back = parse_deck_back(key).unwrap_or_else(|e| panic!("{key}: {e}"));
        let mut arena = NativeEvalArenaCore::new_with_order_and_back(
            8,
            0,
            format!("DECK_ROLL_{key}_"),
            8,
            1,
            1,
            200,
            NUM_MACRO_ACTIONS,
            true,
            false,
            TokenVersion::V7,
            Some(back),
        )
        .unwrap_or_else(|e| panic!("{key}: {e}"));
        assert_eq!(arena.deck_back(), back);
        let version = arena.token_version();
        let g_dim = version.global_dim();
        let grp_dim = version.group_flat_dim();
        let cat_stride = ENTITY_SLOTS * NUM_CAT_FIELDS;
        let mut obs = vec![0.0f32; HYBRID_OBS_DIM];
        let mut masks = vec![0u8; NUM_MACRO_ACTIONS];
        let mut g = vec![0.0f32; g_dim];
        let mut grp = vec![0.0f32; grp_dim];
        let mut cat = vec![0i64; cat_stride];
        let mut pad = vec![0u8; TOKEN_SEQ_LEN];

        let init_snap = {
            let slot = &arena.slots[arena.active_slot_indices[0]];
            slot.snap.clone().expect("initial snapshot")
        };
        assert_eq!(init_snap.back, key);
        match key {
            "b_plasma" => assert_eq!(init_snap.ante_scaling, 2.0),
            "b_green" => assert!(init_snap.no_interest),
            "b_black" => assert_eq!(init_snap.joker_limit, 6),
            "b_painted" => assert_eq!(init_snap.hand_size, 10),
            "b_abandoned" => assert_eq!(init_snap.deck_total, 40),
            _ => {}
        }

        for step in 0..10usize {
            let k = arena.write_batch_into(&mut obs, &mut masks).expect("write");
            assert_eq!(k, 1, "{key} step {step} active rows");
            assert!(obs.iter().all(|v| v.is_finite()), "{key} obs NaN/Inf");
            assert_eq!(
                arena
                    .write_token_batch_into(&mut g, &mut grp, &mut cat, &mut pad)
                    .expect("tokens"),
                1
            );
            assert!(g.iter().all(|v| v.is_finite()), "{key} token NaN/Inf");
            assert!(grp.iter().all(|v| v.is_finite()), "{key} group NaN/Inf");
            let act = (0..NUM_MACRO_ACTIONS)
                .find(|&a| masks[a] != 0)
                .unwrap_or(19);
            arena.step_batch(&[act], 0.0).expect("step");
        }
        let summary: serde_json::Value =
            serde_json::from_str(&arena.summary_json()).expect("summary json");
        assert_eq!(summary["softlocks"], 0, "{key} softlocks");
    }
    // Omission/default preserves b_red.
    let default_arena = NativeEvalArenaCore::new_with_order(
        1,
        0,
        "DECK_DEFAULT_".to_string(),
        1,
        1,
        1,
        100,
        NUM_MACRO_ACTIONS,
        false,
        false,
        TokenVersion::V7,
    )
    .expect("default arena");
    assert_eq!(default_arena.deck_back(), centers::B_RED);
}

fn selecting_hand_fixture(prefix: &str) -> (Game, StateSnapshot) {
    let mut arena = NativeEvalArenaCore::new_with_order(
        1,
        0,
        prefix.to_string(),
        8,
        1,
        1,
        1500,
        36,
        true,
        true,
        TokenVersion::V8Physics,
    )
    .expect("arena init");
    let max_slots = arena.max_slots();
    let mut obs = vec![0.0f32; max_slots * HYBRID_OBS_DIM];
    let mut masks = vec![0u8; max_slots * 36];
    assert_eq!(
        arena.write_batch_into(&mut obs, &mut masks).expect("write"),
        1
    );
    arena.step_batch(&[0], 0.0).expect("select blind");
    let slot = &arena.slots[arena.active_slot_indices[0]];
    let game = slot.game.as_ref().expect("game").clone();
    assert_eq!(game.gs.phase, Phase::SelectingHand);
    let snap = extract_snapshot(&game);
    (game, snap)
}

#[allow(clippy::too_many_arguments)]
fn call_combat_la(
    game: &Game,
    snap: &StateSnapshot,
    action_types: &[u8],
    card_masks: &[u32],
    max_candidates: usize,
    k_shuffles: usize,
    version: TokenVersion,
    flags: &mut [u8],
    term: &mut [u8],
    g: &mut [f32],
    grp: &mut [f32],
    cat: &mut [i64],
    pad: &mut [u8],
) {
    let rows = [LookaheadRowState {
        game: Some(game),
        snap: Some(snap),
        optimize_order: false,
    }];
    let counts = [action_types.len() as u8];
    write_combat_lookahead_into(
        &rows,
        version,
        1,
        action_types,
        card_masks,
        &counts,
        max_candidates,
        k_shuffles,
        1000.0,
        0,
        flags,
        term,
        g,
        grp,
        cat,
        pad,
        None,
    )
    .expect("combat lookahead");
}

#[test]
fn combat_lookahead_p1_7_preserves_tasks_flags_and_zeroes_invalid_rows() {
    let (mut game, _snap) = selecting_hand_fixture("LA_P17_");
    if let Some(blind) = game.gs.blind.as_mut() {
        blind.chips = 1.0;
    }
    game.gs.chips = 0.0;
    let snap = extract_snapshot(&game);
    let version = TokenVersion::V8Physics;
    let cat_stride = ENTITY_SLOTS * NUM_CAT_FIELDS;

    // Case A: candidate0 discard[0] (valid non-terminal) before candidate1 instant win.
    let maxc = 2usize;
    let ksh = 2usize;
    let total_rows = maxc * ksh;
    let mut flags = vec![0xAAu8; maxc];
    let mut term = vec![0xAAu8; total_rows];
    let mut g = vec![-7.0f32; total_rows * version.global_dim()];
    let mut grp = vec![-7.0f32; total_rows * version.group_flat_dim()];
    let mut cat = vec![-7i64; total_rows * cat_stride];
    let mut pad = vec![0xAAu8; total_rows * TOKEN_SEQ_LEN];
    call_combat_la(
        &game,
        &snap,
        &[4u8, 3u8],
        &[1u32, 1u32],
        maxc,
        ksh,
        version,
        &mut flags,
        &mut term,
        &mut g,
        &mut grp,
        &mut cat,
        &mut pad,
    );
    assert_eq!(flags[0], LA_FLAG_VALID | LA_FLAG_EVALUATED);
    assert_ne!(flags[1] & LA_FLAG_INSTANT_WIN, 0);
    assert_ne!(flags[1] & LA_FLAG_EVALUATED, 0);
    assert_eq!(term[0], 0);
    assert_eq!(term[2], 1);
    assert_eq!(term[3], 1);
    assert!(
        g[..version.global_dim()].iter().any(|&v| v != 0.0),
        "valid candidate0 tokens must be preserved"
    );
    assert_eq!(cat[0], 0);

    // Case B: invalid middle candidate must not drop later valid candidates.
    let maxc = 3usize;
    let ksh = 1usize;
    let total_rows = maxc * ksh;
    let mut flags = vec![0xAAu8; maxc];
    let mut term = vec![0xAAu8; total_rows];
    let mut g = vec![-7.0f32; total_rows * version.global_dim()];
    let mut grp = vec![-7.0f32; total_rows * version.group_flat_dim()];
    let mut cat = vec![-7i64; total_rows * cat_stride];
    let mut pad = vec![0xAAu8; total_rows * TOKEN_SEQ_LEN];
    call_combat_la(
        &game,
        &snap,
        &[4u8, 3u8, 4u8],
        &[1u32, 0u32, 2u32],
        maxc,
        ksh,
        version,
        &mut flags,
        &mut term,
        &mut g,
        &mut grp,
        &mut cat,
        &mut pad,
    );
    assert_eq!(flags[0], LA_FLAG_VALID | LA_FLAG_EVALUATED);
    assert_eq!(flags[1], LA_FLAG_INVALID);
    assert_eq!(flags[2], LA_FLAG_VALID | LA_FLAG_EVALUATED);

    // Case C: reusing buffers with an invalid candidate must zero stale tokens.
    let maxc = 1usize;
    let ksh = 1usize;
    let total_rows = maxc * ksh;
    let mut flags = vec![0xAAu8; maxc];
    let mut term = vec![0xAAu8; total_rows];
    let mut g = vec![0.0f32; total_rows * version.global_dim()];
    let mut grp = vec![0.0f32; total_rows * version.group_flat_dim()];
    let mut cat = vec![0i64; total_rows * cat_stride];
    let mut pad = vec![0u8; total_rows * TOKEN_SEQ_LEN];
    call_combat_la(
        &game,
        &snap,
        &[4u8],
        &[1u32],
        maxc,
        ksh,
        version,
        &mut flags,
        &mut term,
        &mut g,
        &mut grp,
        &mut cat,
        &mut pad,
    );
    assert_eq!(flags[0], LA_FLAG_VALID | LA_FLAG_EVALUATED);
    assert!(g.iter().any(|&v| v != 0.0));
    call_combat_la(
        &game,
        &snap,
        &[3u8],
        &[0u32],
        maxc,
        ksh,
        version,
        &mut flags,
        &mut term,
        &mut g,
        &mut grp,
        &mut cat,
        &mut pad,
    );
    assert_eq!(flags[0], LA_FLAG_INVALID);
    assert!(g.iter().all(|&v| v == 0.0));
    assert!(grp.iter().all(|&v| v == 0.0));
    assert!(cat.iter().all(|&v| v == 0));
    assert!(pad.iter().all(|&v| v == 0));
}

#[test]
fn combat_lookahead_p1_9_recomputes_successor_physics_hint() {
    use balatro_core::encoder::PhysicsHint;
    let (game, snap) = selecting_hand_fixture("LA_P19_");
    let seed = lookahead_public_seed(&snap);
    let empty_hint = PhysicsHint::default();
    let sentinel = PhysicsHint {
        joker_drop_delta_score: [7.0; 10],
        joker_drop_delta_chips: [7.0; 10],
        joker_drop_delta_mult: [7.0; 10],
        shop_delta_score: [7.0; 8],
        shop_delta_chips: [7.0; 8],
        shop_delta_mult: [7.0; 8],
        pack_delta_score: [7.0; 5],
        pack_delta_chips: [7.0; 5],
        pack_delta_mult: [7.0; 5],
    };

    let mut scratch_a = SolverScratch::default();
    let mut scratch_b = SolverScratch::default();
    let out_a = lookahead_eval_one(
        &game,
        seed,
        0,
        4u8,
        &[0usize],
        None,
        &empty_hint,
        TokenVersion::V8Physics,
        &mut scratch_a,
    )
    .expect("eval a");
    let out_b = lookahead_eval_one(
        &game,
        seed,
        0,
        4u8,
        &[0usize],
        None,
        &sentinel,
        TokenVersion::V8Physics,
        &mut scratch_b,
    )
    .expect("eval b");
    assert_eq!(out_a.0, out_b.0);
    assert!(
        out_a.1.is_some(),
        "discard successor should be non-terminal"
    );
    assert_lookahead_tokens_equal(
        out_a.1.as_ref().map(|(t, _)| t),
        out_b.1.as_ref().map(|(t, _)| t),
    );
}

#[test]
fn test_eval_arena_isolate_panicked_episode_and_summary_counter() {
    let mut arena = NativeEvalArenaCore::new_with_order(
        4,
        0,
        "ARENA_PANIC_CHAOS_".to_string(),
        8,
        2,
        1,
        200,
        NUM_MACRO_ACTIONS,
        false,
        false,
        TokenVersion::V9AllDeck,
    )
    .expect("arena init");
    let cfg = ArenaCfg {
        n_games: arena.n_games,
        seed_offset: arena.seed_offset,
        seed_prefix: arena.seed_prefix.as_str(),
        hard_seeds: &arena.hard_seeds,
        stake: arena.stake,
        back: arena.back,
        max_steps: arena.max_steps,
        num_macro_actions: arena.num_macro_actions,
        stop_on_win: arena.stop_on_win,
    };
    let panicked_seed = arena.slots[0].current_seed.clone();
    arena.slots[0]
        .isolate_panicked_episode(&arena.next_seed_idx, cfg)
        .expect("isolate panicked episode");
    assert!(arena.slots[0].active, "slot should advance to next seed");
    assert_ne!(arena.slots[0].current_seed, panicked_seed);

    let summary: Value = serde_json::from_str(&arena.summary_json()).expect("summary json");
    assert_eq!(summary["upstream_panic_resets"], 1);
    assert_eq!(summary["completed"], 1);
    let outcomes = summary["outcomes"].as_array().expect("outcomes");
    let p_out = outcomes
        .iter()
        .find(|o| o["seed"].as_str() == Some(panicked_seed.as_str()))
        .expect("panicked seed recorded");
    assert_eq!(p_out["won"], false);
}

#[test]
fn test_eval_slot_isolate_skips_consecutive_setup_panics_and_advances() {
    let mut slot = EvalSlot::new();
    let next_idx = std::sync::atomic::AtomicUsize::new(0);
    let cfg = ArenaCfg {
        n_games: 6,
        seed_offset: 0,
        seed_prefix: "SLOT_PANIC_CHAIN_",
        hard_seeds: &[],
        stake: 1,
        back: centers::B_RED,
        max_steps: 2000,
        num_macro_actions: NUM_MACRO_ACTIONS,
        stop_on_win: false,
    };

    assert!(
        slot.start_next_game_guarded(&next_idx, cfg)
            .expect("guarded initial start")
    );
    assert!(slot.active);
    assert_eq!(slot.current_seed, "SLOT_PANIC_CHAIN_0");

    slot.panic_seed_indices = vec![1, 2];
    assert!(
        slot.isolate_panicked_episode(&next_idx, cfg)
            .expect("isolate consecutive panics")
    );
    assert!(slot.active, "slot must survive consecutive setup panics");
    assert_eq!(slot.current_seed, "SLOT_PANIC_CHAIN_3");
    assert_eq!(slot.metrics.upstream_panic_resets, 3);
    assert_eq!(slot.metrics.completed, 3);
    let seeds: Vec<&str> = slot
        .metrics
        .outcomes
        .iter()
        .map(|o| o.seed.as_str())
        .collect();
    assert_eq!(
        seeds,
        vec![
            "SLOT_PANIC_CHAIN_0",
            "SLOT_PANIC_CHAIN_1",
            "SLOT_PANIC_CHAIN_2",
        ]
    );
    assert!(slot.metrics.outcomes.iter().all(|o| !o.won));
    assert!(slot.game.is_some());
}

#[test]
fn test_native_lookahead_bounds_and_checked_mul_reject_unbounded_inputs() {
    use crate::lookahead::{
        LookaheadRowState, ShopLookaheadRowState, checked_mul_len, write_combat_lookahead_into,
        write_shop_lookahead_into,
    };

    assert!(checked_mul_len(usize::MAX, 2, "test overflow").is_err());
    assert!(
        NativeEvalArenaCore::new_with_order(
            crate::MAX_ENV_COUNT + 1,
            0,
            "BOUNDS_ARENA_".to_string(),
            1,
            1,
            1,
            100,
            NUM_MACRO_ACTIONS,
            false,
            false,
            TokenVersion::V7,
        )
        .is_err()
    );
    assert!(
        NativeEvalArenaCore::new_with_order(
            1,
            0,
            "BOUNDS_ARENA_".to_string(),
            1,
            crate::MAX_ENV_COUNT + 1,
            1,
            100,
            NUM_MACRO_ACTIONS,
            false,
            false,
            TokenVersion::V7,
        )
        .is_err()
    );
    assert!(
        NativeEvalArenaCore::new_with_order(
            1,
            0,
            "BOUNDS_ARENA_".to_string(),
            1,
            1,
            crate::MAX_THREAD_COUNT + 1,
            100,
            NUM_MACRO_ACTIONS,
            false,
            false,
            TokenVersion::V7,
        )
        .is_err()
    );

    let rows: [LookaheadRowState<'_>; 0] = [];
    let mut flags = Vec::<u8>::new();
    let mut term = Vec::<u8>::new();
    let mut g = Vec::<f32>::new();
    let mut grp = Vec::<f32>::new();
    let mut cat = Vec::<i64>::new();
    let mut pad = Vec::<u8>::new();
    for max_candidates in [crate::MAX_LOOKAHEAD_CANDIDATES + 1, usize::MAX] {
        let err = write_combat_lookahead_into(
            &rows,
            TokenVersion::V8Physics,
            1,
            &[],
            &[],
            &[],
            max_candidates,
            1,
            10.0,
            0,
            &mut flags,
            &mut term,
            &mut g,
            &mut grp,
            &mut cat,
            &mut pad,
            None,
        )
        .expect_err("oversized max_candidates must be rejected");
        assert!(err.contains("max_candidates"), "{err}");
    }
    let err = write_combat_lookahead_into(
        &rows,
        TokenVersion::V8Physics,
        1,
        &[],
        &[],
        &[],
        1,
        crate::MAX_LOOKAHEAD_SHUFFLES + 1,
        10.0,
        0,
        &mut flags,
        &mut term,
        &mut g,
        &mut grp,
        &mut cat,
        &mut pad,
        None,
    )
    .expect_err("oversized k_shuffles must be rejected");
    assert!(err.contains("k_shuffles"), "{err}");
    let err = write_combat_lookahead_into(
        &rows,
        TokenVersion::V8Physics,
        crate::MAX_THREAD_COUNT + 1,
        &[],
        &[],
        &[],
        1,
        1,
        10.0,
        0,
        &mut flags,
        &mut term,
        &mut g,
        &mut grp,
        &mut cat,
        &mut pad,
        None,
    )
    .expect_err("oversized n_threads must be rejected");
    assert!(err.contains("n_threads"), "{err}");

    let shop_rows: [ShopLookaheadRowState<'_>; 0] = [];
    let mut valid = Vec::<u8>::new();
    let err = write_shop_lookahead_into(
        &shop_rows,
        TokenVersion::V8Physics,
        1,
        &[],
        &[],
        usize::MAX,
        10.0,
        &mut valid,
        None,
        &mut g,
        &mut grp,
        &mut cat,
        &mut pad,
        None,
    )
    .expect_err("oversized shop max_candidates must be rejected");
    assert!(err.contains("max_candidates"), "{err}");
    let err = write_shop_lookahead_into(
        &shop_rows,
        TokenVersion::V8Physics,
        crate::MAX_THREAD_COUNT + 1,
        &[],
        &[],
        1,
        10.0,
        &mut valid,
        None,
        &mut g,
        &mut grp,
        &mut cat,
        &mut pad,
        None,
    )
    .expect_err("oversized shop n_threads must be rejected");
    assert!(err.contains("n_threads"), "{err}");
}

#[test]
fn eval_arena_postmortem_default_off_zero_capture_work() {
    let mut arena = NativeEvalArenaCore::new_with_order(
        2,
        0,
        "PM_OFF_TEST_".to_string(),
        1,
        2,
        1,
        20,
        36,
        true,
        false,
        TokenVersion::V9AllDeck,
    )
    .expect("arena init");
    assert!(arena.slots.iter().all(|slot| !slot.capture_postmortem));
    assert!(
        arena
            .slots
            .iter()
            .all(|slot| slot.postmortem_records.is_empty()
                && slot.postmortem_records.capacity() == 0)
    );
    let max_slots = arena.max_slots();
    let mut obs = vec![0.0f32; max_slots * HYBRID_OBS_DIM];
    let mut masks = vec![0u8; max_slots * 36];
    let mut batches = 0usize;
    while !arena.is_done() {
        let k = arena.write_batch_into(&mut obs, &mut masks).expect("write");
        if k == 0 {
            break;
        }
        let acts: Vec<usize> = (0..k)
            .map(|row| {
                let row_mask = &masks[row * 36..(row + 1) * 36];
                row_mask.iter().position(|&b| b != 0).unwrap_or(0)
            })
            .collect();
        arena.step_batch(&acts, 0.0).expect("step");
        batches += 1;
    }
    assert!(batches > 0);
    assert_eq!(arena.take_postmortem_records_json(), "[]");
    assert!(
        arena
            .slots
            .iter()
            .all(|slot| slot.postmortem_capture_branch_count == 0)
    );
    assert!(
        arena
            .slots
            .iter()
            .all(|slot| slot.postmortem_records.is_empty()
                && slot.postmortem_records.capacity() == 0)
    );
}

#[test]
fn eval_arena_postmortem_capture_and_replay_helpers_opt_in() {
    let mut arena = NativeEvalArenaCore::new_with_order(
        2,
        0,
        "PM_TEST_".to_string(),
        1,
        2,
        1,
        20,
        36,
        true,
        false,
        TokenVersion::V9AllDeck,
    )
    .expect("arena init");
    // Default OFF: no postmortem records.
    assert_eq!(arena.take_postmortem_records_json(), "[]");
    arena.enable_postmortem_capture();
    let max_slots = arena.max_slots();
    let mut obs = vec![0.0f32; max_slots * HYBRID_OBS_DIM];
    let mut masks = vec![0u8; max_slots * 36];
    while !arena.is_done() {
        let k = arena.write_batch_into(&mut obs, &mut masks).expect("write");
        if k == 0 {
            break;
        }
        let mut acts = Vec::with_capacity(k);
        for row in 0..k {
            let row_mask = &masks[row * 36..(row + 1) * 36];
            acts.push(row_mask.iter().position(|&b| b != 0).unwrap_or(0));
        }
        arena.step_batch(&acts, 0.0).expect("step");
    }
    let records: Value = serde_json::from_str(&arena.take_postmortem_records_json()).expect("json");
    let arr = records.as_array().expect("array");
    assert_eq!(arr.len(), 2);
    for rec in arr {
        let snap = rec.get("snapshot").expect("snapshot");
        assert!(snap.get("ante").is_some());
        assert!(snap.get("round").is_some());
        assert!(snap.get("dollars").is_some());
        assert!(snap.get("chips").is_some());
    }
    // Empty-action replay returns a valid initial snapshot JSON.
    let replay: Value = serde_json::from_str(
        &arena
            .replay_pointer_actions_json("PM_REPLAY_0", &[], &[], &[], &[])
            .expect("empty replay"),
    )
    .expect("replay json");
    assert!(replay.get("snapshot").and_then(|s| s.get("ante")).is_some());
}

#[test]
fn eval_arena_capture_public_snapshot_json_and_recent_ante_ring() {
    let mut arena = NativeEvalArenaCore::new_with_order(
        2,
        0,
        "EXIT_TRAIN_".to_string(),
        8,
        2,
        1,
        200,
        36,
        true,
        false,
        TokenVersion::V9AllDeck,
    )
    .expect("arena init");
    let json = arena
        .capture_public_snapshot_json(0, None)
        .expect("capture active row");
    let view: Value = serde_json::from_str(&json).expect("snapshot json");
    let snapshot =
        balatro_core::public_reseed::PublicSnapshot::from_view(view.clone()).expect("valid view");
    assert_eq!(snapshot.ante(), 1);
    assert!(arena.capture_public_snapshot_json(99, None).is_err());
    // Ring is opt-in and returns a JSON array of public-only PlayerView documents.
    assert!(arena.recent_ante_snapshots_json(0).is_err());
    arena
        .enable_recent_ante_ring(3)
        .expect("enable recent ante ring");
    let ring_json = arena.recent_ante_snapshots_json(0).expect("ring snapshots");
    let ring: Vec<Value> = serde_json::from_str(&ring_json).expect("ring json array");
    assert_eq!(ring.len(), 1);
    assert_eq!(ring.last(), Some(&view));
    assert!(arena.recent_ante_snapshots_json(99).is_err());
    assert!(arena.enable_recent_ante_ring(9).is_err());
}

#[test]
fn eval_arena_recent_ante_ring_records_rollback_after_out_of_window_ante() {
    use jackdaw_core::debug::SetField;

    let mut arena = NativeEvalArenaCore::new_with_order(
        1,
        0,
        "EXIT_TRAIN_".to_string(),
        8,
        1,
        1,
        200,
        36,
        true,
        false,
        TokenVersion::V9AllDeck,
    )
    .expect("arena init");
    arena
        .enable_recent_ante_ring(3)
        .expect("enable recent ante ring");

    fn ring_views(arena: &NativeEvalArenaCore) -> Vec<Value> {
        let raw = arena.recent_ante_snapshots_json(0).expect("ring snapshots");
        serde_json::from_str(&raw).expect("ring json array")
    }
    fn view_ante(view: &Value) -> u64 {
        view.get("game")
            .and_then(|game| game.get("ante"))
            .and_then(Value::as_f64)
            .map(|ante| ante.round() as u64)
            .expect("view ante")
    }
    fn direct_view(arena: &NativeEvalArenaCore) -> Value {
        let raw = arena
            .capture_public_snapshot_json(0, None)
            .expect("direct capture");
        serde_json::from_str(&raw).expect("direct json")
    }

    let initial = direct_view(&arena);
    assert_eq!(ring_views(&arena), vec![initial]);

    {
        let slot = &mut arena.slots[0];
        let game = slot.game.as_mut().expect("active game");
        game.debug_set(SetField::Ante(2.0));
        game.debug_set(SetField::Round(3.0));
        game.debug_set(SetField::Money(20.0));
        slot.record_recent_ante_snapshot();
    }
    assert_eq!(ring_views(&arena).len(), 2);
    assert_eq!(view_ante(ring_views(&arena).last().unwrap()), 2);

    {
        let slot = &mut arena.slots[0];
        let game = slot.game.as_mut().expect("active game");
        game.debug_set(SetField::Ante(3.0));
        game.debug_set(SetField::Round(6.0));
        game.debug_set(SetField::Money(35.0));
        slot.record_recent_ante_snapshot();
    }
    let ring = ring_views(&arena);
    assert_eq!(ring.len(), 3);
    assert_eq!(
        ring.iter().map(view_ante).collect::<Vec<_>>(),
        vec![1, 2, 3]
    );
    let ante3_old = ring.last().expect("old Ante 3").clone();
    assert_eq!(&ante3_old, &direct_view(&arena));

    // Out-of-window Ante 4 is not stored, but is still observed so returning to Ante 3
    // (Hieroglyph/Petroglyph rollback) must record the current rolled-back state.
    {
        let slot = &mut arena.slots[0];
        let game = slot.game.as_mut().expect("active game");
        game.debug_set(SetField::Ante(4.0));
        game.debug_set(SetField::Round(7.0));
        game.debug_set(SetField::Money(40.0));
        slot.record_recent_ante_snapshot();
    }
    let ring = ring_views(&arena);
    assert_eq!(ring.len(), 3);
    assert_eq!(
        ring.iter().map(view_ante).collect::<Vec<_>>(),
        vec![1, 2, 3]
    );
    assert_eq!(ring.last().unwrap(), &ante3_old);

    {
        let slot = &mut arena.slots[0];
        let game = slot.game.as_mut().expect("active game");
        game.debug_set(SetField::Ante(3.0));
        game.debug_set(SetField::Round(9.0));
        game.debug_set(SetField::Money(60.0));
        slot.record_recent_ante_snapshot();
    }
    let ring = ring_views(&arena);
    assert_eq!(ring.len(), 3);
    assert_eq!(
        ring.iter().map(view_ante).collect::<Vec<_>>(),
        vec![2, 3, 3],
        "oldest Ante 1 evicted; duplicate Ante 3 entries retain insertion order"
    );
    let rolled = ring.last().expect("newest rolled-back Ante 3");
    assert_ne!(rolled, &ante3_old);
    assert_eq!(rolled, &direct_view(&arena));
    let rolled_json = serde_json::to_string(rolled).expect("serialize");
    assert!(
        rolled_json.contains("\"round\":9"),
        "unexpected view {rolled_json}"
    );
    assert!(
        rolled_json.contains("\"dollars\":60"),
        "unexpected view {rolled_json}"
    );

    // Repeated observations within the same Ante do not push or evict.
    {
        let slot = &mut arena.slots[0];
        let game = slot.game.as_mut().expect("active game");
        game.debug_set(SetField::Money(61.0));
        slot.record_recent_ante_snapshot();
    }
    let ring_after_same_ante = ring_views(&arena);
    assert_eq!(ring_after_same_ante.len(), 3);
    assert_eq!(ring_after_same_ante.last().unwrap(), rolled);

    // Rollback within the configured window to a previously stored label still records a new
    // snapshot as newest.
    {
        let slot = &mut arena.slots[0];
        let game = slot.game.as_mut().expect("active game");
        game.debug_set(SetField::Ante(2.0));
        game.debug_set(SetField::Round(10.0));
        game.debug_set(SetField::Money(70.0));
        slot.record_recent_ante_snapshot();
    }
    let ring = ring_views(&arena);
    assert_eq!(ring.len(), 3);
    assert_eq!(
        ring.iter().map(view_ante).collect::<Vec<_>>(),
        vec![3, 3, 2]
    );
    assert_eq!(ring.last().unwrap(), &direct_view(&arena));
}

#[test]
fn test_eval_arena_hard_seeds_replays_exact_subset() {
    let arena = NativeEvalArenaCore::new_with_order_back_and_seeds(
        99,
        4,
        "EXIT_TRAIN_".to_string(),
        8,
        2,
        2,
        200,
        NUM_MACRO_ACTIONS,
        true,
        false,
        TokenVersion::V9AllDeck,
        None,
        vec!["EXIT_TRAIN_7".to_string(), "EXIT_TRAIN_1999".to_string()],
    )
    .expect("hard-seed arena init");
    assert_eq!(arena.n_games, 2);
    assert_eq!(arena.max_slots(), 2);
    let mut seeds = arena.active_slot_seeds();
    seeds.sort();
    assert_eq!(seeds, vec!["EXIT_TRAIN_1999", "EXIT_TRAIN_7"]);
}

#[test]
fn eval_arena_ante8_boss_defeat_is_loss_with_death_record_and_genuine_win_is_win() {
    let mut game = Game::new_run(&RunSpec {
        back: centers::B_RED,
        stake: 1,
        seed: "ARENA_ANTE8_LOSS_0".to_string(),
        challenge: None,
    })
    .expect("game init");
    // Raw vendor post-defeat state: `won=true` set before `game_over`, ante stays 8.
    game.gs.won = true;
    game.gs.phase = Phase::GameOver;
    game.gs.round_resets.ante = 8.0;
    game.gs.win_ante = 8.0;
    let boss_id = jackdaw_data::blind_by_key("bl_hook").expect("boss blind");
    let blind = game.gs.blind.as_mut().expect("active blind");
    blind.key = Some(boss_id);
    blind.boss = true;
    blind.chips = 1000.0;
    game.gs.chips = 0.0;

    let mut slot = EvalSlot::new();
    slot.game = Some(game);
    slot.current_seed = "ARENA_ANTE8_LOSS_0".to_string();
    slot.steps = 1;
    slot.last_blind_is_boss = true;
    slot.last_blind_name = Some("The Hook".to_string());
    slot.finish_current_game(1500, false, false);

    assert_eq!(slot.metrics.outcomes.len(), 1);
    let outcome = &slot.metrics.outcomes[0];
    assert!(!outcome.won, "Ante-8 Boss defeat must be a loss");
    assert_eq!(outcome.ante, 8);
    assert_eq!(slot.metrics.wins, 0, "wins must not increment on defeat");
    assert_eq!(slot.metrics.dead_runs, 1);
    assert_eq!(
        slot.metrics.death_by_ante[7], 1,
        "Ante-8 death bucket (index 7) must increment"
    );

    let mut arena = NativeEvalArenaCore::new_with_order(
        1,
        0,
        "ARENA_ANTE8_".to_string(),
        1,
        1,
        1,
        1500,
        NUM_MACRO_ACTIONS,
        false,
        false,
        TokenVersion::V7,
    )
    .expect("arena init");
    arena.slots[0] = slot;
    let summary: Value = serde_json::from_str(&arena.summary_json()).expect("summary json");
    assert_eq!(summary["wins"], 0);
    assert_eq!(summary["outcomes"][0]["won"], false);
    assert!(
        summary["outcomes"][0]["death"].is_object(),
        "Ante-8 Boss defeat must carry death JSON"
    );
    assert_eq!(summary["failure_telemetry"]["death_by_ante"]["ante_8"], 1);

    // Genuine Ante-8 win advances the ante to 9 via EaseAnte.
    let mut win_game = Game::new_run(&RunSpec {
        back: centers::B_RED,
        stake: 1,
        seed: "ARENA_ANTE8_WIN_0".to_string(),
        challenge: None,
    })
    .expect("win game init");
    win_game.gs.won = true;
    win_game.gs.phase = Phase::BlindSelect;
    win_game.gs.round_resets.ante = 9.0;
    win_game.gs.win_ante = 8.0;
    let mut win_slot = EvalSlot::new();
    win_slot.game = Some(win_game);
    win_slot.current_seed = "ARENA_ANTE8_WIN_0".to_string();
    win_slot.steps = 1;
    win_slot.finish_current_game(1500, false, false);
    assert_eq!(win_slot.metrics.outcomes.len(), 1);
    assert!(win_slot.metrics.outcomes[0].won);
    assert_eq!(win_slot.metrics.outcomes[0].ante, 9);
    assert_eq!(win_slot.metrics.wins, 1);
    assert_eq!(win_slot.metrics.dead_runs, 0);
    assert_eq!(win_slot.metrics.death_by_ante, [0; 8]);
}

#[test]
fn eval_arena_direct_use_consumables_increment_card_used_without_double_count() {
    let spectral = ("c_soul".to_string(), "The Soul".to_string());
    let wraith = ("c_wraith".to_string(), "Wraith".to_string());
    let tarot = ("c_hermit".to_string(), "The Hermit".to_string());
    let planet = ("c_mercury".to_string(), "Mercury".to_string());
    let joker = ("j_joker".to_string(), "Joker".to_string());
    let playing_card = ("c_base".to_string(), "Default Base".to_string());

    assert_eq!(
        resolve_direct_use_card("PickPackCard", Some(&spectral), Some("Spectral")),
        Some(spectral.clone())
    );
    assert_eq!(
        resolve_direct_use_card("PickPackCard", Some(&wraith), Some("Spectral")),
        Some(wraith.clone())
    );
    assert_eq!(
        resolve_direct_use_card("BuyAndUse", Some(&tarot), Some("Tarot")),
        Some(tarot.clone())
    );
    assert_eq!(
        resolve_direct_use_card("BuyAndUse", Some(&planet), Some("Planet")),
        Some(planet.clone())
    );
    // Jokers (e.g. Buffoon pack) and playing cards (e.g. Standard pack c_base) are never marked as used_card.
    assert_eq!(
        resolve_direct_use_card("PickPackCard", Some(&joker), Some("Joker")),
        None
    );
    assert_eq!(
        resolve_direct_use_card("PickPackCard", Some(&playing_card), Some("Default")),
        None
    );
    assert_eq!(
        resolve_direct_use_card("BuyCard", Some(&tarot), Some("Tarot")),
        None
    );
    // UseConsumable is handled in its own branch so resolve_direct_use_card must return None.
    assert_eq!(
        resolve_direct_use_card("UseConsumable", Some(&tarot), Some("Tarot")),
        None
    );

    let mut metrics = ArenaMetrics::default();
    // 1. PickPackCard on Spectral c_soul: increments card_picks and card_used once each.
    let pick = Some(spectral.clone());
    if let Some((k, n)) = &pick {
        record_card_pick(&mut metrics, k, n, "Spectral");
    }
    if let Some((k, n)) = &resolve_direct_use_card("PickPackCard", pick.as_ref(), Some("Spectral"))
    {
        record_card_used(&mut metrics, k, n, "Spectral");
    }
    // 2. PickPackCard on Buffoon pack j_joker: increments only card_picks.
    let pick_j = Some(joker.clone());
    if let Some((k, n)) = &pick_j {
        record_card_pick(&mut metrics, k, n, "Joker");
    }
    if let Some((k, n)) = &resolve_direct_use_card("PickPackCard", pick_j.as_ref(), Some("Joker")) {
        record_card_used(&mut metrics, k, n, "Joker");
    }
    // 3. PickPackCard on Standard pack c_base: must NOT increment card picks/used.
    let pick_p = Some(playing_card.clone());
    if let Some((k, n)) = &pick_p {
        record_card_pick(&mut metrics, k, n, "Default");
    }
    if let Some((k, n)) = &resolve_direct_use_card("PickPackCard", pick_p.as_ref(), Some("Default"))
    {
        record_card_used(&mut metrics, k, n, "Default");
    }
    // 4. UseConsumable on c_hermit: increments card_used once (no pick, no double-count).
    record_card_used(&mut metrics, &tarot.0, &tarot.1, "Tarot");
    assert_eq!(
        resolve_direct_use_card("UseConsumable", Some(&tarot), Some("Tarot")),
        None
    );

    assert_eq!(metrics.card_picks.get("c_soul").copied(), Some(1));
    assert_eq!(metrics.card_used.get("c_soul").copied(), Some(1));
    assert_eq!(metrics.card_picks.get("j_joker").copied(), Some(1));
    assert_eq!(metrics.card_used.get("j_joker").copied(), None);
    assert_eq!(metrics.card_picks.get("c_base").copied(), None);
    assert_eq!(metrics.card_used.get("c_base").copied(), None);
    assert_eq!(metrics.card_picks.get("c_hermit").copied(), None);
    assert_eq!(metrics.card_used.get("c_hermit").copied(), Some(1));
    assert!(
        metrics.card_used.keys().all(|k| k != "c_base"),
        "playing card c_base must not be recorded in card_used"
    );
}

#[test]
fn eval_arena_winning_hand_type_counts_only_records_won_runs() {
    use jackdaw_core::hand_eval::HandType;

    let mut lost_game = Game::new_run(&RunSpec {
        back: centers::B_RED,
        stake: 1,
        seed: "ARENA_WH_LOST_0".to_string(),
        challenge: None,
    })
    .expect("lost game init");
    lost_game.gs.phase = Phase::GameOver;
    lost_game.gs.won = false;
    lost_game.gs.hands[HandType::HighCard.index()].played = 4.0;

    let mut lost_slot = EvalSlot::new();
    lost_slot.game = Some(lost_game);
    lost_slot.current_seed = "ARENA_WH_LOST_0".to_string();
    lost_slot.steps = 1;
    lost_slot.finish_current_game(1500, false, false);
    assert!(lost_slot.metrics.winning_hand_type_counts.is_empty());

    let mut win_game = Game::new_run(&RunSpec {
        back: centers::B_RED,
        stake: 1,
        seed: "ARENA_WH_WIN_0".to_string(),
        challenge: None,
    })
    .expect("win game init");
    win_game.gs.won = true;
    win_game.gs.phase = Phase::BlindSelect;
    win_game.gs.round_resets.ante = 9.0;
    win_game.gs.win_ante = 8.0;
    win_game.gs.hands[HandType::Pair.index()].played = 5.0;
    win_game.gs.hands[HandType::Flush.index()].played = 3.0;

    let mut win_slot = EvalSlot::new();
    win_slot.game = Some(win_game);
    win_slot.current_seed = "ARENA_WH_WIN_0".to_string();
    win_slot.steps = 1;
    win_slot.finish_current_game(1500, false, false);

    let mut arena = NativeEvalArenaCore::new_with_order(
        1,
        0,
        "ARENA_WH_".to_string(),
        1,
        1,
        1,
        1500,
        NUM_MACRO_ACTIONS,
        false,
        false,
        TokenVersion::V7,
    )
    .expect("arena init");
    arena.slots[0] = win_slot;
    let summary: Value = serde_json::from_str(&arena.summary_json()).expect("summary json");
    assert_eq!(summary["wins"], 1);
    assert_eq!(summary["winning_hand_type_counts"]["Pair"], 5);
    assert_eq!(summary["winning_hand_type_counts"]["Flush"], 3);
    assert!(
        summary["winning_hand_type_counts"]
            .get("High Card")
            .is_none()
    );
}

#[test]
fn card_telemetry_key_prefix_and_set_accept_only_card_sets() {
    assert!(is_card_telemetry_key("c_base"));
    assert!(is_card_telemetry_key("j_joker"));
    assert!(is_card_telemetry_key("j_blackboard"));
    assert!(is_card_telemetry_key("c_hermit"));
    assert!(is_card_telemetry_key("c_mercury"));
    assert!(is_card_telemetry_key("c_soul"));
    assert!(is_card_telemetry_key("c_wraith"));
    assert!(!is_card_telemetry_key("m_bonus"));
    assert!(!is_card_telemetry_key("b_red"));
    assert!(!is_card_telemetry_key(""));

    assert!(is_card_telemetry_set("Joker"));
    assert!(is_card_telemetry_set("Tarot"));
    assert!(is_card_telemetry_set("Planet"));
    assert!(is_card_telemetry_set("Spectral"));
    assert!(!is_card_telemetry_set("Default"));
    assert!(!is_card_telemetry_set("Default Base"));
    assert!(!is_card_telemetry_set("Enhanced"));
    assert!(!is_card_telemetry_set("Back"));
    assert!(!is_card_telemetry_set(""));
}

#[test]
fn card_telemetry_ignores_c_base_by_set_and_summary_has_only_classified_consumables() {
    let mut metrics = ArenaMetrics::default();
    for card_set in ["Default", "Default Base", "Enhanced"] {
        record_card_offer(&mut metrics, "c_base", "Default Base", card_set);
        record_card_pick(&mut metrics, "c_base", "Default Base", card_set);
        record_card_used(&mut metrics, "c_base", "Default Base", card_set);
    }
    // Prefix-only and set-only matches must both be rejected.
    record_card_offer(&mut metrics, "c_hermit", "The Hermit", "Default");
    record_card_pick(&mut metrics, "c_hermit", "The Hermit", "Default");
    record_card_used(&mut metrics, "c_hermit", "The Hermit", "Default");
    record_card_offer(&mut metrics, "m_bonus", "Bonus", "Joker");
    record_card_pick(&mut metrics, "m_bonus", "Bonus", "Joker");
    record_card_used(&mut metrics, "m_bonus", "Bonus", "Joker");
    assert!(metrics.card_offers.is_empty());
    assert!(metrics.card_picks.is_empty());
    assert!(metrics.card_used.is_empty());
    assert!(metrics.card_names.is_empty());

    record_card_offer(&mut metrics, "j_joker", "Joker", "Joker");
    record_card_pick(&mut metrics, "j_joker", "Joker", "Joker");
    record_card_offer(&mut metrics, "c_hermit", "The Hermit", "Tarot");
    record_card_pick(&mut metrics, "c_hermit", "The Hermit", "Tarot");
    record_card_used(&mut metrics, "c_hermit", "The Hermit", "Tarot");
    record_card_offer(&mut metrics, "c_mercury", "Mercury", "Planet");
    record_card_pick(&mut metrics, "c_mercury", "Mercury", "Planet");

    let mut slot = EvalSlot::new();
    slot.metrics = metrics;
    let mut arena = NativeEvalArenaCore::new_with_order(
        1,
        0,
        "ARENA_TEL_".to_string(),
        1,
        1,
        1,
        1500,
        NUM_MACRO_ACTIONS,
        false,
        false,
        TokenVersion::V7,
    )
    .expect("arena init");
    arena.slots[0] = slot;
    let summary: Value = serde_json::from_str(&arena.summary_json()).expect("summary json");
    let jokers = summary["card_telemetry"]["jokers"]
        .as_object()
        .expect("joker telemetry");
    let consumables = summary["card_telemetry"]["consumables"]
        .as_object()
        .expect("consumable telemetry");
    assert!(jokers.contains_key("j_joker"));
    assert!(consumables.contains_key("c_hermit"));
    assert!(consumables.contains_key("c_mercury"));
    assert!(!consumables.contains_key("c_base"));
    assert!(!jokers.contains_key("c_base"));
    assert!(
        summary["card_telemetry"]
            .to_string()
            .find("c_base")
            .is_none(),
        "c_base must not leak into card telemetry offers/picks/names"
    );
}

#[test]
fn eval_arena_fx_hash_collections_merge_totals_deterministically() {
    let mut a = ArenaMetrics::default();
    record_card_offer(&mut a, "c_base", "Default Base", "Default");
    *a.boss_deaths.entry("The Wall".to_string()).or_insert(0) += 2;
    let mut b = ArenaMetrics::default();
    *b.boss_deaths.entry("The Wall".to_string()).or_insert(0) += 3;
    *b.boss_deaths.entry("The Hook".to_string()).or_insert(0) += 1;
    a.merge_from(b);
    assert_eq!(a.boss_deaths.get("The Wall").copied(), Some(5));
    assert_eq!(a.boss_deaths.get("The Hook").copied(), Some(1));
    assert!(a.card_offers.is_empty());
}
