use super::*;
use balatro_core::pointer::POINTER_CARD_ENTITY_SLOTS;
use jackdaw_core::card::{Card, CostContext, Edition, EditionKind};
use jackdaw_core::game::LuaState;
use jackdaw_core::state::{PackState, Phase};

#[test]
fn stake_mixture_sampling_is_deterministic_and_weighted() {
    let mut env = HybridEnvCore::new(
        1,
        vec![(1, 0.30), (2, 0.10), (8, 0.60)],
        "HYBRID_STAKE_".to_string(),
        200,
        "v2",
        RewardConfig::default(),
        Vec::new(),
        NUM_MACRO_ACTIONS,
        false,
        false,
        TokenVersion::V7,
    )
    .expect("env init");
    let mut counts = std::collections::BTreeMap::new();
    for i in 0..1000 {
        let seed = format!("MIX_SEED_{i}");
        let stake = env.sample_stake(&seed);
        assert_eq!(stake, env.sample_stake(&seed));
        *counts.entry(stake).or_insert(0usize) += 1;
    }
    assert_eq!(counts.len(), 3, "all stakes in mixture must be sampled");
    assert!(*counts.get(&8).unwrap_or(&0) > *counts.get(&1).unwrap_or(&0));
    assert!(*counts.get(&1).unwrap_or(&0) > *counts.get(&2).unwrap_or(&0));
    // Reset applies the sampled stake to the live run.
    env.reset(Some(123)).expect("reset with stake mixture");
    let g = env.game.as_ref().expect("game");
    assert_eq!(g.gs.stake.round() as u8, env.current_stake);

    // Empty mixture always uses the fixed stake.
    let fixed = HybridEnvCore::new(
        1,
        Vec::new(),
        "HYBRID_FIXED_".to_string(),
        200,
        "v2",
        RewardConfig::default(),
        Vec::new(),
        NUM_MACRO_ACTIONS,
        false,
        false,
        TokenVersion::V7,
    )
    .expect("fixed env init");
    assert_eq!(fixed.sample_stake("ANY"), 1);
}

#[test]
fn unit_from_u64_uses_53_bit_mantissa_and_never_rounds_to_one() {
    assert_eq!(super::single::unit_from_u64(0), 0.0);
    assert_eq!(super::single::unit_from_u64(1 << 11), 2f64.powi(-53));
    let max_unit = super::single::unit_from_u64(u64::MAX);
    assert!(max_unit > 0.0 && max_unit < 1.0);
    assert_eq!(max_unit, 1.0 - 2f64.powi(-53));
    // Exact representable grid: no rounding loss for small integer multiples.
    for k in [0u64, 1, 7, 1024, (1 << 53) - 1] {
        let unit = super::single::unit_from_u64(k << 11);
        assert_eq!(unit, k as f64 / 9_007_199_254_740_992.0);
    }
}

#[test]
fn reset_queue_uses_explicit_seed_and_stake() {
    let mut env = HybridEnvCore::new(
        1,
        vec![(8, 1.0)],
        "Q_".to_string(),
        100,
        "pure_win",
        RewardConfig::default(),
        vec![],
        36,
        false,
        false,
        TokenVersion::V7,
    )
    .unwrap();
    env.reset_queue
        .lock()
        .unwrap()
        .push_back(ResetTask::new("QUEUED_SEED", 7));
    env.reset(None).unwrap();
    assert_eq!(env.current_run_seed, "QUEUED_SEED");
    assert_eq!(env.current_stake, 7);
    assert_eq!(env.game.as_ref().unwrap().gs.stake.round() as u8, 7);
    // Explicit `Some(seed)` bypasses the queue and leaves it intact.
    env.reset_queue
        .lock()
        .unwrap()
        .push_back(ResetTask::new("UNUSED", 5));
    env.reset(Some(4)).unwrap();
    assert_eq!(env.current_run_seed, "Q_4");
    assert_eq!(env.reset_queue.lock().unwrap().len(), 1);
}

#[test]
fn deck_mixture_sampling_is_deterministic_weighted_and_default_red_compatible() {
    let mut env = HybridEnvCore::new_with_back_fdr_and_decks(
        1,
        Vec::new(),
        "HYBRID_DECKMIX_".to_string(),
        200,
        "v2",
        RewardConfig::default(),
        Vec::new(),
        NUM_MACRO_ACTIONS,
        false,
        false,
        TokenVersion::V9AllDeck,
        Some(centers::B_RED),
        FdrConfig::default(),
        vec![
            (centers::B_RED, 0.30),
            (centers::B_BLUE, 0.10),
            (centers::B_PLASMA, 0.60),
        ],
    )
    .expect("deck mixture env");
    let mut counts = std::collections::BTreeMap::new();
    for i in 0..1000 {
        let seed = format!("DECKMIX_SEED_{i}");
        let deck = env.sample_deck(&seed);
        assert_eq!(
            deck,
            env.sample_deck(&seed),
            "deck sampling must be deterministic"
        );
        *counts.entry(deck).or_insert(0usize) += 1;
    }
    assert_eq!(counts.len(), 3, "all decks in mixture must be sampled");
    assert!(
        *counts.get(&centers::B_PLASMA).unwrap_or(&0) > *counts.get(&centers::B_RED).unwrap_or(&0)
    );
    assert!(
        *counts.get(&centers::B_RED).unwrap_or(&0) > *counts.get(&centers::B_BLUE).unwrap_or(&0)
    );

    // Reset uses the deterministic seed-hash deck selection.
    env.reset(Some(123)).expect("reset with deck mixture");
    let expected = env.sample_deck("HYBRID_DECKMIX_123");
    assert_eq!(env.current_back, expected);
    let game = env.game.as_ref().expect("game");
    assert_eq!(game.gs.back, expected);
    assert_eq!(env.snapshot.back, expected.key());

    // Empty mixture is 100% identical to the legacy fixed `back` path.
    let mut fixed = HybridEnvCore::new_with_back(
        1,
        Vec::new(),
        "HYBRID_DECKFIX_".to_string(),
        200,
        "v2",
        RewardConfig::default(),
        Vec::new(),
        NUM_MACRO_ACTIONS,
        false,
        false,
        TokenVersion::V9AllDeck,
        None,
    )
    .expect("fixed deck env");
    assert_eq!(fixed.sample_deck("ANY"), centers::B_RED);
    assert_eq!(fixed.sample_deck("ANY"), fixed.back);
    fixed.reset(Some(7)).expect("fixed reset");
    assert_eq!(fixed.current_back, centers::B_RED);
    assert_eq!(fixed.snapshot.back, "b_red");
    assert_eq!(fixed.deck_telemetry(), None);

    // Parse helper rejects unknown/challenge decks and filters non-positive weights.
    let parsed = parse_deck_mixture(vec![
        ("b_red".to_string(), 0.25),
        ("B_PLASMA".to_string(), 0.75),
        ("b_blue".to_string(), 0.0),
        ("b_magic".to_string(), f64::NAN),
    ])
    .expect("parse mixture");
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].0, centers::B_RED);
    assert_eq!(parsed[1].0, centers::B_PLASMA);
    assert!(parse_deck_mixture(vec![("b_challenge".to_string(), 1.0)]).is_err());
    assert!(parse_deck_mixture(vec![("not_a_deck".to_string(), 1.0)]).is_err());
}

#[test]
fn reset_queue_supports_optional_deck_and_preserves_seed_stake_semantics() {
    let mut env = HybridEnvCore::new_with_back_fdr_and_decks(
        1,
        Vec::new(),
        "Q_DECK_".to_string(),
        100,
        "pure_win",
        RewardConfig::default(),
        Vec::new(),
        NUM_MACRO_ACTIONS,
        false,
        false,
        TokenVersion::V9AllDeck,
        Some(centers::B_RED),
        FdrConfig::default(),
        vec![(centers::B_RED, 0.5), (centers::B_BLUE, 0.5)],
    )
    .expect("env");
    env.reset_queue
        .lock()
        .unwrap()
        .push_back(ResetTask::with_deck(
            "QUEUED_DECK_SEED",
            6,
            Some(centers::B_PLASMA),
        ));
    env.reset(None).expect("queued reset with deck");
    assert_eq!(env.current_run_seed, "QUEUED_DECK_SEED");
    assert_eq!(env.current_stake, 6);
    assert_eq!(env.current_back, centers::B_PLASMA);
    assert_eq!(env.snapshot.back, "b_plasma");
    assert_eq!(env.game.as_ref().unwrap().gs.back, centers::B_PLASMA);
    assert!(env.reset_queue.lock().unwrap().is_empty());

    // Deck None resolves deterministically from the run seed (mixture or fixed back).
    env.reset_queue
        .lock()
        .unwrap()
        .push_back(ResetTask::new("QUEUED_NODECK_SEED", 5));
    env.reset(None).expect("queued reset without deck");
    assert_eq!(env.current_run_seed, "QUEUED_NODECK_SEED");
    assert_eq!(env.current_stake, 5);
    assert_eq!(env.current_back, env.sample_deck("QUEUED_NODECK_SEED"));
    assert_eq!(env.snapshot.back, env.current_back.key());
    assert!(env.reset_queue.lock().unwrap().is_empty());
}

#[test]
fn step_outcome_and_steering_emit_deck_by_deck_stake_only_when_non_legacy() {
    // Non-default deck/mixture emits deck + by_deck_stake metadata.
    let mut env = HybridEnvCore::new_with_back_fdr_and_decks(
        1,
        Vec::new(),
        "OUT_DECK_".to_string(),
        0,
        "pure_win",
        RewardConfig::default(),
        Vec::new(),
        NUM_MACRO_ACTIONS,
        false,
        false,
        TokenVersion::V9AllDeck,
        Some(centers::B_RED),
        FdrConfig::default(),
        vec![(centers::B_PLASMA, 1.0)],
    )
    .expect("env");
    env.reset(Some(0)).expect("reset");
    let out = env.step(0, false).expect("step");
    assert!(out.truncated, "max_steps=0 truncates after one step");
    assert_eq!(out.episode_deck.as_deref(), Some("b_plasma"));
    assert!(out.steering.is_some());

    // Legacy default b_red single-deck run keeps metadata serialization unchanged.
    let mut legacy = HybridEnvCore::new(
        1,
        Vec::new(),
        "OUT_LEGACY_".to_string(),
        0,
        "pure_win",
        RewardConfig::default(),
        Vec::new(),
        NUM_MACRO_ACTIONS,
        false,
        false,
        TokenVersion::V9AllDeck,
    )
    .expect("legacy env");
    legacy.reset(Some(0)).expect("reset");
    let legacy_out = legacy.step(0, false).expect("step");
    assert!(legacy_out.truncated);
    assert_eq!(legacy_out.episode_deck, None);
    let legacy_ep = legacy_out.steering.as_ref().expect("steering");
    assert_eq!(legacy_ep.deck, None);

    let mut metrics = SteeringMetrics::default();
    metrics.observe(legacy_ep);
    let json_legacy = metrics.to_json();
    assert!(
        json_legacy.get("by_deck_stake").is_none(),
        "legacy default steering JSON must not gain empty new keys"
    );

    let ep = out.steering.as_ref().expect("steering");
    metrics.observe(ep);
    let value = metrics.to_json();
    let bucket = &value["by_deck_stake"]["b_plasma:s1"];
    assert_eq!(bucket["deck"], "b_plasma");
    assert_eq!(bucket["stake"], 1);
    assert_eq!(bucket["episodes"], 1);
    assert_eq!(bucket["wins"], 0);
    assert_eq!(bucket["losses"], 0);
    assert_eq!(bucket["truncated"], 1);
    assert_eq!(bucket["death_ante_buckets"]["ante_1_3"], 0);
}

#[test]
fn steering_metrics_splits_stake_buckets() {
    let mut metrics = SteeringMetrics::default();
    for (stake, won, ante) in [
        (1u8, true, 8u32),
        (1, false, 4),
        (2, false, 5),
        (7, true, 8),
        (8, false, 3),
    ] {
        let ep = SteeringEpisode {
            stake,
            won,
            ante,
            ..SteeringEpisode::default()
        };
        metrics.observe(&ep);
    }
    let v = metrics.to_json();
    let buckets = &v["by_stake_bucket"];
    assert_eq!(buckets["white_1"]["episodes"], 2);
    assert_eq!(buckets["white_1"]["wins"], 1);
    assert!((buckets["white_1"]["mean_ante"].as_f64().unwrap() - 6.0).abs() < 1e-9);
    assert_eq!(buckets["mid_2_7"]["episodes"], 2);
    assert_eq!(buckets["mid_2_7"]["wins"], 1);
    assert_eq!(buckets["gold_8"]["episodes"], 1);
    assert_eq!(buckets["gold_8"]["wins"], 0);
    assert!((buckets["gold_8"]["mean_ante"].as_f64().unwrap() - 3.0).abs() < 1e-9);
}

#[test]
fn vector_env_offsets_hard_seed_mix_per_rank() {
    let mut core = HybridVecEnvCore::new(
        4,
        1,
        1,
        Vec::new(),
        "P_".to_string(),
        200,
        "v2",
        RewardConfig::default(),
        vec![
            "A".to_string(),
            "B".to_string(),
            "C".to_string(),
            "D".to_string(),
        ],
        NUM_MACRO_ACTIONS,
        false,
        false,
        TokenVersion::V7,
    )
    .expect("vec env init");
    // Rank 0 replays a hard seed on episode 0, others fall through to normal seeds.
    assert_eq!(core.env_mut(0).next_run_seed(None), "A");
    assert_eq!(core.env_mut(1).next_run_seed(None), "P_W1_0");
    assert_eq!(core.env_mut(2).next_run_seed(None), "P_W2_0");
    assert_eq!(core.env_mut(3).next_run_seed(None), "P_W3_0");
    // Every rank has a distinct first hard-seed slot/seed.
    core.env_mut(0).episode_counter = 4;
    core.env_mut(1).episode_counter = 3;
    core.env_mut(2).episode_counter = 2;
    core.env_mut(3).episode_counter = 1;
    assert_eq!(core.env_mut(0).next_run_seed(None), "B");
    assert_eq!(core.env_mut(1).next_run_seed(None), "C");
    assert_eq!(core.env_mut(2).next_run_seed(None), "D");
    assert_eq!(core.env_mut(3).next_run_seed(None), "A");
    // Explicit seeds still bypass the hard-seed slot.
    core.env_mut(0).episode_counter = 4;
    assert_eq!(core.env_mut(0).next_run_seed(Some(7)), "P_W0_7");
}

#[test]
fn repairs_deadlocked_pack_after_step() {
    let mut env = HybridEnvCore::new(
        1,
        Vec::new(),
        "HYBRID_DEADLOCK_".to_string(),
        200,
        "v2",
        RewardConfig::default(),
        Vec::new(),
        NUM_MACRO_ACTIONS,
        false,
        false,
        TokenVersion::V7,
    )
    .expect("env init");
    env.reset(Some(0)).expect("reset");
    {
        let g = env.game.as_mut().expect("game");
        g.gs.areas.clear(AreaId::Hand);
        let ctx = CostContext::default();
        let card = Card::new(424242, centers::C_FAMILIAR, None, 0.0, &ctx);
        g.gs.areas.push(AreaId::PackCards, card);
        g.gs.phase = Phase::PackOpening;
        g.rt.state = LuaState::SpectralPack;
        g.rt.state_complete = true;
        g.gs.pack = Some(PackState {
            kind: "Spectral".to_string(),
            choices_remaining: 1.0,
            dealt: Vec::new(),
            return_phase: Phase::Shop,
        });
    }
    // Simulate the old buggy Shop-only fallback being executed in a deadlocked pack.
    let _ = env.step(19, false).expect("step");
    assert_ne!(env.snapshot.phase, PhaseKind::PackOpening);
    assert!(env.mask.can_next_round || env.mask.can_select_blind || env.mask.can_skip_pack);
    assert!(env.action_mask.iter().any(|&b| b));
}

#[test]
fn stop_on_win_only_ends_env_on_won_transition_when_enabled() {
    let make = |stop_on_win: bool| {
        let mut env = HybridEnvCore::new(
            1,
            Vec::new(),
            "HYBRID_STOPWIN_".to_string(),
            200,
            "v2",
            RewardConfig::default(),
            Vec::new(),
            NUM_MACRO_ACTIONS,
            stop_on_win,
            false,
            TokenVersion::V7,
        )
        .expect("env init");
        env.reset(Some(0)).expect("reset");
        // Force the engine's win flag on the live game while keeping phase != GameOver.
        let g = env.game.as_mut().expect("game");
        g.gs.won = true;
        assert_ne!(g.gs.phase, Phase::GameOver);
        env
    };

    // Flag off: a `won` flag alone must not terminate the episode (legacy endless behavior).
    let mut off = make(false);
    let out_off = off.step(3, false).expect("step off");
    assert!(!out_off.done, "flag off must keep legacy done semantics");
    assert!(out_off.won);

    // Flag on: the false -> true `won` transition terminates immediately and auto-resets.
    let mut on = make(true);
    let out_on = on.step(3, true).expect("step on");
    assert!(
        out_on.done,
        "stop_on_win must end episode on won transition"
    );
    assert!(out_on.won);
    assert!(!out_on.truncated);
    assert!(out_on.terminal_obs.is_some());
    // After auto-reset the fresh episode has `won = false` and is not done.
    let out_next = on.step(0, false).expect("step after reset");
    assert!(!out_next.done);
    assert!(!out_next.won);
}

fn env_at_selecting_hand(reward_mode: &str, seed: u64) -> HybridEnvCore {
    for offset in 0..50u64 {
        let mut env = HybridEnvCore::new(
            1,
            Vec::new(),
            "HYBRID_CARDMASK_".to_string(),
            500,
            reward_mode,
            RewardConfig::default(),
            Vec::new(),
            NUM_MACRO_ACTIONS,
            false,
            false,
            TokenVersion::V7,
        )
        .expect("env init");
        env.reset(Some(seed + offset)).expect("reset");
        if env.snapshot.phase == PhaseKind::BlindSelect {
            env.step(0, false).expect("select blind");
        }
        if env.snapshot.phase == PhaseKind::SelectingHand && env.snapshot.hand.len() >= 2 {
            return env;
        }
    }
    panic!("no seed reached SelectingHand");
}

fn hand_ids(env: &HybridEnvCore) -> Vec<u32> {
    env.snapshot.hand.iter().map(|c| c.sort_id).collect()
}

#[test]
fn card_mask_plays_and_discards_exact_indices() {
    // PlayHand with a non-solver single card index.
    let mut env = env_at_selecting_hand("v2", 0);
    let (solver_play_mask, _) = env.solver_card_masks();
    let chosen = (0..env.snapshot.hand.len())
        .find(|i| solver_play_mask & (1u32 << i) == 0)
        .unwrap_or(0);
    let mut expected = env.game.clone().expect("game clone");
    expected
        .step(&Action::PlayHand(vec![chosen]))
        .expect("reference play");
    let mut swaps = 0usize;
    let mut scratch = SolverScratch::default();
    let _ = advance_env_auto_steps(&mut expected, &mut swaps, &mut scratch);
    let expected_ids: Vec<u32> = extract_snapshot(&expected)
        .hand
        .iter()
        .map(|c| c.sort_id)
        .collect();
    let out = env
        .step_with_card_mask(3, 1u32 << chosen, false)
        .expect("card play");
    assert!(!out.refused);
    assert!(out.card_mask_attempt);
    assert!(!out.card_mask_fallback);
    assert_eq!(hand_ids(&env), expected_ids);

    // Discard with a non-solver single card index.
    let mut env = env_at_selecting_hand("v2", 1);
    let (_, solver_discard_mask) = env.solver_card_masks();
    let chosen = (0..env.snapshot.hand.len())
        .find(|i| solver_discard_mask & (1u32 << i) == 0)
        .unwrap_or(0);
    let mut expected = env.game.clone().expect("game clone");
    expected
        .step(&Action::Discard(vec![chosen]))
        .expect("reference discard");
    let mut swaps = 0usize;
    let mut scratch = SolverScratch::default();
    let _ = advance_env_auto_steps(&mut expected, &mut swaps, &mut scratch);
    let expected_ids: Vec<u32> = extract_snapshot(&expected)
        .hand
        .iter()
        .map(|c| c.sort_id)
        .collect();
    let out = env
        .step_with_card_mask(4, 1u32 << chosen, false)
        .expect("card discard");
    assert!(!out.refused);
    assert!(out.card_mask_attempt);
    assert!(!out.card_mask_fallback);
    assert_eq!(hand_ids(&env), expected_ids);
}

#[test]
fn card_mask_zero_matches_legacy_and_invalid_mask_falls_back() {
    let mut legacy = env_at_selecting_hand("v2", 7);
    let out_legacy = legacy.step(3, false).expect("legacy play");
    let mut zero = env_at_selecting_hand("v2", 7);
    let out_zero = zero.step_with_card_mask(3, 0, false).expect("zero mask");
    assert_eq!(out_zero.reward, out_legacy.reward);
    assert_eq!(zero.obs, legacy.obs);
    assert_eq!(hand_ids(&zero), hand_ids(&legacy));
    assert!(!out_zero.card_mask_attempt);
    assert!(!out_zero.card_mask_fallback);

    let mut bad = env_at_selecting_hand("v2", 7);
    let out_bad = bad
        .step_with_card_mask(3, 0x3F, false)
        .expect("invalid mask fallback");
    assert!(out_bad.card_mask_attempt);
    assert!(out_bad.card_mask_fallback);
    assert_eq!(out_bad.reward, out_legacy.reward);
    assert_eq!(bad.obs, legacy.obs);
    assert_eq!(hand_ids(&bad), hand_ids(&legacy));
}

#[test]
fn combat_candidates_slot0_matches_legacy_and_slots_are_deduped() {
    let mut env = env_at_selecting_hand("v2", 3);
    let (play, disc) = env.combat_candidates();
    let (solver_play_mask, solver_disc_mask) = env.solver_card_masks();

    assert!(play.play[0].valid);
    assert_eq!(play.play[0].mask, solver_play_mask);
    assert_eq!(play.play[0].feats[11], 1.0);
    assert!(play.play[0].feats[0] >= 0.0 && play.play[0].feats[0] <= 1.0);

    let mut seen_play = std::collections::BTreeSet::new();
    for cand in play.play {
        if cand.valid {
            assert_ne!(cand.mask, 0);
            assert!(cand.mask.count_ones() <= 5);
            assert_eq!(cand.mask & !((1u32 << env.snapshot.hand.len()) - 1), 0);
            assert!(seen_play.insert(cand.mask), "duplicate valid play mask");
            assert_eq!(cand.feats[11], 1.0);
            for &f in &cand.feats[..11] {
                assert!(f.is_finite());
            }
        } else {
            assert_eq!(cand.mask, 0);
            assert_eq!(cand.feats, [0.0; PLAY_CAND_FEAT_DIM]);
        }
    }

    // Discard slot 0 matches the legacy smart discard mask.
    let smart = smart_discard_indices(&env.snapshot, &env.mask, env.combat.as_ref());
    assert_eq!(disc.disc[0].mask, card_mask_from_indices(&smart));
    assert_eq!(disc.disc[0].mask, solver_disc_mask);
    if disc.disc[0].valid {
        assert_eq!(disc.disc[0].feats[7], 1.0);
    }
    let mut seen_disc = std::collections::BTreeSet::new();
    for cand in disc.disc {
        if cand.valid {
            assert_ne!(cand.mask, 0);
            assert!(cand.mask.count_ones() <= 5);
            assert!(seen_disc.insert(cand.mask), "duplicate valid discard mask");
            assert_eq!(cand.feats[7], 1.0);
            for &f in &cand.feats[..7] {
                assert!(f.is_finite());
            }
        } else {
            assert_eq!(cand.mask, 0);
            assert_eq!(cand.feats, [0.0; DISC_CAND_FEAT_DIM]);
        }
    }

    // Non-SelectingHand yields all-zero features/masks/validity.
    env.snapshot.phase = PhaseKind::Shop;
    let (play_off, disc_off) = env.combat_candidates();
    assert!(play_off.play.iter().all(|c| !c.valid && c.mask == 0));
    assert!(disc_off.disc.iter().all(|c| !c.valid && c.mask == 0));
}

#[test]
fn vec_env_write_combat_candidates_uses_worker_pool() {
    let mut core = HybridVecEnvCore::new(
        4,
        2,
        1,
        Vec::new(),
        "CAND_VEC_".to_string(),
        200,
        "v2",
        RewardConfig::default(),
        Vec::new(),
        NUM_MACRO_ACTIONS,
        false,
        false,
        TokenVersion::V7,
    )
    .expect("vec env init");
    let n = core.len();
    let mut pf = vec![0.0f32; n * K_PLAY * PLAY_CAND_FEAT_DIM];
    let mut pm = vec![0u32; n * K_PLAY];
    let mut pv = vec![0u8; n * K_PLAY];
    let mut df = vec![0.0f32; n * K_DISC * DISC_CAND_FEAT_DIM];
    let mut dm = vec![0u32; n * K_DISC];
    let mut dv = vec![0u8; n * K_DISC];
    core.write_combat_candidates_into(&mut pf, &mut pm, &mut pv, &mut df, &mut dm, &mut dv)
        .expect("write candidates");
    for row in 0..n {
        for k in 0..K_PLAY {
            let idx = row * K_PLAY + k;
            if pv[idx] != 0 {
                assert_ne!(pm[idx], 0);
                assert_eq!(pf[(idx) * PLAY_CAND_FEAT_DIM + 11], 1.0);
            } else {
                assert_eq!(pm[idx], 0);
                assert_eq!(
                    &pf[idx * PLAY_CAND_FEAT_DIM..(idx + 1) * PLAY_CAND_FEAT_DIM],
                    &[0.0f32; PLAY_CAND_FEAT_DIM][..]
                );
            }
        }
        for k in 0..K_DISC {
            let idx = row * K_DISC + k;
            if dv[idx] != 0 {
                assert_ne!(dm[idx], 0);
                assert_eq!(df[idx * DISC_CAND_FEAT_DIM + 7], 1.0);
            } else {
                assert_eq!(dm[idx], 0);
                assert_eq!(
                    &df[idx * DISC_CAND_FEAT_DIM..(idx + 1) * DISC_CAND_FEAT_DIM],
                    &[0.0f32; DISC_CAND_FEAT_DIM][..]
                );
            }
        }
    }
}

#[test]
fn vec_env_write_combat_subsets_uses_worker_pool() {
    let mut core = HybridVecEnvCore::new(
        4,
        2,
        1,
        Vec::new(),
        "SUBSET_VEC_".to_string(),
        200,
        "v2",
        RewardConfig::default(),
        Vec::new(),
        NUM_MACRO_ACTIONS,
        false,
        false,
        TokenVersion::V7,
    )
    .expect("vec env init");
    let n = core.len();
    let mut pm = vec![0u16; n * SUBSET_MAX];
    let mut pf = vec![0.0f32; n * SUBSET_MAX * SUBSET_FEAT_DIM];
    let mut pc = vec![-1i32; n];
    let mut dm = vec![0u16; n * SUBSET_MAX];
    let mut df = vec![0.0f32; n * SUBSET_MAX * SUBSET_FEAT_DIM];
    let mut dc = vec![-1i32; n];
    let (_, mut masks) = core.reset_all_vecs().expect("reset vecs");
    // Advance each env until at least one SelectingHand decision is present.
    for _ in 0..40 {
        core.write_combat_subsets_into(&mut pm, &mut pf, &mut pc, &mut dm, &mut df, &mut dc)
            .expect("write subsets");
        if pc.iter().any(|&c| c > 0) && dc.iter().any(|&c| c > 0) {
            break;
        }
        // Pick the first legal macro action from each env's current mask.
        let mut actions = vec![19usize; n];
        for row in 0..n {
            for m in 0..NUM_MACRO_ACTIONS {
                if masks[row * NUM_MACRO_ACTIONS + m] != 0 {
                    actions[row] = m;
                    break;
                }
            }
        }
        let (_, next_masks, _) = core.step_batch_vecs(&actions).expect("step");
        masks = next_masks;
    }
    assert!(pc.iter().all(|&c| (0..=SUBSET_MAX as i32).contains(&c)));
    assert!(dc.iter().all(|&c| (0..=SUBSET_MAX as i32).contains(&c)));
    assert!(pc.iter().any(|&c| c > 0));
    for row in 0..n {
        let c = pc[row] as usize;
        let d = dc[row] as usize;
        if c > 0 {
            let masks = &pm[row * SUBSET_MAX..row * SUBSET_MAX + c];
            assert!(masks.iter().all(|&m| m != 0));
            assert!(
                pm[row * SUBSET_MAX + c..(row + 1) * SUBSET_MAX]
                    .iter()
                    .all(|&m| m == 0)
            );
        }
        if d > 0 {
            let masks = &dm[row * SUBSET_MAX..row * SUBSET_MAX + d];
            assert!(masks.iter().all(|&m| m != 0));
            assert!(
                dm[row * SUBSET_MAX + d..(row + 1) * SUBSET_MAX]
                    .iter()
                    .all(|&m| m == 0)
            );
        }
    }
}

fn force_next_play_to_clear_blind(env: &mut HybridEnvCore) {
    let g = env.game.as_mut().expect("game");
    let blind_chips = g.gs.blind.as_ref().expect("active blind").chips;
    // Any positive scoring hand then clears the active blind on the next PlayHand.
    g.gs.chips = blind_chips;
}

/// Force the live game into a real Ante-8 Boss SelectingHand state so the next
/// PlayHand drives the vendor `end_round` path (which sets raw `gs.won = true`
/// before checking `game_over`). `losing=true` leaves the blind out of reach.
fn force_ante8_boss_state(env: &mut HybridEnvCore, losing: bool) {
    let mut g = env.game.take().expect("game");
    assert_eq!(g.gs.phase, Phase::SelectingHand);
    g.gs.round_resets.ante = 8.0;
    g.gs.win_ante = 8.0;
    g.gs.won = false;
    let boss_id = jackdaw_data::blind_by_key("bl_hook").expect("boss blind");
    let blind = g.gs.blind.as_mut().expect("active blind");
    blind.key = Some(boss_id);
    blind.boss = true;
    blind.disabled = false;
    blind.chips = if losing { 1_000_000.0 } else { 1.0 };
    g.gs.chips = 0.0;
    g.gs.current_round.hands_left = 1.0;
    ptr_resync_env(env, g);
}

#[test]
fn ante8_boss_defeat_is_classified_as_loss_across_reward_modes() {
    for mode in ["pure_win", "pure_progress_win", "convex_progress_win", "v1"] {
        let mut env = env_at_selecting_hand(mode, 0);
        force_ante8_boss_state(&mut env, true);
        let out = env
            .step_with_card_mask(3, 1, false)
            .expect("ante-8 boss loss step");
        assert!(!out.refused, "{mode}: refused: {:?}", out.refused_error);
        assert!(out.done, "{mode}: terminal loss must be done");
        assert!(
            !out.won,
            "{mode}: Ante-8 Boss defeat must not be a true win"
        );
        assert_eq!(out.ante, 8, "{mode}");
        let g = env.game.as_ref().expect("game");
        assert!(
            g.gs.won,
            "{mode}: raw vendor won flag mutation precondition"
        );
        assert_eq!(g.gs.phase, Phase::GameOver, "{mode}");
        assert!(!balatro_core::is_true_win(&g.gs), "{mode}");
        assert!(!env.snapshot.won, "{mode}: snapshot must not report won");
        assert!(
            out.reward < 0.5,
            "{mode}: Ante-8 loss must not pay any win bonus/credit, reward={}",
            out.reward
        );
        let steering = out.steering.expect("steering episode on termination");
        assert!(!steering.won, "{mode}: steering must classify as loss");
    }
}

#[test]
fn ante8_boss_defeat_applies_loss_penalty_not_win_bonus() {
    let mut env = env_at_selecting_hand("pure_win", 0);
    env.reward_config.loss_terminal_score_coef = 0.01;
    force_ante8_boss_state(&mut env, true);
    let out = env
        .step_with_card_mask(3, 1, false)
        .expect("ante-8 boss loss step");
    assert!(out.done);
    assert!(!out.won, "Ante-8 Boss defeat must not be won");
    assert!(
        out.reward < 0.0 && out.reward >= -0.01 - 1e-6,
        "terminal loss penalty path must apply without win bonus, reward={}",
        out.reward
    );
}

#[test]
fn ante8_boss_defeat_enqueues_fdr_snapshot_instead_of_discarding_as_win() {
    let cfg = FdrConfig {
        mix_ratio: 1.0,
        min_ante: 2,
        max_ante: 5,
        ring_cap: 8,
        max_replays: 2,
        weighted_selection: false,
    };
    let mut env = fdr_test_env(cfg, false);
    let _ = env.step(0, false).expect("select blind");
    assert_eq!(env.fdr_pending_ante(), Some(2));
    force_ante8_boss_state(&mut env, true);
    let out = env
        .step_with_card_mask(3, 1, false)
        .expect("fdr ante-8 boss loss step");
    assert!(out.done && !out.won);
    assert_eq!(
        env.fdr_ring_len(),
        1,
        "loss must enqueue the pending FDR snapshot"
    );
    assert_eq!(env.fdr_pending_ante(), None);
    let stats: serde_json::Value =
        serde_json::from_str(&env.fdr_stats_json()).expect("fdr stats json");
    assert_eq!(stats["discarded_wins"], 0);
    assert_eq!(stats["captured"], 1);
}

#[test]
fn ante8_genuine_boss_win_reports_true_win_and_pays_once() {
    for mode in ["pure_win", "pure_progress_win", "convex_progress_win"] {
        let mut env = env_at_selecting_hand(mode, 0);
        force_ante8_boss_state(&mut env, false);
        let prev_blind = env.snapshot.blind.as_ref().expect("active blind");
        let expected_clear = convex_progress_clear_reward(
            env.snapshot.ante,
            prev_blind.slot.as_deref(),
            prev_blind.is_boss,
        );
        let out = env
            .step_with_card_mask(3, 1, false)
            .expect("ante-8 boss win step");
        assert!(!out.refused, "{mode}: refused: {:?}", out.refused_error);
        assert!(out.won, "{mode}: genuine Ante-8 Boss win must be won");
        assert_eq!(out.ante, 9, "{mode}: genuine win must advance the ante");
        assert!(!out.done, "{mode}: non-stop_on_win run continues after win");
        let g = env.game.as_ref().expect("game");
        assert!(balatro_core::is_true_win(&g.gs), "{mode}");
        assert!(env.snapshot.won, "{mode}");
        match mode {
            "pure_win" => assert_eq!(out.reward, 1.0, "{mode}"),
            "pure_progress_win" => assert_eq!(out.reward, 1.03, "{mode}"),
            "convex_progress_win" => {
                assert!(
                    (f64::from(out.reward) - (expected_clear + 1.0)).abs() < 1e-6,
                    "{mode}: reward={} expected={}",
                    out.reward,
                    expected_clear + 1.0
                );
            }
            // Legacy branch is not asserted exactly; just verify no 100x win_bonus.
            _ => {}
        }
        // The next Endless step keeps the true-win classification but must not
        // pay the +1 win transition reward a second time.
        let next_action = env
            .action_mask
            .iter()
            .position(|&b| b)
            .expect("legal action after win");
        let next = env.step(next_action, false).expect("post-win step");
        assert!(
            next.won,
            "{mode}: true win remains true in Endless (ante 9 > win_ante 8)"
        );
        if mode == "pure_win" {
            assert_eq!(
                next.reward, 0.0,
                "{mode}: win bonus must be paid exactly once"
            );
        }
    }
}

#[test]
fn endless_loss_after_genuine_win_remains_true_win() {
    let mut env = env_at_selecting_hand("pure_win", 0);
    force_ante8_boss_state(&mut env, true);
    {
        let g = env.game.as_mut().expect("game");
        // Post-win Endless state: already won the run (raw flag true), now ante 9.
        g.gs.round_resets.ante = 9.0;
        g.gs.win_ante = 8.0;
        g.gs.won = true;
    }
    env.prev_won = true;
    let out = env
        .step_with_card_mask(3, 1, false)
        .expect("endless loss step");
    let g = env.game.as_ref().expect("game");
    assert_eq!(g.gs.phase, Phase::GameOver);
    assert!(g.gs.won);
    assert_eq!(g.gs.round_resets.ante, 9.0);
    assert!(balatro_core::is_true_win(&g.gs));
    assert!(out.done);
    assert!(out.won, "Endless loss after a genuine win stays a true win");
    assert_eq!(
        out.reward, 0.0,
        "no duplicate win bonus and no loss penalty on true-win terminal"
    );
}

#[test]
fn pure_progress_win_reward_pays_only_blind_clears_and_win() {
    // Blind clear: +0.03, with all v1/v2 shaping disabled.
    let mut env = env_at_selecting_hand("pure_progress_win", 0);
    force_next_play_to_clear_blind(&mut env);
    let clear = env.step(3, false).expect("blind clear step");
    assert!(!clear.refused);
    assert_eq!(clear.blinds_beaten, 1);
    assert!(!clear.won);
    assert_eq!(clear.reward, 0.03);
    assert_eq!(env.snapshot.phase, PhaseKind::Shop);

    // Shop purchase: 0.0 reward.
    let g = env.game.as_mut().expect("game");
    g.gs.dollars = 100.0;
    assert!(!g.gs.areas.shop_jokers().is_empty());
    let buy = env.step(6, false).expect("shop purchase");
    assert!(!buy.refused, "purchase refused: {:?}", buy.refused_error);
    assert_eq!(buy.reward, 0.0);

    // Planet use: 0.0 reward even though a hand level is gained.
    let mut planet_env = env_at_selecting_hand("pure_progress_win", 0);
    let levels_before = total_planet_levels_gained(planet_env.game.as_ref().expect("game"));
    let ctx = jackdaw_core::card::CostContext::default();
    let jupiter = Card::new(8801, centers::C_JUPITER, None, 0.0, &ctx);
    planet_env
        .game
        .as_mut()
        .expect("game")
        .gs
        .areas
        .push(AreaId::Consumables, jupiter);
    let used = planet_env.step(31, false).expect("planet use");
    assert!(
        !used.refused,
        "planet use refused: {:?}",
        used.refused_error
    );
    assert_eq!(used.reward, 0.0);
    assert!(total_planet_levels_gained(planet_env.game.as_ref().expect("game")) > levels_before);

    // Final-blind clear + Ante-8 win transition on the same step: +0.03 + 1.0.
    let mut win_env = env_at_selecting_hand("pure_progress_win", 0);
    force_next_play_to_clear_blind(&mut win_env);
    win_env.game.as_mut().expect("game").gs.won = true;
    let win = win_env.step(3, false).expect("winning step");
    assert!(!win.refused);
    assert_eq!(win.blinds_beaten, 1);
    assert!(win.won);
    assert_eq!(win.reward, 1.03);

    // Refused action still pays exactly -1.0.
    for seed in 0..50u64 {
        let mut bad = HybridEnvCore::new(
            1,
            Vec::new(),
            "HYBRID_PPUREWIN_REFUSED_".to_string(),
            500,
            "pure_progress_win",
            RewardConfig::default(),
            Vec::new(),
            NUM_MACRO_ACTIONS,
            false,
            false,
            TokenVersion::V7,
        )
        .expect("env init");
        bad.reset(Some(seed)).expect("reset");
        if bad.snapshot.phase == PhaseKind::BlindSelect {
            let refused = bad.step(4, false).expect("refused macro");
            assert!(refused.refused);
            assert_eq!(refused.reward, -1.0);
            return;
        }
    }
    panic!("no seed began at BlindSelect");
}

#[test]
fn convex_progress_win_reward_constants_and_partial_credit() {
    // (a) Sum over all 24 blind clears is approximately 0.2977.
    // (b) Antes 1-3 (blinds 1..=9) sum is below 0.02.
    let mut sum_all = 0.0;
    let mut sum_a1_a3 = 0.0;
    for b in 1..=24u32 {
        let ante = (b - 1) / 3 + 1;
        let slot = match (b - 1) % 3 {
            0 => "Small",
            1 => "Big",
            _ => "Boss",
        };
        let r = convex_progress_clear_reward(ante, Some(slot), slot == "Boss");
        sum_all += r;
        if b <= 9 {
            sum_a1_a3 += r;
        }
    }
    assert!((sum_all - 0.2977).abs() < 1e-3, "sum_all={sum_all}");
    assert!(sum_a1_a3 < 0.02, "sum_a1_a3={sum_a1_a3}");
    assert!((sum_a1_a3 - 0.0173).abs() < 1e-3, "sum_a1_a3={sum_a1_a3}");

    // (c) Partial loss credit is monotone non-decreasing in chips scored and
    // bounded by 0.95 * r_clear(b); zero when target/chips are non-positive.
    let ante = 4;
    let slot = Some("Boss");
    let r_clear = convex_progress_clear_reward(ante, slot, true);
    let target = 10_000.0;
    let mut prev = 0.0;
    for chips in [0.0, 1.0, 10.0, 100.0, 1000.0, 5000.0, 9999.0, 20000.0] {
        let r = convex_progress_partial_reward(ante, slot, true, target, chips);
        assert!(r >= prev, "chips={chips} r={r} prev={prev}");
        assert!(r <= 0.95 * r_clear + 1e-15, "chips={chips} r={r}");
        prev = r;
    }
    assert!(prev > 0.0);
    assert_eq!(
        convex_progress_partial_reward(ante, slot, true, 0.0, 100.0),
        0.0
    );
    assert_eq!(
        convex_progress_partial_reward(ante, slot, true, target, 0.0),
        0.0
    );
    let capped = convex_progress_partial_reward(ante, slot, true, target, target);
    assert!((capped - 0.95 * r_clear).abs() < 1e-12);
}

#[test]
fn convex_progress_win_reward_mode_pays_clear_win_and_loss_partial_only() {
    // Blind clear pays r_clear(b) only (no economy/joker shaping).
    let mut env = env_at_selecting_hand("convex_progress_win", 0);
    let prev_blind = env.snapshot.blind.as_ref().expect("active blind");
    let expected_clear = convex_progress_clear_reward(
        env.snapshot.ante,
        prev_blind.slot.as_deref(),
        prev_blind.is_boss,
    );
    force_next_play_to_clear_blind(&mut env);
    let clear = env.step(3, false).expect("blind clear step");
    assert!(!clear.refused);
    assert_eq!(clear.blinds_beaten, 1);
    assert!(!clear.won);
    assert!(
        (clear.reward as f64 - expected_clear).abs() < 1e-7,
        "reward={} expected={expected_clear}",
        clear.reward
    );
    assert_eq!(env.snapshot.phase, PhaseKind::Shop);

    // Shop purchase: 0.0 reward (zero economy heuristic).
    let g = env.game.as_mut().expect("game");
    g.gs.dollars = 100.0;
    assert!(!g.gs.areas.shop_jokers().is_empty());
    let buy = env.step(6, false).expect("shop purchase");
    assert!(!buy.refused, "purchase refused: {:?}", buy.refused_error);
    assert_eq!(buy.reward, 0.0);

    // Win transition pays blind-clear credit + 1.0.
    let mut win_env = env_at_selecting_hand("convex_progress_win", 0);
    let win_blind = win_env.snapshot.blind.as_ref().expect("active blind");
    let win_clear = convex_progress_clear_reward(
        win_env.snapshot.ante,
        win_blind.slot.as_deref(),
        win_blind.is_boss,
    );
    force_next_play_to_clear_blind(&mut win_env);
    win_env.game.as_mut().expect("game").gs.won = true;
    let win = win_env.step(3, false).expect("winning step");
    assert!(win.won);
    assert!(
        (win.reward as f64 - (win_clear + 1.0)).abs() < 1e-6,
        "reward={} expected={}",
        win.reward,
        win_clear + 1.0
    );

    // Loss termination pays only the log-scaled partial credit (<=0.95*r_clear).
    let mut loss_env = env_at_selecting_hand("convex_progress_win", 0);
    let loss_blind = loss_env.snapshot.blind.as_ref().expect("active blind");
    let loss_clear = convex_progress_clear_reward(
        loss_env.snapshot.ante,
        loss_blind.slot.as_deref(),
        loss_blind.is_boss,
    );
    {
        let g = loss_env.game.as_mut().expect("game");
        g.gs.chips = 0.0;
        g.gs.current_round.hands_left = 1.0;
    }
    let loss = loss_env
        .step_with_card_mask(3, 1, false)
        .expect("loss step");
    assert!(!loss.refused, "loss step refused: {:?}", loss.refused_error);
    assert!(!loss.won);
    assert!(loss.done, "expected game-over loss, reward={}", loss.reward);
    assert!(loss.reward >= 0.0);
    assert!((loss.reward as f64) <= 0.95 * loss_clear + 1e-9);
}

#[test]
fn loss_terminal_score_coef_opt_in_penalty_is_safe_and_terminal_only() {
    // Pure helper contract: -coef * (1 - clamp(chips/required, 0, 1)) in [-coef, 0].
    assert_eq!(loss_terminal_score_penalty(0.0, 100.0, 50.0), 0.0);
    assert_eq!(loss_terminal_score_penalty(0.01, 0.0, 50.0), -0.01);
    assert_eq!(loss_terminal_score_penalty(0.01, 100.0, -5.0), -0.01);
    assert_eq!(loss_terminal_score_penalty(0.01, 100.0, 0.0), -0.01);
    assert!((loss_terminal_score_penalty(0.01, 100.0, 50.0) + 0.005).abs() < 1e-12);
    assert!((loss_terminal_score_penalty(0.01, 100.0, 100.0) - 0.0).abs() < 1e-12);
    assert!((loss_terminal_score_penalty(0.01, 100.0, 150.0) - 0.0).abs() < 1e-12);

    let run_loss = |coef: f64| -> f32 {
        let mut env = env_at_selecting_hand("pure_win", 0);
        env.reward_config.loss_terminal_score_coef = coef;
        let g = env.game.as_mut().expect("game");
        if let Some(blind) = g.gs.blind.as_mut() {
            blind.chips = 1_000_000.0;
        }
        g.gs.chips = 0.0;
        g.gs.current_round.hands_left = 1.0;
        let out = env
            .step_with_card_mask(3, 1, false)
            .expect("terminal loss step");
        assert!(!out.refused, "loss step refused: {:?}", out.refused_error);
        assert!(!out.won);
        assert!(out.done, "expected terminal loss");
        out.reward
    };
    let off_reward = run_loss(0.0);
    assert_eq!(
        off_reward, 0.0,
        "default OFF must keep pure_win loss reward 0"
    );
    let on_reward = run_loss(0.01);
    assert!(on_reward < 0.0, "coef=0.01 loss penalty must be negative");
    assert!(
        on_reward >= -0.01 - 1e-6,
        "coef=0.01 loss penalty must be >= -coef, got {on_reward}"
    );

    // Win remains exactly +1.0 even with coef enabled.
    let mut win_env = env_at_selecting_hand("pure_win", 0);
    win_env.reward_config.loss_terminal_score_coef = 0.01;
    win_env.game.as_mut().expect("game").gs.won = true;
    let out_win = win_env
        .step_with_card_mask(3, 1, false)
        .expect("winning step");
    assert!(out_win.won);
    assert_eq!(out_win.reward, 1.0);

    // Non-terminal step remains 0.0.
    let mut mid = env_at_selecting_hand("pure_win", 0);
    mid.reward_config.loss_terminal_score_coef = 0.01;
    let mid_out = mid
        .step_with_card_mask(3, 1, false)
        .expect("non-terminal step");
    assert!(!mid_out.done);
    assert_eq!(mid_out.reward, 0.0);

    // Refused action keeps exactly -1.0 even with coef enabled (distinct from loss penalty).
    for seed in 0..50u64 {
        let mut bad = HybridEnvCore::new(
            1,
            Vec::new(),
            "HYBRID_PUREWIN_COEF_REFUSED_".to_string(),
            500,
            "pure_win",
            RewardConfig {
                loss_terminal_score_coef: 0.01,
                ..RewardConfig::default()
            },
            Vec::new(),
            NUM_MACRO_ACTIONS,
            false,
            false,
            TokenVersion::V7,
        )
        .expect("env init");
        bad.reset(Some(seed)).expect("reset");
        if bad.snapshot.phase == PhaseKind::BlindSelect {
            let refused = bad.step(4, false).expect("refused macro");
            assert!(refused.refused);
            assert_eq!(refused.reward, -1.0);
            return;
        }
    }
    panic!("no seed began at BlindSelect");
}

#[test]
fn pure_win_reward_only_pays_on_win_transition() {
    let mut env = env_at_selecting_hand("pure_win", 0);
    let out = env
        .step_with_card_mask(3, 1, false)
        .expect("pure win non-win step");
    assert!(!out.won);
    assert_eq!(out.reward, 0.0);

    let mut win_env = env_at_selecting_hand("pure_win", 0);
    win_env.game.as_mut().expect("game").gs.won = true;
    let out_win = win_env
        .step_with_card_mask(3, 1, false)
        .expect("pure win win step");
    assert!(out_win.won);
    assert_eq!(out_win.reward, 1.0);

    // Illegal action keeps the -1.0 refusal penalty.
    for seed in 0..50u64 {
        let mut bad = HybridEnvCore::new(
            1,
            Vec::new(),
            "HYBRID_PUREWIN_REFUSED_".to_string(),
            500,
            "pure_win",
            RewardConfig::default(),
            Vec::new(),
            NUM_MACRO_ACTIONS,
            false,
            false,
            TokenVersion::V7,
        )
        .expect("env init");
        bad.reset(Some(seed)).expect("reset");
        if bad.snapshot.phase == PhaseKind::BlindSelect {
            let refused = bad.step(4, false).expect("refused macro");
            assert!(refused.refused);
            assert_eq!(refused.reward, -1.0);
            return;
        }
    }
    panic!("no seed began at BlindSelect");
}

#[test]
fn optimize_order_false_preserves_legacy_and_true_completes_episodes() {
    let run = |optimize_order: bool| -> (Vec<u8>, Vec<u32>, usize, usize, i64) {
        let mut env = HybridEnvCore::new(
            1,
            Vec::new(),
            "HYBRID_ORDER_".to_string(),
            80,
            "convex_progress_win",
            RewardConfig::default(),
            Vec::new(),
            NUM_MACRO_ACTIONS,
            false,
            optimize_order,
            TokenVersion::V7,
        )
        .expect("env init");
        env.reset(Some(0)).expect("reset");
        let mut refused = 0usize;
        let mut ended = 0usize;
        let mut ante_sum = 0i64;
        let mut obs_fingerprint = Vec::with_capacity(64);
        let mut mask_fingerprint = Vec::with_capacity(64);
        for step_idx in 0..120 {
            let action = [3usize, 2, 0, 19, 1, 4]
                .into_iter()
                .find(|&a| env.action_mask.get(a).copied().unwrap_or(false))
                .unwrap_or_else(|| env.action_mask.iter().position(|&b| b).unwrap_or(0));
            let out = env.step(action, true).expect("step");
            if out.refused {
                refused += 1;
            }
            if out.done || out.truncated {
                ended += 1;
            }
            ante_sum += i64::from(out.ante);
            if step_idx < 8 {
                obs_fingerprint.push((env.obs[0] * 1000.0) as i32 as u8);
                mask_fingerprint.push(env.action_mask.iter().enumerate().fold(
                    0u32,
                    |acc, (i, &b)| {
                        if b { acc | (1u32 << (i % 32)) } else { acc }
                    },
                ));
            }
        }
        (obs_fingerprint, mask_fingerprint, refused, ended, ante_sum)
    };

    let a = run(false);
    let b = run(false);
    assert_eq!(
        a, b,
        "optimize_order=false must preserve deterministic legacy behavior"
    );
    assert_eq!(a.2, 0, "legacy run must not refuse actions");

    let c = run(true);
    assert_eq!(c.2, 0, "optimize_order=true must not refuse actions");
    assert!(
        c.3 > 0,
        "optimize_order=true must complete or truncate episodes"
    );
    // Determinism under optimize_order=true.
    let d = run(true);
    assert_eq!(c, d, "optimize_order=true must be deterministic");

    // Direct PlayHand path with optimize_order=true exercises the execution-time
    // swap + sort/dedup path without refusals.
    let mut found = None;
    for offset in 0..50u64 {
        let mut env = HybridEnvCore::new(
            1,
            Vec::new(),
            "HYBRID_ORDER_CARDMASK_".to_string(),
            500,
            "convex_progress_win",
            RewardConfig::default(),
            Vec::new(),
            NUM_MACRO_ACTIONS,
            false,
            true,
            TokenVersion::V7,
        )
        .expect("env init");
        env.reset(Some(offset)).expect("reset");
        if env.snapshot.phase == PhaseKind::BlindSelect {
            env.step(0, false).expect("select blind");
        }
        if env.snapshot.phase == PhaseKind::SelectingHand && env.snapshot.hand.len() >= 2 {
            found = Some(env);
            break;
        }
    }
    let mut env = found.expect("no seed reached SelectingHand");
    let out_mask = env
        .step_with_card_mask(3, 1, false)
        .expect("optimized card-mask play step");
    assert!(
        !out_mask.refused,
        "optimized card-mask play refused: {:?}",
        out_mask.refused_error
    );
}

fn ptr_fixture_env() -> HybridEnvCore {
    HybridEnvCore::new(
        1,
        Vec::new(),
        "HYBRID_PTR_FIX_".to_string(),
        500,
        "v2",
        RewardConfig::default(),
        Vec::new(),
        NUM_MACRO_ACTIONS,
        false,
        false,
        TokenVersion::V7,
    )
    .expect("env init")
}

fn ptr_card(id: u32, center: jackdaw_data::CenterId) -> Card {
    Card::new(id, center, None, 0.0, &CostContext::default())
}

fn ptr_run_game(seed: &str) -> Game {
    Game::new_run(&RunSpec {
        back: centers::B_RED,
        stake: 1,
        seed: seed.to_string(),
        challenge: None,
    })
    .expect("run")
}

fn ptr_selecting_hand_game(seed: &str) -> Game {
    let mut g = ptr_run_game(seed);
    g.step(&Action::SelectBlind).expect("select blind");
    g
}

fn ptr_normalize(game: &Game) -> Game {
    Game::from_state(game.gs.clone())
}

/// Recompute every cached field of a `HybridEnvCore` from a fresh fixture `Game` so isolated
/// pointer tests can step hand-built states without going through episode reset.
fn ptr_resync_env(env: &mut HybridEnvCore, game: Game) {
    let token_version = env.token_version;
    let num_macro_actions = env.num_macro_actions;
    let snap = extract_snapshot(&game);
    let (mask, pointer_mask) = balatro_core::extract_action_mask_and_pointer_mask(&game);
    let (obs, amask) = encode_hybrid_obs_and_mask(&snap, &mask, None, num_macro_actions);
    let boss_impact = estimate_boss_impact(&snap);
    let physics_hint = if token_version.uses_v8_layout() {
        Some(compute_physics_hint_cached(&game, &mut env.physics_cache))
    } else {
        None
    };
    let token = encode_entity_tokens_for(
        token_version,
        &snap,
        None,
        Some(&boss_impact),
        physics_hint.as_ref(),
    );
    let privileged = privileged_vec(&game);
    let blind_chips = snap.blind_chips.max(1.0);
    let prev_ante = (game.gs.round_resets.ante.max(1.0)) as u32;
    let prev_planet_levels = total_planet_levels_gained(&game);
    let prev_chip_ratio = (snap.chips / blind_chips).min(1.0);
    let prev_won = game.gs.won;
    env.prev_blinds = 0;
    env.prev_ante = prev_ante;
    env.prev_planet_levels = prev_planet_levels;
    env.prev_chip_ratio = prev_chip_ratio;
    env.prev_won = prev_won;
    env.last_phase = Some(snap.phase);
    env.obs = obs;
    env.action_mask = amask;
    env.token = token;
    env.privileged = privileged;
    env.snapshot = snap;
    env.mask = mask;
    env.pointer_mask = pointer_mask;
    env.combat = None;
    env.play_candidates = CombatCandidates::default();
    env.play_subsets = PlaySubsets::default();
    env.game = Some(game);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PtrMapping {
    action_type: usize,
    entity_slot: usize,
    target_mask: u32,
    has_targets: bool,
}

fn ptr_has_entity_stage(action_type: usize) -> bool {
    matches!(
        action_type,
        POINTER_ACT_BUY_SHOP_ITEM
            | POINTER_ACT_BUY_AND_USE_SHOP_ITEM
            | POINTER_ACT_BUY_VOUCHER
            | POINTER_ACT_BUY_PACK
            | POINTER_ACT_PICK_PACK_ITEM
            | POINTER_ACT_SELL_JOKER
            | POINTER_ACT_SELL_CONSUMABLE
            | POINTER_ACT_USE_CONSUMABLE
    )
}

/// Map one engine legal action to its pointer-head `(action_type, entity_token_slot,
/// card_target_mask, has_card_targets)` representation. Swap/sort actions belong to the
/// legacy macro space only and return `None`.
fn ptr_map_legal_action(
    action: &Action,
    shop_items: usize,
    shop_vouchers: usize,
) -> Option<PtrMapping> {
    let target_bits = |targets: &Option<Vec<usize>>| -> (u32, bool) {
        match targets {
            Some(v) => (v.iter().fold(0u32, |m, &i| m | (1u32 << i)), true),
            None => (0, false),
        }
    };
    Some(match action {
        Action::SelectBlind => PtrMapping {
            action_type: POINTER_ACT_SELECT_BLIND,
            entity_slot: 0,
            target_mask: 0,
            has_targets: false,
        },
        Action::SkipBlind => PtrMapping {
            action_type: POINTER_ACT_SKIP_BLIND,
            entity_slot: 0,
            target_mask: 0,
            has_targets: false,
        },
        Action::CashOut => PtrMapping {
            action_type: POINTER_ACT_CASH_OUT,
            entity_slot: 0,
            target_mask: 0,
            has_targets: false,
        },
        Action::PlayHand(_) => PtrMapping {
            action_type: POINTER_ACT_PLAY_SUBSET,
            entity_slot: 0,
            target_mask: 0,
            has_targets: false,
        },
        Action::Discard(_) => PtrMapping {
            action_type: POINTER_ACT_DISCARD_SUBSET,
            entity_slot: 0,
            target_mask: 0,
            has_targets: false,
        },
        Action::BuyCard(index) => PtrMapping {
            action_type: POINTER_ACT_BUY_SHOP_ITEM,
            entity_slot: POINTER_SHOP_TOKEN_START + index,
            target_mask: 0,
            has_targets: false,
        },
        Action::BuyAndUse { index, targets } => PtrMapping {
            action_type: POINTER_ACT_BUY_AND_USE_SHOP_ITEM,
            entity_slot: POINTER_SHOP_TOKEN_START + index,
            target_mask: target_bits(targets).0,
            has_targets: targets.is_some(),
        },
        Action::RedeemVoucher(index) => PtrMapping {
            action_type: POINTER_ACT_BUY_VOUCHER,
            entity_slot: POINTER_SHOP_TOKEN_START + shop_items + index,
            target_mask: 0,
            has_targets: false,
        },
        Action::OpenBooster(index) => PtrMapping {
            action_type: POINTER_ACT_BUY_PACK,
            entity_slot: POINTER_SHOP_TOKEN_START + shop_items + shop_vouchers + index,
            target_mask: 0,
            has_targets: false,
        },
        Action::Reroll => PtrMapping {
            action_type: POINTER_ACT_REROLL_SHOP,
            entity_slot: 0,
            target_mask: 0,
            has_targets: false,
        },
        Action::NextRound => PtrMapping {
            action_type: POINTER_ACT_NEXT_ROUND,
            entity_slot: 0,
            target_mask: 0,
            has_targets: false,
        },
        Action::PickPackCard { index, targets } => {
            let (target_mask, has_targets) = target_bits(targets);
            PtrMapping {
                action_type: POINTER_ACT_PICK_PACK_ITEM,
                entity_slot: POINTER_PACK_TOKEN_START + index,
                target_mask,
                has_targets,
            }
        }
        Action::SkipPack => PtrMapping {
            action_type: POINTER_ACT_SKIP_PACK,
            entity_slot: 0,
            target_mask: 0,
            has_targets: false,
        },
        Action::SellCard { area, index } => match area {
            AreaId::Jokers => PtrMapping {
                action_type: POINTER_ACT_SELL_JOKER,
                entity_slot: POINTER_JOKER_TOKEN_START + index,
                target_mask: 0,
                has_targets: false,
            },
            AreaId::Consumables => PtrMapping {
                action_type: POINTER_ACT_SELL_CONSUMABLE,
                entity_slot: POINTER_CONSUMABLE_TOKEN_START + index,
                target_mask: 0,
                has_targets: false,
            },
            _ => return None,
        },
        Action::UseConsumable { index, targets } => {
            let (target_mask, has_targets) = target_bits(targets);
            PtrMapping {
                action_type: POINTER_ACT_USE_CONSUMABLE,
                entity_slot: POINTER_CONSUMABLE_TOKEN_START + index,
                target_mask,
                has_targets,
            }
        }
        Action::RerollBoss => PtrMapping {
            action_type: POINTER_ACT_REROLL_BOSS,
            entity_slot: 0,
            target_mask: 0,
            has_targets: false,
        },
        Action::SortHand(_)
        | Action::SwapHandLeft(_)
        | Action::SwapHandRight(_)
        | Action::SwapJokersLeft(_)
        | Action::SwapJokersRight(_) => return None,
    })
}

fn ptr_legal_types(fixture: &Game) -> std::collections::BTreeSet<usize> {
    let shop_items = fixture.gs.areas.shop_jokers().len();
    let shop_vouchers = fixture.gs.areas.shop_vouchers().len();
    fixture
        .legal_actions()
        .iter()
        .filter_map(|a| ptr_map_legal_action(a, shop_items, shop_vouchers).map(|m| m.action_type))
        .collect()
}

/// Bidirectional P2 mapping check: every non-swap engine legal action maps to an allowed
/// `(action_type, entity_slot, target_mask)` and every pointer mask/metadata bit is backed by
/// a legal engine action. Each mapped decision is then executed on a fresh fixture build.
fn ptr_check_mapping(fixture: &Game, env: &mut HybridEnvCore) {
    let legal = fixture.legal_actions();
    let shop_items = fixture.gs.areas.shop_jokers().len();
    let shop_vouchers = fixture.gs.areas.shop_vouchers().len();
    ptr_resync_env(env, fixture.clone());
    let pm = env.pointer_mask().clone();
    let mut mapped: Vec<PtrMapping> = Vec::new();
    for action in &legal {
        let Some(m) = ptr_map_legal_action(action, shop_items, shop_vouchers) else {
            continue;
        };
        mapped.push(m);
        assert!(
            pm.allows_action_type(m.action_type),
            "action type {} not allowed for {action:?}",
            m.action_type
        );
        assert!(
            !m.has_targets || pointer_card_entity_index(m.entity_slot).is_some(),
            "targeted legal action {action:?} maps to non-card entity slot {}",
            m.entity_slot
        );
        if ptr_has_entity_stage(m.action_type) {
            assert!(
                pm.allows_entity(m.action_type, m.entity_slot),
                "entity slot {} not allowed for {action:?}",
                m.entity_slot
            );
        } else {
            assert_eq!(m.entity_slot, 0, "non-entity action {action:?}");
            assert_eq!(
                pm.entity_mask[m.action_type], 0,
                "action type {} must not carry entity bits",
                m.action_type
            );
        }
    }
    // Reverse direction: no pointer mask bit lacks a legal engine action.
    for action_type in 0..NUM_POINTER_ACTION_TYPES {
        if pm.allows_action_type(action_type) {
            assert!(
                mapped.iter().any(|m| m.action_type == action_type),
                "action type {action_type} mask bit has no legal engine action"
            );
        } else {
            assert!(
                !mapped.iter().any(|m| m.action_type == action_type),
                "legal engine action maps to disallowed action type {action_type}"
            );
        }
        if ptr_has_entity_stage(action_type) {
            let mut bits = pm.entity_mask[action_type];
            while bits != 0 {
                let slot = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                assert!(
                    mapped
                        .iter()
                        .any(|m| { m.action_type == action_type && m.entity_slot == slot }),
                    "entity slot {slot} bit for action type {action_type} has no legal action"
                );
            }
        } else {
            assert_eq!(
                pm.entity_mask[action_type], 0,
                "action type {action_type} should not have entity bits"
            );
        }
    }
    // Card-target metadata is populated exactly for card entities with targeted legal actions.
    for &slot in POINTER_CARD_ENTITY_SLOTS.iter() {
        let meta_idx = pointer_card_entity_index(slot).expect("card entity slot");
        let active_actions: Vec<&PtrMapping> = mapped
            .iter()
            .filter(|m| m.entity_slot == slot && m.has_targets)
            .collect();
        if active_actions.is_empty() {
            assert_eq!(
                pm.card_active[meta_idx], 0,
                "card_active set for slot {slot} without a targeted legal action"
            );
            assert_eq!(pm.card_allowed_mask[meta_idx], 0);
            assert_eq!(pm.card_min[meta_idx], 0);
            assert_eq!(pm.card_max[meta_idx], 0);
            assert_eq!(pm.card_forced_mask[meta_idx], 0);
        } else {
            assert_eq!(
                pm.card_active[meta_idx], 1,
                "targeted legal action on slot {slot} without card_active"
            );
            let hand_len = fixture.gs.areas.hand().len().min(16);
            let all_hand = if hand_len == 0 {
                0
            } else {
                (1u32 << hand_len) - 1
            };
            let allowed = pm.card_allowed_mask[meta_idx];
            assert_eq!(
                allowed & !all_hand,
                0,
                "allowed mask escapes hand for slot {slot}"
            );
            assert_ne!(allowed, 0, "active slot {slot} has no allowed hand card");
            let min_k = pm.card_min[meta_idx] as usize;
            let max_k = pm.card_max[meta_idx] as usize;
            assert!(min_k >= 1 && min_k <= max_k && max_k <= 5);
            let forced = pm.card_forced_mask[meta_idx];
            assert_eq!(
                forced & !allowed,
                0,
                "forced bit outside allowed for slot {slot}"
            );
            for m in &active_actions {
                let chosen = m.target_mask.count_ones() as usize;
                assert!(
                    min_k <= chosen && chosen <= max_k,
                    "legal targets {m:?} outside {min_k}..={max_k} for slot {slot}"
                );
                assert_eq!(
                    m.target_mask & !allowed,
                    0,
                    "legal targets {m:?} escape allowed mask for slot {slot}"
                );
            }
        }
    }
    // Execute every mapped pointer decision on a fresh fixture; none may be refused or strand
    // the run.
    for m in &mapped {
        ptr_resync_env(env, fixture.clone());
        let out = env
            .step_pointer(m.action_type, m.entity_slot, 0, m.target_mask, false)
            .expect("pointer step");
        assert!(
            !out.refused,
            "pointer decision {m:?} refused: {:?}",
            out.refused_error
        );
        assert_ne!(
            env.snapshot.phase,
            PhaseKind::GameOver,
            "pointer decision {m:?} ended the run unexpectedly"
        );
    }
}

#[test]
fn pointer_mapping_covers_engine_legal_actions_across_phases() {
    let mut env = ptr_fixture_env();

    // BlindSelect: skip/select, Retcon boss reroll, joker/consumable sales, planet use.
    let mut g = ptr_run_game("HYBRID_PTR_MAP_BLIND");
    g.gs.dollars = 100.0;
    g.gs.sets.used_vouchers.insert(centers::V_RETCON);
    g.gs.areas
        .push(AreaId::Jokers, ptr_card(7001, centers::J_JOKER));
    g.gs.areas
        .push(AreaId::Jokers, ptr_card(7002, centers::J_GREEDY_JOKER));
    g.gs.areas
        .push(AreaId::Consumables, ptr_card(7003, centers::C_JUPITER));
    g.gs.areas
        .push(AreaId::Consumables, ptr_card(7004, centers::C_STRENGTH));
    let blind_fixture = ptr_normalize(&g);
    let types = ptr_legal_types(&blind_fixture);
    for needed in [
        POINTER_ACT_SELECT_BLIND,
        POINTER_ACT_SKIP_BLIND,
        POINTER_ACT_REROLL_BOSS,
        POINTER_ACT_SELL_JOKER,
        POINTER_ACT_SELL_CONSUMABLE,
        POINTER_ACT_USE_CONSUMABLE,
    ] {
        assert!(
            types.contains(&needed),
            "BlindSelect fixture missing type {needed}"
        );
    }
    ptr_check_mapping(&blind_fixture, &mut env);

    // SelectingHand: play/discard subsets, sales, targeted + non-targeted consumables.
    let mut g = ptr_selecting_hand_game("HYBRID_PTR_MAP_HAND");
    assert!(g.gs.areas.hand().len() >= 2);
    g.gs.areas
        .push(AreaId::Jokers, ptr_card(7101, centers::J_JOKER));
    g.gs.areas
        .push(AreaId::Jokers, ptr_card(7102, centers::J_GREEDY_JOKER));
    g.gs.areas
        .push(AreaId::Consumables, ptr_card(7103, centers::C_JUPITER));
    g.gs.areas
        .push(AreaId::Consumables, ptr_card(7104, centers::C_STRENGTH));
    let hand_fixture = ptr_normalize(&g);
    let types = ptr_legal_types(&hand_fixture);
    for needed in [
        POINTER_ACT_PLAY_SUBSET,
        POINTER_ACT_DISCARD_SUBSET,
        POINTER_ACT_SELL_JOKER,
        POINTER_ACT_SELL_CONSUMABLE,
        POINTER_ACT_USE_CONSUMABLE,
    ] {
        assert!(
            types.contains(&needed),
            "SelectingHand fixture missing type {needed}"
        );
    }
    ptr_check_mapping(&hand_fixture, &mut env);

    // RoundEval: cash out, sales, no-target planet use.
    let mut g = ptr_selecting_hand_game("HYBRID_PTR_MAP_EVAL");
    g.gs.phase = Phase::RoundEval;
    g.gs.areas
        .push(AreaId::Jokers, ptr_card(7201, centers::J_JOKER));
    g.gs.areas
        .push(AreaId::Consumables, ptr_card(7202, centers::C_JUPITER));
    let eval_fixture = ptr_normalize(&g);
    let types = ptr_legal_types(&eval_fixture);
    for needed in [
        POINTER_ACT_CASH_OUT,
        POINTER_ACT_SELL_JOKER,
        POINTER_ACT_SELL_CONSUMABLE,
        POINTER_ACT_USE_CONSUMABLE,
    ] {
        assert!(
            types.contains(&needed),
            "RoundEval fixture missing type {needed}"
        );
    }
    ptr_check_mapping(&eval_fixture, &mut env);

    // Shop: buy, buy-and-use, voucher, booster, reroll, next round, sales, planet use.
    let mut g = ptr_selecting_hand_game("HYBRID_PTR_MAP_SHOP");
    g.gs.phase = Phase::Shop;
    g.gs.dollars = 100.0;
    g.gs.areas
        .push(AreaId::ShopJokers, ptr_card(7301, centers::J_JOKER));
    g.gs.areas
        .push(AreaId::ShopJokers, ptr_card(7302, centers::C_JUPITER));
    g.gs.areas
        .push(AreaId::ShopVouchers, ptr_card(7303, centers::V_HONE));
    g.gs.areas.push(
        AreaId::ShopBooster,
        ptr_card(7304, centers::P_ARCANA_NORMAL_1),
    );
    g.gs.areas
        .push(AreaId::Jokers, ptr_card(7305, centers::J_JOKER));
    g.gs.areas
        .push(AreaId::Consumables, ptr_card(7306, centers::C_JUPITER));
    let shop_fixture = ptr_normalize(&g);
    let types = ptr_legal_types(&shop_fixture);
    for needed in [
        POINTER_ACT_BUY_SHOP_ITEM,
        POINTER_ACT_BUY_AND_USE_SHOP_ITEM,
        POINTER_ACT_BUY_VOUCHER,
        POINTER_ACT_BUY_PACK,
        POINTER_ACT_REROLL_SHOP,
        POINTER_ACT_NEXT_ROUND,
        POINTER_ACT_SELL_JOKER,
        POINTER_ACT_SELL_CONSUMABLE,
        POINTER_ACT_USE_CONSUMABLE,
    ] {
        assert!(
            types.contains(&needed),
            "Shop fixture missing type {needed}"
        );
    }
    ptr_check_mapping(&shop_fixture, &mut env);

    // PackOpening: targeted pack cards (Strength/Tower/Aura), Joker, skip, held consumables.
    let mut g = ptr_selecting_hand_game("HYBRID_PTR_MAP_PACK");
    g.gs.phase = Phase::PackOpening;
    g.gs.pack = Some(PackState {
        kind: "Arcana".to_string(),
        choices_remaining: 1.0,
        dealt: Vec::new(),
        return_phase: Phase::Shop,
    });
    g.gs.areas
        .push(AreaId::PackCards, ptr_card(7401, centers::C_STRENGTH));
    g.gs.areas
        .push(AreaId::PackCards, ptr_card(7402, centers::C_TOWER));
    g.gs.areas
        .push(AreaId::PackCards, ptr_card(7403, centers::J_JOKER));
    g.gs.areas
        .push(AreaId::PackCards, ptr_card(7404, centers::C_AURA));
    g.gs.areas
        .push(AreaId::Jokers, ptr_card(7405, centers::J_JOKER));
    g.gs.areas
        .push(AreaId::Jokers, ptr_card(7406, centers::J_GREEDY_JOKER));
    g.gs.areas
        .push(AreaId::Consumables, ptr_card(7407, centers::C_JUPITER));
    g.gs.areas
        .push(AreaId::Consumables, ptr_card(7408, centers::C_STRENGTH));
    let pack_fixture = ptr_normalize(&g);
    let types = ptr_legal_types(&pack_fixture);
    for needed in [
        POINTER_ACT_PICK_PACK_ITEM,
        POINTER_ACT_SKIP_PACK,
        POINTER_ACT_SELL_JOKER,
        POINTER_ACT_SELL_CONSUMABLE,
        POINTER_ACT_USE_CONSUMABLE,
    ] {
        assert!(
            types.contains(&needed),
            "PackOpening fixture missing type {needed}"
        );
    }
    ptr_check_mapping(&pack_fixture, &mut env);
}

#[test]
fn pointer_sells_negative_jokers_in_overflow_slots() {
    let mut env = ptr_fixture_env();
    let mut g = ptr_selecting_hand_game("HYBRID_PTR_NEG_SELL");
    for i in 0..8u32 {
        let mut card = ptr_card(8000 + i, centers::J_JOKER);
        card.edition = Some(Edition::new(EditionKind::Negative));
        g.gs.areas.push(AreaId::Jokers, card);
    }
    let fixture = ptr_normalize(&g);
    ptr_resync_env(&mut env, fixture.clone());
    let pm = env.pointer_mask().clone();
    assert!(pm.allows_action_type(POINTER_ACT_SELL_JOKER));
    let expected_bits =
        (0..8usize).fold(0u64, |m, i| m | (1u64 << (POINTER_JOKER_TOKEN_START + i)));
    assert_eq!(pm.entity_mask[POINTER_ACT_SELL_JOKER], expected_bits);
    let legal = fixture.legal_actions();
    for idx in 0..8usize {
        let slot = POINTER_JOKER_TOKEN_START + idx;
        assert!(pm.allows_entity(POINTER_ACT_SELL_JOKER, slot));
        let sold_id = fixture.gs.areas.jokers()[idx].sort_id;
        assert!(legal.iter().any(|a| {
            matches!(a, Action::SellCard { area: AreaId::Jokers, index } if *index == idx)
        }));
        ptr_resync_env(&mut env, fixture.clone());
        let out = env
            .step_pointer(POINTER_ACT_SELL_JOKER, slot, 0, 0, false)
            .expect("sell pointer step");
        assert!(
            !out.refused,
            "sell joker slot {slot} refused: {:?}",
            out.refused_error
        );
        assert_eq!(
            env.snapshot.phase,
            PhaseKind::SelectingHand,
            "sale softlocked"
        );
        assert_eq!(env.snapshot.jokers.len(), 7);
        assert!(!env.snapshot.jokers.iter().any(|j| j.sort_id == sold_id));
        assert!(
            !env.game
                .as_ref()
                .expect("game")
                .gs
                .areas
                .jokers()
                .iter()
                .any(|c| c.sort_id == sold_id)
        );
        assert!(
            !env.snapshot.hand.is_empty(),
            "hand must remain live after a sale"
        );
    }
}

#[test]
fn pointer_tarot_card_targets_transform_real_engine_cards() {
    let mut env = ptr_fixture_env();
    let base = ptr_selecting_hand_game("HYBRID_PTR_TAROT");
    let base_fixture = ptr_normalize(&base);
    let hand_snap = extract_snapshot(&base_fixture).hand.clone();
    let hand_len = hand_snap.len();
    assert!(hand_len >= 3, "need at least three hand cards");
    let all_hand = (1u32 << hand_len) - 1;

    // The Chariot: 1 highlighted card becomes Steel.
    let mut g = base.gs.clone();
    g.areas
        .push(AreaId::Consumables, ptr_card(9001, centers::C_CHARIOT));
    let fixture = Game::from_state(g);
    ptr_resync_env(&mut env, fixture.clone());
    let pm = env.pointer_mask().clone();
    assert!(pm.allows_entity(POINTER_ACT_USE_CONSUMABLE, POINTER_CONSUMABLE_TOKEN_START));
    assert_eq!(pm.card_active[0], 1);
    assert_eq!((pm.card_min[0], pm.card_max[0]), (1, 1));
    assert_eq!(pm.card_allowed_mask[0], all_hand);
    assert_eq!(pm.card_forced_mask[0], 0);
    let target = 1usize;
    let target_id = hand_snap[target].sort_id;
    let out = env
        .step_pointer(
            POINTER_ACT_USE_CONSUMABLE,
            POINTER_CONSUMABLE_TOKEN_START,
            0,
            1u32 << target,
            false,
        )
        .expect("chariot pointer step");
    assert!(!out.refused, "chariot refused: {:?}", out.refused_error);
    assert_eq!(env.snapshot.phase, PhaseKind::SelectingHand);
    let changed = env
        .snapshot
        .hand
        .iter()
        .find(|c| c.sort_id == target_id)
        .expect("chariot target still in hand");
    assert_eq!(changed.enhancement.as_deref(), Some("m_steel"));
    assert!(env.snapshot.consumables.is_empty());

    // The Hanged Man: 1-card (<STOP> at min 1) and 2-card selections destroy exactly those
    // cards.
    for (mask, count) in [(1u32 << 0, 1usize), ((1u32 << 0) | (1u32 << 2), 2)] {
        let mut g = base.gs.clone();
        g.areas
            .push(AreaId::Consumables, ptr_card(9002, centers::C_HANGED_MAN));
        let fixture = Game::from_state(g);
        ptr_resync_env(&mut env, fixture.clone());
        let pm = env.pointer_mask().clone();
        assert_eq!(pm.card_active[0], 1);
        assert_eq!((pm.card_min[0], pm.card_max[0]), (1, 2));
        assert_eq!(pm.card_allowed_mask[0], all_hand);
        let selected = decode_target_mask(mask);
        let removed: Vec<u32> = selected.iter().map(|&i| hand_snap[i].sort_id).collect();
        let out = env
            .step_pointer(
                POINTER_ACT_USE_CONSUMABLE,
                POINTER_CONSUMABLE_TOKEN_START,
                0,
                mask,
                false,
            )
            .expect("hanged man pointer step");
        assert!(!out.refused, "hanged man refused: {:?}", out.refused_error);
        assert_eq!(env.snapshot.phase, PhaseKind::SelectingHand);
        assert_eq!(env.snapshot.hand.len(), hand_len - count);
        for id in &removed {
            assert!(!env.snapshot.hand.iter().any(|c| c.sort_id == *id));
        }
        assert!(env.snapshot.consumables.is_empty());
    }

    // Death: exactly 2 cards. The rightmost highlighted card (largest hand position) is copied
    // onto every other highlighted card; verify the higher hand index's identity won.
    let (a, b) = (0..hand_len)
        .flat_map(|a| (a + 1..hand_len).map(move |b| (a, b)))
        .find(|&(a, b)| {
            (hand_snap[a].rank != hand_snap[b].rank) || (hand_snap[a].suit != hand_snap[b].suit)
        })
        .expect("hand has two distinct cards");
    let mut g = base.gs.clone();
    g.areas
        .push(AreaId::Consumables, ptr_card(9003, centers::C_DEATH));
    let fixture = Game::from_state(g);
    ptr_resync_env(&mut env, fixture.clone());
    let pm = env.pointer_mask().clone();
    assert_eq!(pm.card_active[0], 1);
    assert_eq!((pm.card_min[0], pm.card_max[0]), (2, 2));
    assert_eq!(pm.card_allowed_mask[0], all_hand);
    let target_mask = (1u32 << a) | (1u32 << b);
    let out = env
        .step_pointer(
            POINTER_ACT_USE_CONSUMABLE,
            POINTER_CONSUMABLE_TOKEN_START,
            0,
            target_mask,
            false,
        )
        .expect("death pointer step");
    assert!(!out.refused, "death refused: {:?}", out.refused_error);
    assert_eq!(env.snapshot.phase, PhaseKind::SelectingHand);
    let copied = env
        .snapshot
        .hand
        .iter()
        .find(|c| c.sort_id == hand_snap[a].sort_id)
        .expect("death target card");
    assert_eq!(copied.rank, hand_snap[b].rank);
    assert_eq!(copied.suit, hand_snap[b].suit);
    assert_eq!(copied.enhancement, hand_snap[b].enhancement);
    assert!(
        copied.rank != hand_snap[a].rank || copied.suit != hand_snap[a].suit,
        "Death did not change the non-rightmost card"
    );
    let rightmost = env
        .snapshot
        .hand
        .iter()
        .find(|c| c.sort_id == hand_snap[b].sort_id)
        .expect("death rightmost card");
    assert_eq!(rightmost.rank, hand_snap[b].rank);
    assert_eq!(rightmost.suit, hand_snap[b].suit);
    assert!(env.snapshot.consumables.is_empty());

    // The Star: 1 or up to 3 selected cards become Diamonds; unselected cards keep their suit.
    let non_diamonds: Vec<usize> = (0..hand_len)
        .filter(|&i| hand_snap[i].suit.as_deref() != Some("Diamonds"))
        .take(3)
        .collect();
    assert!(!non_diamonds.is_empty(), "hand needs a non-Diamond card");
    let mut sets = vec![vec![non_diamonds[0]]];
    if non_diamonds.len() == 3 {
        sets.push(non_diamonds.clone());
    }
    for picked in sets {
        let mut g = base.gs.clone();
        g.areas
            .push(AreaId::Consumables, ptr_card(9004, centers::C_STAR));
        let fixture = Game::from_state(g);
        ptr_resync_env(&mut env, fixture.clone());
        let pm = env.pointer_mask().clone();
        assert_eq!(pm.card_active[0], 1);
        assert_eq!((pm.card_min[0], pm.card_max[0]), (1, 3));
        assert_eq!(pm.card_allowed_mask[0], all_hand);
        let target_mask = picked.iter().fold(0u32, |m, &i| m | (1u32 << i));
        let out = env
            .step_pointer(
                POINTER_ACT_USE_CONSUMABLE,
                POINTER_CONSUMABLE_TOKEN_START,
                0,
                target_mask,
                false,
            )
            .expect("star pointer step");
        assert!(!out.refused, "star refused: {:?}", out.refused_error);
        assert_eq!(env.snapshot.phase, PhaseKind::SelectingHand);
        for &i in &picked {
            let c = env
                .snapshot
                .hand
                .iter()
                .find(|c| c.sort_id == hand_snap[i].sort_id)
                .expect("star target card");
            assert_eq!(c.suit.as_deref(), Some("Diamonds"));
        }
        for (i, before) in hand_snap.iter().enumerate() {
            if !picked.contains(&i) {
                let c = env
                    .snapshot
                    .hand
                    .iter()
                    .find(|c| c.sort_id == before.sort_id)
                    .expect("unselected card");
                assert_eq!(c.suit, before.suit);
            }
        }
        assert!(env.snapshot.consumables.is_empty());
    }
}

#[test]
fn deck_back_parameter_supports_all_fifteen_decks_and_defaults_to_red() {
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
        let mut env = HybridEnvCore::new_with_back(
            8,
            Vec::new(),
            format!("HYBRID_DECK_{key}_"),
            200,
            "v2",
            RewardConfig::default(),
            Vec::new(),
            NUM_MACRO_ACTIONS,
            true,
            false,
            TokenVersion::V7,
            Some(back),
        )
        .unwrap_or_else(|e| panic!("{key}: {e}"));
        assert_eq!(env.back, back);
        env.reset(Some(0)).expect("reset");
        assert_eq!(env.snapshot.back, key);
        match key {
            "b_plasma" => assert_eq!(env.snapshot.ante_scaling, 2.0),
            "b_green" => assert!(env.snapshot.no_interest),
            "b_black" => assert_eq!(env.snapshot.joker_limit, 6),
            "b_painted" => assert_eq!(env.snapshot.hand_size, 10),
            "b_abandoned" => assert_eq!(env.snapshot.deck_total, 40),
            _ => {}
        }
    }
    assert!(parse_deck_back("b_challenge").is_err());
    assert!(parse_deck_back("not_a_deck").is_err());
    let mut default_env = HybridEnvCore::new(
        1,
        Vec::new(),
        "HYBRID_DECK_DEFAULT_".to_string(),
        200,
        "v2",
        RewardConfig::default(),
        Vec::new(),
        NUM_MACRO_ACTIONS,
        false,
        false,
        TokenVersion::V7,
    )
    .expect("default env");
    default_env.reset(Some(0)).expect("reset default");
    assert_eq!(default_env.back, centers::B_RED);
    assert_eq!(default_env.snapshot.back, "b_red");
}

fn fdr_test_env(config: FdrConfig, stop_on_win: bool) -> HybridEnvCore {
    let mut env = HybridEnvCore::new_with_back_fdr(
        1,
        Vec::new(),
        "HYBRID_FDR_".to_string(),
        200,
        "pure_win",
        RewardConfig::default(),
        Vec::new(),
        NUM_MACRO_ACTIONS,
        stop_on_win,
        false,
        TokenVersion::V7,
        None,
        config,
    )
    .expect("fdr env init");
    env.reset(Some(0)).expect("fdr env reset");
    let mut game = env.game.take().expect("game");
    game.gs.round_resets.ante = 2.0;
    let game = ptr_normalize(&game);
    ptr_resync_env(&mut env, game);
    env
}

fn corrupt_fdr_public_snapshot_for_test() -> balatro_core::public_reseed::PublicSnapshot {
    let mut game = Game::new_run(&RunSpec {
        back: centers::B_RED,
        stake: 1,
        seed: "FDR_CORRUPT_VIEW".to_string(),
        challenge: None,
    })
    .expect("new run");
    game.step(&Action::SelectBlind).expect("select blind");
    let mut view = game.player_view(0x51A7_0B5E_55ED);
    view.as_object_mut().expect("view object").remove("run");
    let snapshot = balatro_core::public_reseed::PublicSnapshot::from_view(view)
        .expect("metadata-valid corrupt view");
    assert!(snapshot.restore("FDR_CORRUPT_CHECK").is_err());
    snapshot
}

fn inject_corrupt_fdr_snapshot(env: &mut HybridEnvCore, source_ante: u8) {
    let snapshot = corrupt_fdr_public_snapshot_for_test();
    {
        let fdr = env.fdr.as_ref().expect("fdr runtime");
        let mut ring = lock_unpoisoned(&fdr.ring);
        ring.push(snapshot, source_ante);
        assert_eq!(ring.len(), 1);
    }
    assert_eq!(env.fdr_ring_len(), 1);
}

#[test]
fn fdr_captures_at_blind_start_enqueues_on_loss_restores_and_expires() {
    let cfg = FdrConfig {
        mix_ratio: 1.0,
        min_ante: 2,
        max_ante: 5,
        ring_cap: 8,
        max_replays: 2,
        weighted_selection: false,
    };
    let mut env = fdr_test_env(cfg, false);
    assert_eq!(env.fdr_pending_ante(), None);
    assert_eq!(env.fdr_ring_len(), 0);

    // BlindSelect -> SelectingHand (Ante 2, hands_played == 0) captures the pending snapshot.
    let out_select = env.step(0, false).expect("select blind");
    assert!(!out_select.refused);
    assert_eq!(env.fdr_pending_ante(), Some(2));
    assert_eq!(env.fdr_ring_len(), 0);
    assert!(!out_select.is_fdr_restart);
    assert_eq!(out_select.fdr_source_ante, 0);

    // Force a loss; the pending snapshot moves into the ring.
    {
        let game = env.game.as_mut().expect("game");
        game.gs.chips = 0.0;
        game.gs.current_round.hands_left = 1.0;
    }
    let out_loss = env.step_with_card_mask(3, 1, false).expect("loss step");
    assert!(
        out_loss.done && !out_loss.won,
        "expected loss, got done={} won={} refused={}",
        out_loss.done,
        out_loss.won,
        out_loss.refused
    );
    assert_eq!(env.fdr_ring_len(), 1);
    assert_eq!(env.fdr_pending_ante(), None);

    // Auto-reset style reset: FDR restores the snapshot with the new episode seed.
    env.reset(None).expect("fdr restore 1");
    assert!(env.episode_fdr_restart);
    assert_eq!(env.episode_fdr_source_ante, 2);
    assert_eq!(env.fdr_ring_len(), 1);
    assert_eq!(env.snapshot.phase, PhaseKind::SelectingHand);
    let restored_seed = env.current_run_seed.clone();
    assert_eq!(
        env.game.as_ref().expect("restored game").gs.rng.seed_str(),
        restored_seed
    );
    let out_after_restore = env
        .step_with_card_mask(4, 1, false)
        .expect("discard after restore");
    assert!(out_after_restore.is_fdr_restart);
    assert_eq!(out_after_restore.fdr_source_ante, 2);

    // Second restore consumes max_replays=2 and removes the ring entry.
    env.reset(None).expect("fdr restore 2");
    assert!(env.episode_fdr_restart);
    assert_eq!(env.fdr_ring_len(), 0);

    // Third reset has an empty ring: fresh run and cleared flags.
    env.reset(None).expect("fresh reset");
    assert!(!env.episode_fdr_restart);
    assert_eq!(env.episode_fdr_source_ante, 0);
    assert_eq!(env.snapshot.phase, PhaseKind::BlindSelect);
    let out_fresh = env.step(0, false).expect("fresh select blind");
    assert!(!out_fresh.is_fdr_restart);
    assert_eq!(out_fresh.fdr_source_ante, 0);
}

#[test]
fn fdr_corrupt_snapshot_normal_reset_falls_back_fresh_without_retry_loop() {
    let cfg = FdrConfig {
        mix_ratio: 1.0,
        min_ante: 2,
        max_ante: 5,
        ring_cap: 4,
        max_replays: 4,
        weighted_selection: false,
    };
    let mut env = fdr_test_env(cfg, false);
    inject_corrupt_fdr_snapshot(&mut env, 2);
    let old_seed = env.current_run_seed.clone();

    env.reset(None)
        .expect("normal reset must fall back to a fresh seed without Err");
    assert_eq!(env.fdr_ring_len(), 0, "corrupt snapshot must be discarded");
    assert!(!env.episode_fdr_restart);
    assert_eq!(env.episode_fdr_source_ante, 0);
    assert_eq!(env.snapshot.phase, PhaseKind::BlindSelect);
    assert_ne!(env.current_run_seed, old_seed);
    assert_eq!(
        env.game.as_ref().expect("fresh game").gs.rng.seed_str(),
        env.current_run_seed
    );
    let out = env
        .step(0, false)
        .expect("fresh episode must step normally");
    assert!(!out.refused && !out.is_fdr_restart);

    // No infinite retry: another reset on the now-empty ring stays fresh.
    env.reset(None).expect("second reset after discard");
    assert_eq!(env.fdr_ring_len(), 0);
    assert!(!env.episode_fdr_restart);
    assert!(env.game.is_some());
}

#[test]
fn fdr_corrupt_snapshot_step_auto_reset_falls_back_fresh_without_err() {
    let cfg = FdrConfig {
        mix_ratio: 1.0,
        min_ante: 2,
        max_ante: 5,
        ring_cap: 4,
        max_replays: 4,
        weighted_selection: false,
    };
    let mut env = fdr_test_env(cfg, false);
    let out_select = env.step(0, false).expect("select blind");
    assert!(!out_select.refused);
    // Do not capture a new pending snapshot on this forced-loss step: test the injected one.
    env.fdr.as_mut().expect("fdr runtime").clear_pending();
    inject_corrupt_fdr_snapshot(&mut env, 2);
    {
        let game = env.game.as_mut().expect("game");
        game.gs.chips = 0.0;
        game.gs.current_round.hands_left = 1.0;
    }
    let old_seed = env.current_run_seed.clone();
    let out = vec_pool::step_env_guarded(&mut env, |e| e.step_with_card_mask(3, 1, true))
        .expect("step auto-reset must fall back without Err or panic");
    assert!(out.done && !out.won);
    assert!(!out.upstream_panic_reset);
    assert_eq!(out.episode_seed.as_deref(), Some(old_seed.as_str()));
    assert!(!env.episode_fdr_restart);
    assert_eq!(env.episode_fdr_source_ante, 0);
    assert_eq!(env.fdr_ring_len(), 0, "corrupt snapshot must be discarded");
    assert_eq!(env.snapshot.phase, PhaseKind::BlindSelect);
    assert_ne!(env.current_run_seed, old_seed);
    assert_eq!(
        env.game
            .as_ref()
            .expect("auto-reset game")
            .gs
            .rng
            .seed_str(),
        env.current_run_seed
    );
    let out_next = env
        .step(0, false)
        .expect("next episode must proceed normally");
    assert!(!out_next.refused && !out_next.is_fdr_restart);
}

#[test]
fn fdr_corrupt_snapshot_queued_reset_path_completes_and_discards_next_eligible_reset() {
    let cfg = FdrConfig {
        mix_ratio: 1.0,
        min_ante: 2,
        max_ante: 5,
        ring_cap: 4,
        max_replays: 4,
        weighted_selection: false,
    };
    let mut env = fdr_test_env(cfg, false);
    inject_corrupt_fdr_snapshot(&mut env, 2);
    let queued_seed = "FDR_CORRUPT_QUEUED_SEED".to_string();
    env.reset_queue
        .lock()
        .unwrap()
        .push_back(ResetTask::new(queued_seed.clone(), 6));

    // queued_before path through the vec-pool reset guard must not return Err/PyValueError.
    let panicked = vec_pool::reset_env_guarded(&mut env, true)
        .expect("queued reset path must complete without Err/PyValueError");
    assert!(!panicked);
    assert_eq!(env.current_run_seed, queued_seed);
    assert_eq!(env.current_stake, 6);
    assert!(env.reset_queue.lock().unwrap().is_empty());
    assert!(!env.episode_fdr_restart);
    assert_eq!(
        env.game
            .as_ref()
            .expect("queued fresh game")
            .gs
            .rng
            .seed_str(),
        queued_seed
    );
    // Queued resets intentionally bypass FDR (explicit PLR seed); the corrupt snapshot is
    // discarded on the next FDR-eligible reset without propagating Err.
    env.reset(None)
        .expect("next FDR-eligible reset must fall back and discard corrupt snapshot");
    assert_eq!(env.fdr_ring_len(), 0);
    assert!(!env.episode_fdr_restart);
    assert_eq!(env.snapshot.phase, PhaseKind::BlindSelect);
    let out = env.step(0, false).expect("fresh episode after fallback");
    assert!(!out.refused && !out.is_fdr_restart);
}

#[test]
fn fdr_discards_pending_on_win_and_default_off_has_zero_state() {
    // Default fdr_mix_ratio=0.0: runtime None, no pending/ring, info flags stay false/0.
    let mut off = HybridEnvCore::new(
        1,
        Vec::new(),
        "HYBRID_FDR_OFF_".to_string(),
        200,
        "pure_win",
        RewardConfig::default(),
        Vec::new(),
        NUM_MACRO_ACTIONS,
        false,
        false,
        TokenVersion::V7,
    )
    .expect("off env");
    off.reset(Some(0)).expect("off reset");
    assert!(off.fdr.is_none());
    assert!(!off.fdr_enabled());
    let out_off = off.step(0, false).expect("off select blind");
    assert!(!out_off.is_fdr_restart);
    assert_eq!(out_off.fdr_source_ante, 0);
    assert_eq!(off.fdr_ring_len(), 0);
    assert_eq!(off.fdr_pending_ante(), None);
    let off_stats: serde_json::Value =
        serde_json::from_str(&off.fdr_stats_json()).expect("off stats json");
    assert_eq!(off_stats["enabled"], false);
    assert_eq!(off_stats["ring_len"], 0);

    // Win discards the pending candidate without pushing it into the ring.
    let cfg = FdrConfig {
        mix_ratio: 1.0,
        min_ante: 2,
        max_ante: 5,
        ring_cap: 8,
        max_replays: 2,
        weighted_selection: false,
    };
    let mut env = fdr_test_env(cfg, true);
    let _ = env.step(0, false).expect("select blind");
    assert_eq!(env.fdr_pending_ante(), Some(2));
    env.game.as_mut().expect("game").gs.won = true;
    let out_win = env
        .step_with_card_mask(4, 1, false)
        .expect("win transition step");
    assert!(out_win.done && out_win.won);
    assert_eq!(env.fdr_ring_len(), 0);
    assert_eq!(env.fdr_pending_ante(), None);
    let stats: serde_json::Value =
        serde_json::from_str(&env.fdr_stats_json()).expect("win stats json");
    assert_eq!(stats["discarded_wins"], 1);
    assert_eq!(stats["captured"], 0);
}

#[test]
fn vec_env_fdr_shares_config_and_ring_stats() {
    let cfg = FdrConfig {
        mix_ratio: 0.25,
        min_ante: 2,
        max_ante: 5,
        ring_cap: 4,
        max_replays: 2,
        weighted_selection: false,
    };
    let mut core = HybridVecEnvCore::new_with_back_fdr(
        2,
        1,
        1,
        Vec::new(),
        "HYBRID_FDR_VEC_".to_string(),
        200,
        "pure_win",
        RewardConfig::default(),
        Vec::new(),
        NUM_MACRO_ACTIONS,
        false,
        false,
        TokenVersion::V7,
        None,
        cfg,
    )
    .expect("vec fdr env");
    assert!(core.fdr_enabled());
    let (_obs, mut masks) = core.reset_all_vecs().expect("reset vecs");
    for _ in 0..16 {
        let mut actions = vec![0usize; core.len()];
        for row in 0..core.len() {
            for macro_id in 0..core.num_macro_actions() {
                if masks[row * core.num_macro_actions() + macro_id] != 0 {
                    actions[row] = macro_id;
                    break;
                }
            }
        }
        let (_obs, next_masks, _outcomes) = core.step_batch_vecs(&actions).expect("vec step");
        masks = next_masks;
    }
    let stats: serde_json::Value =
        serde_json::from_str(&core.fdr_stats_json()).expect("vec fdr stats json");
    assert_eq!(stats["enabled"], true);
    assert_eq!(stats["mix_ratio"], 0.25);
    assert_eq!(stats["ring_cap"], 4);
    assert_eq!(stats["max_replays"], 2);
    assert!(stats["ring_len"].as_u64().unwrap() <= 4);
}

#[test]
fn vec_env_fdr_set_priority_and_deck_mixture_metadata() {
    let cfg = FdrConfig {
        mix_ratio: 1.0,
        min_ante: 1,
        max_ante: 8,
        ring_cap: 4,
        max_replays: 4,
        weighted_selection: true,
    };
    let mut core = HybridVecEnvCore::new_with_back_fdr_and_deck_mixture(
        1,
        1,
        1,
        Vec::new(),
        "DECK_VEC_FDR_".to_string(),
        200,
        "pure_win",
        RewardConfig::default(),
        Vec::new(),
        NUM_MACRO_ACTIONS,
        false,
        false,
        TokenVersion::V9AllDeck,
        Some(centers::B_RED),
        cfg,
        vec![(centers::B_RED, 0.5), (centers::B_BLUE, 0.5)],
    )
    .expect("vec core");
    {
        let ring = core.fdr_ring.as_ref().expect("fdr ring");
        let mut g = Game::new_run(&RunSpec {
            back: centers::B_BLUE,
            stake: 1,
            seed: "DECK_VEC_FDR_GAME".to_string(),
            challenge: None,
        })
        .expect("game");
        g.step(&Action::SelectBlind).expect("select blind");
        let snap = balatro_core::public_reseed::PublicSnapshot::capture_default(&g);
        lock_unpoisoned(ring).push_with_deck(snap, 2, Some(centers::B_BLUE));
    }
    assert_eq!(
        core.set_fdr_priority(5.0, Some(centers::B_BLUE)).unwrap(),
        1
    );
    assert_eq!(
        core.set_fdr_priority(2.0, Some(centers::B_PLASMA)).unwrap(),
        0
    );
    let stats: Value = serde_json::from_str(&core.fdr_stats_json()).expect("stats json");
    assert_eq!(stats["weighted_selection"], true);
    assert_eq!(stats["ring_by_deck"]["b_blue"], 1);
    assert_eq!(stats["deck_priorities"]["b_blue"], 5.0);
    assert_eq!(stats["deck_priorities"]["b_plasma"], 2.0);
    assert!(core.set_fdr_priority(f64::NAN, None).is_err());
}

#[test]
fn test_step_env_guarded_recovers_from_panic_and_counts() {
    let mut env = HybridEnvCore::new(
        8,
        Vec::new(),
        "HYBRID_PANIC_GUARD_".to_string(),
        200,
        "pure_win",
        RewardConfig::default(),
        Vec::new(),
        NUM_MACRO_ACTIONS,
        false,
        false,
        TokenVersion::V7,
    )
    .expect("env init");
    env.reset(Some(42)).expect("initial reset");

    let ended_seed = env.current_run_seed.clone();
    let ended_stake = env.current_stake;
    let ended_ante = env.snapshot.ante;
    let out = vec_pool::step_env_guarded(&mut env, |_| panic!("synthetic upstream panic"))
        .expect("guarded step must recover");
    assert!(out.truncated);
    assert!(!out.done);
    assert!(out.upstream_panic_reset);
    assert!(out.steering.is_none());
    assert_eq!(out.reward, 0.0);
    assert_eq!(out.episode_seed.as_deref(), Some(ended_seed.as_str()));
    assert_eq!(out.episode_stake, ended_stake);
    assert_eq!(out.ante, ended_ante);

    // Confirm env was reset to a valid playable state and can step normally.
    let mut obs = vec![0.0f32; HYBRID_OBS_DIM];
    let mut mask = vec![0u8; NUM_MACRO_ACTIONS];
    env.write_into(&mut obs, &mut mask, NUM_MACRO_ACTIONS);
    let act = mask
        .iter()
        .position(|&m| m != 0)
        .expect("valid action after panic reset");
    let next_out = env.step(act, true).expect("step after panic reset");
    assert!(!next_out.upstream_panic_reset);

    // Confirm SteeringMetrics JSON records the reset counter.
    let mut sm = steering::SteeringMetrics::default();
    if out.upstream_panic_reset {
        sm.upstream_panic_resets += 1;
    }
    let j = sm.to_json();
    assert_eq!(j["upstream_panic_resets"], 1);
}

#[test]
fn test_step_env_guarded_consumes_pending_reset_queue_on_panic() {
    let mut env = HybridEnvCore::new(
        8,
        Vec::new(),
        "HYBRID_PANIC_PLR_".to_string(),
        200,
        "pure_win",
        RewardConfig::default(),
        Vec::new(),
        NUM_MACRO_ACTIONS,
        false,
        false,
        TokenVersion::V7,
    )
    .expect("env init");
    env.reset(Some(42)).expect("initial reset");
    let queued_seed = "TOKEN_TRAIN_V25B_PLR_QUEUED".to_string();
    env.reset_queue
        .lock()
        .unwrap()
        .push_back(ResetTask::new(queued_seed.clone(), 6));

    let out = vec_pool::step_env_guarded(&mut env, |_| panic!("synthetic upstream panic"))
        .expect("guarded step must recover");
    assert!(out.upstream_panic_reset);
    assert_eq!(out.episode_seed.as_deref(), Some("HYBRID_PANIC_PLR_42"));
    assert_eq!(out.episode_stake, 8);
    assert_eq!(env.current_run_seed, queued_seed);
    assert_eq!(env.current_stake, 6);
    assert!(env.reset_queue.lock().unwrap().is_empty());
}

#[test]
fn physics_summary_build_flags_clears_hands_left_and_h3_public_state() {
    let raw: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../tests/fixtures/selecting_hand.json"
    ))
    .expect("fixture json");
    let mut snap: StateSnapshot =
        serde_json::from_value(raw["snapshot"].clone()).expect("snapshot");
    snap.hands_left = 1;
    snap.discards_left = 0;
    snap.blind_chips = 1000.0;
    snap.chips = 0.0;
    snap.blind = None;
    let sol = CombatSolution {
        play_indices: vec![0, 1, 2, 3, 4],
        joker_swaps: Vec::new(),
        expected_score: 1500.0,
        hand_type: "Flush".to_string(),
        clears_blind: true,
        top_hands: Vec::new(),
        best_discard_ev: 9.0,
        discard_upgrade_prob: 0.9,
        best_chips: 100.0,
        best_mult: 15.0,
    };
    let subsets = PlaySubsets {
        items: Vec::new(),
        summary: balatro_solver::PlaySubsetSummary {
            total_subsets: 10,
            clearing_subsets: 3,
            best_score: 1500.0,
            best_chips: 100.0,
            best_mult: 15.0,
            best_ht_id: 6,
            best_len: 5,
            best_scoring_count: 5,
        },
    };
    use ps_idx::*;
    let s = build_physics_summary(
        &snap,
        Some(&sol),
        &subsets,
        &BossImpactDetail::default(),
        &ProbePhysicsDetail::default(),
    );
    assert_eq!(s.get(ANY_SUBSET_CLEARS), 1.0);
    assert!((s.get(NUM_CLEARING_SUBSETS) - 3.0 / 256.0).abs() < 1e-6);
    assert!((s.get(CLEAR_FRACTION) - 0.3).abs() < 1e-6);
    assert!((s.get(MAX_SUBSET_SCORE_RATIO) - 1.5).abs() < 1e-6);
    assert_eq!(s.get(HANDS_LEFT_1), 1.0);
    assert_eq!(s.get(DISCARDS_LEFT_0), 1.0);
    assert_eq!(s.get(CLEARS_AND_HL1), 1.0);
    assert_eq!(s.get(CLEARS_WITH_CHIPS), 1.0);
    assert!(s.values[50..].iter().all(|v| v.is_finite()));
    assert!(s.get(ps_idx::HAND_SIZE_12) > 0.0);
    assert!(s.values.iter().all(|v| v.is_finite()));
    // Heuristic CombatSolution fields (best_discard_ev / discard_upgrade_prob) are ignored.
    let mut sol_heuristic_changed = sol.clone();
    sol_heuristic_changed.best_discard_ev = 0.0;
    sol_heuristic_changed.discard_upgrade_prob = 0.0;
    let s_same = build_physics_summary(
        &snap,
        Some(&sol_heuristic_changed),
        &subsets,
        &BossImpactDetail::default(),
        &ProbePhysicsDetail::default(),
    );
    assert_eq!(s, s_same);

    // Non-clearing subset summary still records direct blind clear from solution/score.
    let mut subsets0 = subsets.clone();
    subsets0.summary.clearing_subsets = 0;
    let mut sol_no_direct = sol.clone();
    sol_no_direct.clears_blind = false;
    let s_clears_by_score = build_physics_summary(
        &snap,
        Some(&sol_no_direct),
        &subsets0,
        &BossImpactDetail::default(),
        &ProbePhysicsDetail::default(),
    );
    assert_eq!(s_clears_by_score.get(ANY_SUBSET_CLEARS), 0.0);
    assert_eq!(s_clears_by_score.get(CLEARS_WITH_CHIPS), 1.0);
    // Lookahead leaves pass default PlaySubsets (subset aggregate unavailable).
    let s_default_subsets = build_physics_summary(
        &snap,
        Some(&sol),
        &PlaySubsets::default(),
        &BossImpactDetail::default(),
        &ProbePhysicsDetail::default(),
    );
    assert_eq!(s_default_subsets.get(ANY_SUBSET_CLEARS), 0.0);
    assert_eq!(s_default_subsets.get(CLEARS_WITH_CHIPS), 1.0);
}

#[test]
fn physics_summary_env_reset_and_step_are_finite_snapshot_coupled_and_h3_public_state() {
    let mut env = HybridEnvCore::new(
        8,
        Vec::new(),
        "V34_PHYS_SUMMARY_".to_string(),
        100,
        "v2",
        RewardConfig::default(),
        Vec::new(),
        NUM_MACRO_ACTIONS,
        false,
        false,
        TokenVersion::V9AllDeck,
    )
    .expect("env init");
    env.reset(Some(77)).expect("reset");
    let s = env.physics_summary;
    assert!(s.values.iter().all(|v| v.is_finite()));
    assert!(s.values[50..].iter().all(|v| v.is_finite()));
    assert!(s.get(ps_idx::HAND_SIZE_12) > 0.0);
    let expected_dollars = env.snapshot.dollars as f64 / 100.0;
    assert!((f64::from(s.get(ps_idx::DOLLARS_100)) - expected_dollars).abs() < 1e-6);

    let action = (0..env.num_macro_actions)
        .find(|&i| env.action_mask[i])
        .expect("legal action");
    env.step(action, false).expect("step");
    let s2 = env.physics_summary;
    assert!(s2.values.iter().all(|v| v.is_finite()));
    assert!(s2.values[50..].iter().all(|v| v.is_finite()));
}

#[test]
fn test_round_275_sort_id_violation_sanitized_on_fdr_restore() {
    let mut game = Game::new_run(&RunSpec {
        back: centers::B_RED,
        stake: 8,
        seed: "ROUND275_SORTID_REPRO".to_string(),
        challenge: None,
    })
    .expect("new_run");
    game.step(&Action::SelectBlind).expect("select blind");

    // Simulate a card in hand carrying sort_id >= 64 while next_sort_id <= 64 (the exact
    // condition that panics at jackdaw-core/src/round.rs:275:17 with "len is 1, index is 1").
    let hand_card_id = game.gs.areas.hand().get(0).expect("hand card").sort_id;
    let mut hand_card = game.gs.areas.remove(AreaId::Hand, 0);
    hand_card.sort_id = 77;
    game.gs.areas.push(AreaId::Hand, hand_card);
    // Also place a non-playing joker card with an even higher sort_id (95).
    let ctx = game.cost_context(AreaId::Jokers);
    let mut joker = jackdaw_core::card::Card::new(95, centers::J_JOKER, None, 0.0, &ctx);
    joker.sort_id = 95;
    game.gs.areas.emplace(AreaId::Jokers, joker, false, false);
    let _ = hand_card_id;
    game.gs.sim.next_sort_id = 53;

    // Verify sanitize_game_sort_ids repairs next_sort_id strictly above ALL cards (95 -> 96).
    sanitize_game_sort_ids(&mut game);
    assert!(game.gs.sim.next_sort_id > 95);

    // Re-corrupt playing card + next_sort_id and verify reseed_fdr_restored_game also repairs it.
    game.gs.sim.next_sort_id = 53;
    reseed_fdr_restored_game(&mut game, "ROUND275_RESEEDED");
    assert!(game.gs.sim.next_sort_id > 95);

    // Verify the repaired game completes steps without hitting round.rs:275:17.
    let mut env = HybridEnvCore::new(
        8,
        Vec::new(),
        "ROUND275_ENV_".to_string(),
        50,
        "pure_win",
        RewardConfig::default(),
        Vec::new(),
        NUM_MACRO_ACTIONS,
        false,
        false,
        TokenVersion::V9AllDeck,
    )
    .expect("env init");
    env.reset(Some(123)).expect("reset");
    env.game = Some(game);
    let mut obs = vec![0.0f32; HYBRID_OBS_DIM];
    let mut mask = vec![0u8; NUM_MACRO_ACTIONS];
    env.write_into(&mut obs, &mut mask, NUM_MACRO_ACTIONS);
    assert!(obs.iter().all(|v| v.is_finite()));
}

#[test]
fn test_reset_env_guarded_recovers_after_repeated_panics() {
    let mut env = HybridEnvCore::new(
        8,
        Vec::new(),
        "RESET_CHAOS_".to_string(),
        100,
        "pure_win",
        RewardConfig::default(),
        Vec::new(),
        NUM_MACRO_ACTIONS,
        false,
        false,
        TokenVersion::V9AllDeck,
    )
    .expect("env init");
    env.reset(Some(1)).expect("initial reset");

    let mut calls = 0usize;
    let panicked = vec_pool::reset_env_guarded_with(&mut env, true, |e, seed| {
        calls += 1;
        if calls <= 4 {
            panic!("synthetic reset panic #{calls}");
        }
        assert!(seed.is_some(), "retry must pass fresh non-FDR seed");
        e.reset_inner(seed, true)
    })
    .expect("reset_env_guarded must recover after repeated panics");

    assert!(panicked);
    assert_eq!(calls, 5);
    assert!(env.game.is_some());
    assert!(env.physics_summary.values.iter().all(|v| v.is_finite()));
}

#[test]
fn test_step_env_guarded_recovers_with_cleared_state() {
    let mut env = HybridEnvCore::new(
        8,
        Vec::new(),
        "STEP_CHAOS_".to_string(),
        100,
        "pure_win",
        RewardConfig::default(),
        Vec::new(),
        NUM_MACRO_ACTIONS,
        false,
        false,
        TokenVersion::V9AllDeck,
    )
    .expect("env init");
    env.reset(Some(99)).expect("initial reset");
    let ended_seed = env.current_run_seed.clone();
    let ended_stake = env.current_stake;
    let ended_ante = env.snapshot.ante;

    let out = vec_pool::step_env_guarded(&mut env, |e| {
        // Corrupt env.game right before panicking to verify recovery resets cleanly.
        if let Some(g) = e.game.as_mut() {
            g.gs.sim.next_sort_id = 1;
        }
        panic!("synthetic step panic with corrupted state");
    })
    .expect("step_env_guarded must recover");

    assert!(out.upstream_panic_reset);
    assert!(out.truncated);
    assert!(!out.done);
    assert_eq!(out.episode_seed.as_deref(), Some(ended_seed.as_str()));
    assert_eq!(out.episode_stake, ended_stake);
    assert_eq!(out.ante, ended_ante);
    assert!(env.game.is_some());
}

#[test]
fn test_vec_pool_poisoned_mutex_and_early_drop_no_deadlock() {
    let mut pool = HybridVecEnvCore::new_with_back_fdr(
        8,
        4,
        8,
        Vec::new(),
        "POISON_CHAOS_".to_string(),
        100,
        "pure_win",
        RewardConfig::default(),
        Vec::new(),
        NUM_MACRO_ACTIONS,
        false,
        false,
        TokenVersion::V9AllDeck,
        Some(centers::B_RED),
        FdrConfig::default(),
    )
    .expect("pool init");

    // Deliberately poison cmd_state and done_err mutexes via caught unwinds on a helper thread.
    let shared_clone = Arc::clone(&pool.shared);
    let _ = thread::spawn(move || {
        let _g = shared_clone.cmd_state.lock().unwrap();
        panic!("poison cmd_state");
    })
    .join();
    let shared_clone2 = Arc::clone(&pool.shared);
    let _ = thread::spawn(move || {
        let _g = shared_clone2.done_err.lock().unwrap();
        panic!("poison done_err");
    })
    .join();
    assert!(pool.shared.cmd_state.is_poisoned());
    assert!(pool.shared.done_err.is_poisoned());

    // Pool must still reset, step, report steering JSON, and Drop cleanly with zero hang.
    let mut obs = vec![0.0f32; 8 * HYBRID_OBS_DIM];
    let mut mask = vec![0u8; 8 * NUM_MACRO_ACTIONS];
    pool.reset_all_into(&mut obs, &mut mask)
        .expect("reset after mutex poison");
    let acts = vec![0usize; 8];
    pool.step_batch_into(&acts, &mut obs, &mut mask)
        .expect("step after mutex poison");
    let s: Value = serde_json::from_str(&pool.steering_metrics_json()).expect("steering json");
    assert_eq!(s["upstream_panic_resets"], 0);
    drop(pool);
}

#[test]
fn test_clear_state_for_panic_recovery_resets_derived_state() {
    let mut env = HybridEnvCore::new(
        8,
        Vec::new(),
        "CLEAR_STATE_".to_string(),
        100,
        "pure_win",
        RewardConfig::default(),
        Vec::new(),
        NUM_MACRO_ACTIONS,
        false,
        false,
        TokenVersion::V9AllDeck,
    )
    .expect("env init");
    env.reset(Some(17)).expect("reset");

    env.steps = 42;
    env.blinds_beaten = 3;
    env.swaps_this_hand = 2;
    env.rerolls_this_shop = 1;
    env.sells_this_shop = 1;
    env.last_sold_joker_score = Some(1.5);
    env.last_phase = Some(PhaseKind::Shop);
    env.prev_blinds = 9;
    env.prev_ante = 4;
    env.prev_planet_levels = 10;
    env.prev_chip_ratio = 0.5;
    env.prev_won = true;
    env.prev_subset_ptrs = (1, 2);
    env.prev_play_count = 3;
    env.prev_disc_count = 4;
    env.boss_impact_cache_key = Some(7);
    env.episode_fdr_restart = true;
    env.episode_fdr_source_ante = 6;
    env.run_shop_exit_dollars_sum = 12.5;
    env.run_shop_exit_count = 2;
    env.run_shop_exit_at_cap_count = 1;
    env.run_shop_action_count = 7;
    env.run_buy_and_use_count = 3;
    env.run_rerolls = 5;
    env.run_ante4_jokers = Some(4);
    env.run_reroll_boss_available_decisions = 6;
    env.run_reroll_boss_used_decisions = 5;
    env.run_oneshot_opportunities = 8;
    env.run_missed_oneshot_clears = 2;
    env.snapshot.dollars = 99;
    env.snapshot_prev.dollars = 98;
    env.mask.can_play_hand = true;
    env.mask.forced_hand_indices = vec![0];
    env.obs[0] = 1.25;
    env.action_mask[0] = true;
    env.privileged[0] = 1.0;
    env.physics_summary.values[0] = 1.0;
    env.token.global[0] = 2.0;
    env.physics_cache.key = Some(balatro_solver::PhysicsProbeKey::default());

    env.clear_state_for_panic_recovery();

    assert!(env.game.is_none());
    assert!(env.physics_cache.key.is_none());
    assert!(env.play_subsets.items.is_empty());
    assert!(env.play_candidates.play.iter().all(|c| !c.valid));
    assert!(env.combat.is_none());
    assert_eq!(env.current_run_seed, "");
    assert_eq!(env.current_stake, env.stake);
    assert_eq!(env.steps, 0);
    assert_eq!(env.blinds_beaten, 0);
    assert_eq!(env.swaps_this_hand, 0);
    assert_eq!(env.rerolls_this_shop, 0);
    assert_eq!(env.sells_this_shop, 0);
    assert!(env.last_sold_joker_score.is_none());
    assert!(env.last_phase.is_none());
    assert_eq!(env.prev_blinds, 0);
    assert_eq!(env.prev_ante, 1);
    assert_eq!(env.prev_planet_levels, 0);
    assert_eq!(env.prev_chip_ratio, 0.0);
    assert!(!env.prev_won);
    assert_eq!(env.prev_subset_ptrs, (0, 0));
    assert_eq!(env.prev_play_count, SUBSET_MAX);
    assert_eq!(env.prev_disc_count, SUBSET_MAX);
    assert!(env.boss_impact_cache_key.is_none());
    assert!(!env.episode_fdr_restart);
    assert_eq!(env.episode_fdr_source_ante, 0);
    assert_eq!(env.run_shop_exit_dollars_sum, 0.0);
    assert_eq!(env.run_shop_exit_count, 0);
    assert_eq!(env.run_shop_exit_at_cap_count, 0);
    assert_eq!(env.run_shop_action_count, 0);
    assert_eq!(env.run_buy_and_use_count, 0);
    assert_eq!(env.run_rerolls, 0);
    assert!(env.run_ante4_jokers.is_none());
    assert_eq!(env.run_reroll_boss_available_decisions, 0);
    assert_eq!(env.run_reroll_boss_used_decisions, 0);
    assert_eq!(env.run_oneshot_opportunities, 0);
    assert_eq!(env.run_missed_oneshot_clears, 0);
    assert!(env.snapshot.hand.is_empty());
    assert_eq!(env.snapshot.phase, PhaseKind::GameOver);
    assert_eq!(env.snapshot.dollars, 0);
    assert!(env.snapshot_prev.hand.is_empty());
    assert_eq!(env.snapshot_prev.phase, PhaseKind::GameOver);
    assert!(!env.mask.can_play_hand);
    assert!(env.mask.forced_hand_indices.is_empty());
    assert!(env.obs.iter().all(|&v| v == 0.0));
    assert!(env.action_mask.iter().all(|&v| !v));
    assert!(env.privileged.iter().all(|&v| v == 0.0));
    assert!(env.physics_summary.values.iter().all(|&v| v == 0.0));
    assert!(env.token.global_active().iter().all(|&v| v == 0.0));
}

#[test]
fn test_reset_queue_preserved_when_reset_panics_after_peek() {
    let mut env = HybridEnvCore::new(
        8,
        Vec::new(),
        "QUEUE_RESET_PANIC_".to_string(),
        100,
        "pure_win",
        RewardConfig::default(),
        Vec::new(),
        NUM_MACRO_ACTIONS,
        false,
        false,
        TokenVersion::V9AllDeck,
    )
    .expect("env init");
    env.reset(Some(5)).expect("initial reset");
    env.reset_queue
        .lock()
        .unwrap()
        .push_back(ResetTask::new("PLR_KEEP_ME", 6));

    env.panic_after_queue_peek = true;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| env.reset(None)));
    assert!(result.is_err());
    {
        let queue = env.reset_queue.lock().unwrap();
        assert_eq!(queue.len(), 1, "queued PLR task must survive reset panic");
        assert_eq!(
            queue.front().map(|t| (t.seed.as_str(), t.stake, t.deck)),
            Some(("PLR_KEEP_ME", 6, None))
        );
    }

    env.reset(None).expect("reset after panic");
    assert_eq!(env.current_run_seed, "PLR_KEEP_ME");
    assert_eq!(env.current_stake, 6);
    assert!(env.reset_queue.lock().unwrap().is_empty());
}

#[test]
fn test_step_env_guarded_clears_state_and_preserves_queue_if_attempt0_reset_panics() {
    let mut env = HybridEnvCore::new(
        8,
        Vec::new(),
        "QUEUE_STEP_PANIC_".to_string(),
        100,
        "pure_win",
        RewardConfig::default(),
        Vec::new(),
        NUM_MACRO_ACTIONS,
        false,
        false,
        TokenVersion::V9AllDeck,
    )
    .expect("env init");
    env.reset(Some(7)).expect("initial reset");
    env.reset_queue
        .lock()
        .unwrap()
        .push_back(ResetTask::new("PLR_SURVIVES", 5));

    env.panic_after_queue_peek = true;
    let result = vec_pool::step_env_guarded(&mut env, |_| panic!("synthetic step panic"));
    assert!(result.is_err());
    assert!(
        env.game.is_none(),
        "clear_state_for_panic_recovery must run before attempt 0"
    );
    {
        let queue = env.reset_queue.lock().unwrap();
        assert_eq!(queue.len(), 1);
        assert_eq!(
            queue.front().map(|t| (t.seed.as_str(), t.stake, t.deck)),
            Some(("PLR_SURVIVES", 5, None))
        );
    }

    env.reset(None)
        .expect("preserved queued reset must succeed");
    assert_eq!(env.current_run_seed, "PLR_SURVIVES");
    assert_eq!(env.current_stake, 5);
    assert!(env.reset_queue.lock().unwrap().is_empty());
}

#[test]
fn test_vec_env_and_fdr_reject_unbounded_inputs() {
    let bad_fdr = FdrConfig {
        mix_ratio: 0.5,
        ring_cap: crate::MAX_FDR_RING_CAP + 1,
        ..FdrConfig::default()
    };
    assert!(bad_fdr.validated().is_err());
    assert!(
        HybridVecEnvCore::new_with_back_fdr(
            crate::MAX_ENV_COUNT + 1,
            1,
            1,
            Vec::new(),
            "BOUNDS_ENV_".to_string(),
            100,
            "pure_win",
            RewardConfig::default(),
            Vec::new(),
            NUM_MACRO_ACTIONS,
            false,
            false,
            TokenVersion::V9AllDeck,
            Some(centers::B_RED),
            FdrConfig::default(),
        )
        .is_err()
    );
    assert!(
        HybridVecEnvCore::new_with_back_fdr(
            2,
            crate::MAX_THREAD_COUNT + 1,
            1,
            Vec::new(),
            "BOUNDS_THR_".to_string(),
            100,
            "pure_win",
            RewardConfig::default(),
            Vec::new(),
            NUM_MACRO_ACTIONS,
            false,
            false,
            TokenVersion::V9AllDeck,
            Some(centers::B_RED),
            FdrConfig::default(),
        )
        .is_err()
    );
    assert!(
        HybridVecEnvCore::new_with_back_fdr(
            1,
            1,
            1,
            Vec::new(),
            "BOUNDS_FDR_".to_string(),
            100,
            "pure_win",
            RewardConfig::default(),
            Vec::new(),
            NUM_MACRO_ACTIONS,
            false,
            false,
            TokenVersion::V9AllDeck,
            Some(centers::B_RED),
            bad_fdr,
        )
        .is_err()
    );
    assert!(
        HybridEnvCore::new_with_back_fdr(
            1,
            Vec::new(),
            "BOUNDS_DIRECT_".to_string(),
            100,
            "pure_win",
            RewardConfig::default(),
            Vec::new(),
            NUM_MACRO_ACTIONS,
            false,
            false,
            TokenVersion::V9AllDeck,
            Some(centers::B_RED),
            bad_fdr,
        )
        .is_err()
    );
}
