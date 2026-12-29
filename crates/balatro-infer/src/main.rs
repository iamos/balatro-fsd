//! CLI for `balatro-infer`: `--serve`, `--export-fixtures`, `--export-trajectories`, and `--bench`.

use std::collections::BTreeMap;
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use balatro_core::action_map::MAX_SHOP_REROLLS_SAFETY_BOUND;
use balatro_core::{
    ActionDecision, ActionMask, OperationMode, PhaseKind, StateSnapshot, extract_action_mask,
    extract_snapshot, repair_deadlocked_pack,
};
use balatro_infer::hybrid_env::parse_deck_back;
use balatro_infer::server::{post_decide_http, serve_blocking, spawn_background};
use balatro_infer::{
    DecideRequest, DecisionEngine, choose_consumable_targets, choose_pack_card_targets,
    enrich_combat_features, smart_discard_indices,
};
use balatro_solver::{CombatSolution, solve_combat, solve_combat_with_options};
use jackdaw_core::action::Action;
use jackdaw_core::game::Game;
use jackdaw_core::rng::Rng;
use jackdaw_core::run::RunSpec;
use jackdaw_core::state::Phase;
use jackdaw_data::{CenterId, centers};
use serde::Serialize;
use serde_json::{Value, json};

#[derive(Serialize)]
struct GoldenFixture {
    snapshot: StateSnapshot,
    mask: ActionMask,
    expected_decision: ActionDecision,
}

#[derive(Serialize)]
struct TrajectoryStep {
    seed: String,
    step: usize,
    ante: u32,
    phase: PhaseKind,
    snapshot: StateSnapshot,
    mask: ActionMask,
    #[serde(skip_serializing_if = "Option::is_none")]
    combat: Option<CombatSolution>,
    action: Value,
    expected_score: Option<f64>,
    final_ante: u32,
    won: bool,
    blinds_beaten: u64,
    is_oracle: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    oracle_ev: Option<f64>,
}

fn step_game_with_decision(game: &mut Game, decision: &ActionDecision) -> Result<bool, String> {
    let Some(act_json) = &decision.action else {
        return Ok(false);
    };
    let action = Action::from_json(act_json)?;
    game.step(&action).map_err(|e| e.to_string())?;
    Ok(true)
}

fn export_fixtures(out_dir: PathBuf) -> Result<(), String> {
    fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let mut engine = DecisionEngine::heuristic();
    let mut captured: BTreeMap<&'static str, GoldenFixture> = BTreeMap::new();

    for seed_idx in 0..30 {
        if captured.len() == 5 {
            break;
        }
        let mut game = Game::new_run(&RunSpec {
            back: centers::B_RED,
            stake: 1,
            seed: format!("FIXTURE_SEED_{seed_idx}"),
            challenge: None,
        })?;

        for _ in 0..400 {
            if game.gs.phase == Phase::GameOver || captured.len() == 5 {
                break;
            }
            let snap = extract_snapshot(&game);
            let mask = extract_action_mask(&game);
            let mut combat = solve_combat(&game);
            if let Some(sol) = combat.as_mut() {
                enrich_combat_features(&snap, &mask, sol);
            }
            let req = DecideRequest {
                mode: OperationMode::Fsd,
                snapshot: snap.clone(),
                mask: mask.clone(),
                combat,
            };
            let decision = engine.decide_request(&req);

            let key = match snap.phase {
                PhaseKind::BlindSelect => Some("blind_select"),
                PhaseKind::SelectingHand => Some("selecting_hand"),
                PhaseKind::RoundEval => Some("round_eval"),
                PhaseKind::Shop => Some("shop"),
                PhaseKind::PackOpening => Some("pack_opening"),
                PhaseKind::GameOver => None,
            };
            if let Some(name) = key
                && !captured.contains_key(name)
            {
                captured.insert(
                    name,
                    GoldenFixture {
                        snapshot: snap,
                        mask,
                        expected_decision: decision.clone(),
                    },
                );
            }

            if !step_game_with_decision(&mut game, &decision)? {
                break;
            }
        }
    }

    for name in [
        "blind_select",
        "selecting_hand",
        "round_eval",
        "shop",
        "pack_opening",
    ] {
        let fixture = captured
            .get(name)
            .ok_or_else(|| format!("failed to capture fixture for phase {name}"))?;
        let path = out_dir.join(format!("{name}.json"));
        let pretty = serde_json::to_string_pretty(fixture).map_err(|e| e.to_string())?;
        fs::write(&path, format!("{pretty}\n")).map_err(|e| e.to_string())?;
        println!("wrote {}", path.display());
    }
    Ok(())
}

struct RawStepRecord {
    step: usize,
    snap: StateSnapshot,
    mask: ActionMask,
    combat: Option<CombatSolution>,
    action: Value,
    expected_score: Option<f64>,
    is_oracle: bool,
    oracle_ev: Option<f64>,
}

struct FinishedGameRecord {
    seed_idx: usize,
    final_ante: u32,
    won: bool,
    lines: Vec<String>,
}

fn serialize_game_lines(
    seed: &str,
    final_ante: u32,
    won: bool,
    blinds_beaten: u64,
    buffer: Vec<RawStepRecord>,
) -> Result<Vec<String>, String> {
    let mut lines = Vec::with_capacity(buffer.len());
    for rec in buffer {
        let phase = rec.snap.phase;
        let row = TrajectoryStep {
            seed: seed.to_string(),
            step: rec.step,
            ante: rec.snap.ante,
            phase,
            snapshot: rec.snap,
            mask: rec.mask,
            combat: rec.combat,
            action: rec.action,
            expected_score: rec.expected_score,
            final_ante,
            won,
            blinds_beaten,
            is_oracle: rec.is_oracle,
            oracle_ev: rec.oracle_ev,
        };
        lines.push(serde_json::to_string(&row).map_err(|e| e.to_string())?);
    }
    Ok(lines)
}

#[allow(clippy::too_many_arguments)]
fn export_trajectories(
    out_path: PathBuf,
    n_games: usize,
    stake: u8,
    min_ante: u32,
    mix_mid_ante: f64,
    n_threads: usize,
    seed_offset: usize,
    back: CenterId,
) -> Result<(), String> {
    let t0 = Instant::now();
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }

    let threads = n_threads.max(1).min(n_games.max(1));
    let chunk_size = n_games.div_ceil(threads);

    type ExportChunkStats = (usize, u64, u32, Vec<FinishedGameRecord>);

    let chunk_results: Vec<Result<ExportChunkStats, String>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let start = tid * chunk_size;
            if start >= n_games {
                break;
            }
            let end = (start + chunk_size).min(n_games);
            handles.push(scope.spawn(move || {
                let mut local_wins = 0usize;
                let mut local_total_ante = 0u64;
                let mut local_max_ante = 0u32;
                let mut kept: Vec<FinishedGameRecord> = Vec::new();

                for rel_i in start..end {
                    let seed_idx = seed_offset + rel_i;
                    let seed = format!("BC_DATA_{seed_idx}");
                    let mut game = Game::new_run(&RunSpec {
                        back,
                        stake,
                        seed: seed.clone(),
                        challenge: None,
                    })?;
                    let mut engine = DecisionEngine::heuristic();
                    let mut buffer: Vec<RawStepRecord> = Vec::new();
                    let mut steps = 0usize;
                    let mut blinds_beaten = 0u64;

                    while game.gs.phase != Phase::GameOver && steps < 2000 {
                        let snap = extract_snapshot(&game);
                        let mask = extract_action_mask(&game);
                        let mut combat = solve_combat(&game);
                        if let Some(sol) = combat.as_mut() {
                            enrich_combat_features(&snap, &mask, sol);
                        }
                        let req = DecideRequest {
                            mode: OperationMode::Fsd,
                            snapshot: snap.clone(),
                            mask: mask.clone(),
                            combat: combat.clone(),
                        };
                        let decision = engine.decide_request(&req);
                        let Some(act_val) = decision.action.clone() else {
                            break;
                        };
                        let exp_score = decision.expected_score;
                        let was_selecting = game.gs.phase == Phase::SelectingHand;
                        if !step_game_with_decision(&mut game, &decision)? {
                            break;
                        }
                        if was_selecting && game.gs.phase == Phase::RoundEval {
                            blinds_beaten += 1;
                        }
                        buffer.push(RawStepRecord {
                            step: steps,
                            snap,
                            mask,
                            combat: if was_selecting { combat } else { None },
                            action: act_val,
                            expected_score: exp_score,
                            is_oracle: false,
                            oracle_ev: None,
                        });
                        steps += 1;
                    }

                    let final_ante = game.gs.round_resets.ante.max(1.0) as u32;
                    let won = balatro_core::is_true_win(&game.gs);
                    if won {
                        local_wins += 1;
                    }
                    local_total_ante += u64::from(final_ante);
                    local_max_ante = local_max_ante.max(final_ante);

                    let is_high = won || final_ante >= min_ante;
                    let is_mid =
                        mix_mid_ante > 0.0 && !is_high && (4..min_ante).contains(&final_ante);
                    if is_high || is_mid {
                        let lines =
                            serialize_game_lines(&seed, final_ante, won, blinds_beaten, buffer)?;
                        kept.push(FinishedGameRecord {
                            seed_idx,
                            final_ante,
                            won,
                            lines,
                        });
                    }
                }

                Ok((local_wins, local_total_ante, local_max_ante, kept))
            }));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err("worker thread panicked".to_string()))
            })
            .collect()
    });

    let mut wins = 0usize;
    let mut total_ante = 0u64;
    let mut max_ante = 0u32;
    let mut high_records: Vec<FinishedGameRecord> = Vec::new();
    let mut mid_records: Vec<FinishedGameRecord> = Vec::new();

    for res in chunk_results {
        let (lw, la, lmax, recs) = res?;
        wins += lw;
        total_ante += la;
        max_ante = max_ante.max(lmax);
        for rec in recs {
            if rec.won || rec.final_ante >= min_ante {
                high_records.push(rec);
            } else {
                mid_records.push(rec);
            }
        }
    }

    let mut selected_mid: Vec<FinishedGameRecord> = Vec::new();
    if mix_mid_ante > 0.0 && !mid_records.is_empty() && !high_records.is_empty() {
        let clamped_p = mix_mid_ante.clamp(0.0, 0.95);
        let desired_mid =
            ((high_records.len() as f64) * clamped_p / (1.0 - clamped_p)).round() as usize;
        let keep_count = desired_mid.min(mid_records.len());
        if keep_count > 0 {
            let total_mid = mid_records.len();
            let mut chosen_flags = vec![false; total_mid];
            for k in 0..keep_count {
                let idx = (k * total_mid) / keep_count;
                chosen_flags[idx] = true;
            }
            for (flag, rec) in chosen_flags.into_iter().zip(mid_records) {
                if flag {
                    selected_mid.push(rec);
                }
            }
        }
    }

    let exported_high_ante = high_records.len();
    let exported_won = high_records.iter().filter(|r| r.won).count();
    let exported_mid_ante = selected_mid.len();
    let mut final_records = high_records;
    final_records.extend(selected_mid);
    final_records.sort_by_key(|r| r.seed_idx);

    let file = File::create(&out_path).map_err(|e| e.to_string())?;
    let mut writer = BufWriter::new(file);
    let mut exported_steps = 0usize;
    let exported_games = final_records.len();
    for rec in &final_records {
        for line in &rec.lines {
            writer
                .write_all(line.as_bytes())
                .map_err(|e| e.to_string())?;
            writer.write_all(b"\n").map_err(|e| e.to_string())?;
            exported_steps += 1;
        }
    }
    writer.flush().map_err(|e| e.to_string())?;

    let summary = serde_json::json!({
        "output": out_path.display().to_string(),
        "games": n_games,
        "stake": stake,
        "min_ante": min_ante,
        "mix_mid_ante": mix_mid_ante,
        "threads": threads,
        "exported_games": exported_games,
        "exported_won": exported_won,
        "exported_high_ante": exported_high_ante,
        "exported_mid_ante": exported_mid_ante,
        "mid_ante_share": if exported_games > 0 { exported_mid_ante as f64 / exported_games as f64 } else { 0.0 },
        "exported_steps": exported_steps,
        "wins": wins,
        "win_rate": wins as f64 / (n_games.max(1) as f64),
        "mean_ante": total_ante as f64 / (n_games.max(1) as f64),
        "max_ante": max_ante,
        "elapsed_s": t0.elapsed().as_secs_f64(),
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&summary).unwrap_or_else(|_| "{}".to_string())
    );
    Ok(())
}

fn oracle_candidates(
    phase: Phase,
    mask: &ActionMask,
    heuristic_act: Option<&Value>,
    rerolls_this_shop: usize,
) -> Vec<Value> {
    let mut raw: Vec<Value> = Vec::new();
    match phase {
        Phase::Shop => {
            if mask.can_next_round {
                raw.push(json!(["NextRound"]));
            }
            if mask.can_reroll && rerolls_this_shop < MAX_SHOP_REROLLS_SAFETY_BOUND {
                raw.push(json!(["Reroll"]));
            }
            for &idx in &mask.redeemable_voucher_indices {
                raw.push(json!(["RedeemVoucher", idx]));
            }
            for choice in &mask.buy_and_use_choices {
                raw.push(json!(["BuyAndUse", choice.index, choice.targets]));
            }
            for &idx in &mask.buyable_shop_indices {
                raw.push(json!(["BuyCard", idx]));
            }
            for &idx in &mask.openable_booster_indices {
                raw.push(json!(["OpenBooster", idx]));
            }
        }
        Phase::PackOpening => {
            for choice in &mask.pickable_pack_choices {
                raw.push(json!(["PickPackCard", choice.index, choice.targets]));
            }
            if mask.can_skip_pack {
                raw.push(json!(["SkipPack"]));
            }
        }
        _ => {}
    }

    let mut ordered: Vec<Value> = Vec::with_capacity(8);
    if let Some(h) = heuristic_act
        && raw.contains(h)
    {
        ordered.push(h.clone());
    }
    for cand in raw {
        if ordered.len() >= 8 {
            break;
        }
        if !ordered.contains(&cand) {
            ordered.push(cand);
        }
    }
    ordered
}

fn rollout_candidate_ev(
    base_game: &Game,
    candidate_json: &Value,
    seed_idx: usize,
    step: usize,
    base_steps: usize,
    base_blinds_beaten: u64,
    rollouts: usize,
) -> Option<f64> {
    let cand_action = Action::from_json(candidate_json).ok()?;
    let mut branch_game = base_game.clone();
    let mut wins = 0usize;
    let mut sum_ante = 0.0_f64;
    let mut sum_blinds = 0.0_f64;
    let mut valid_rollouts = 0usize;

    for k in 0..rollouts {
        branch_game.clone_from(base_game);
        branch_game.gs.rng = Rng::new(&format!("ORACLE_{seed_idx}_{step}_{k}"));

        let was_selecting = branch_game.gs.phase == Phase::SelectingHand;
        if branch_game.step(&cand_action).is_err() {
            continue;
        }
        let mut blinds_beaten = base_blinds_beaten
            + u64::from(was_selecting && branch_game.gs.phase == Phase::RoundEval);
        let mut sim_steps = base_steps + 1;
        let mut sim_engine = DecisionEngine::heuristic();

        while branch_game.gs.phase != Phase::GameOver && sim_steps < 2000 {
            let snap = extract_snapshot(&branch_game);
            let mask = extract_action_mask(&branch_game);
            let mut combat = solve_combat(&branch_game);
            if let Some(sol) = combat.as_mut() {
                enrich_combat_features(&snap, &mask, sol);
            }
            let req = DecideRequest {
                mode: OperationMode::Fsd,
                snapshot: snap,
                mask,
                combat,
            };
            let decision = sim_engine.decide_request(&req);
            let Some(act_val) = decision.action else {
                break;
            };
            let Ok(act) = Action::from_json(&act_val) else {
                break;
            };
            let sim_selecting = branch_game.gs.phase == Phase::SelectingHand;
            if branch_game.step(&act).is_err() {
                break;
            }
            if sim_selecting && branch_game.gs.phase == Phase::RoundEval {
                blinds_beaten += 1;
            }
            sim_steps += 1;
        }

        valid_rollouts += 1;
        if balatro_core::is_true_win(&branch_game.gs) {
            wins += 1;
        }
        sum_ante += branch_game.gs.round_resets.ante.max(1.0);
        sum_blinds += blinds_beaten as f64;
    }

    if valid_rollouts == 0 {
        return None;
    }
    let k_f = valid_rollouts as f64;
    let win_rate = wins as f64 / k_f;
    let mean_ante = sum_ante / k_f;
    let mean_blinds = sum_blinds / k_f;
    Some(win_rate * 100.0 + mean_ante * 10.0 + mean_blinds)
}

fn export_oracle(
    out_path: PathBuf,
    n_games: usize,
    stake: u8,
    rollouts: usize,
    n_threads: usize,
    seed_offset: usize,
    back: CenterId,
) -> Result<(), String> {
    let t0 = Instant::now();
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }

    let threads = n_threads.max(1).min(n_games.max(1));
    let next_idx = AtomicUsize::new(0);

    type OracleChunkStats = (usize, u64, u32, u64, usize, usize, Vec<FinishedGameRecord>);

    let chunk_results: Vec<Result<OracleChunkStats, String>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for _tid in 0..threads {
            let next_ref = &next_idx;
            handles.push(scope.spawn(move || {
                let mut local_wins = 0usize;
                let mut local_total_ante = 0u64;
                let mut local_max_ante = 0u32;
                let mut local_total_blinds = 0u64;
                let mut local_oracle_decisions = 0usize;
                let mut local_oracle_overrides = 0usize;
                let mut records: Vec<FinishedGameRecord> = Vec::new();

                loop {
                    let rel_i = next_ref.fetch_add(1, Ordering::Relaxed);
                    if rel_i >= n_games {
                        break;
                    }
                    let seed_idx = seed_offset + rel_i;
                    let seed = format!("ORACLE_DATA_{seed_idx}");
                    let mut game = Game::new_run(&RunSpec {
                        back,
                        stake,
                        seed: seed.clone(),
                        challenge: None,
                    })?;
                    let mut engine = DecisionEngine::heuristic();
                    let mut buffer: Vec<RawStepRecord> = Vec::new();
                    let mut steps = 0usize;
                    let mut blinds_beaten = 0u64;
                    let mut rerolls_this_shop = 0usize;
                    let mut last_phase: Option<Phase> = None;

                    while game.gs.phase != Phase::GameOver && steps < 2000 {
                        if last_phase != Some(game.gs.phase) {
                            if game.gs.phase != Phase::Shop {
                                rerolls_this_shop = 0;
                            }
                            last_phase = Some(game.gs.phase);
                        }

                        let snap = extract_snapshot(&game);
                        let mask = extract_action_mask(&game);
                        let mut combat = solve_combat(&game);
                        if let Some(sol) = combat.as_mut() {
                            enrich_combat_features(&snap, &mask, sol);
                        }
                        let req = DecideRequest {
                            mode: OperationMode::Fsd,
                            snapshot: snap.clone(),
                            mask: mask.clone(),
                            combat: combat.clone(),
                        };
                        let heur_decision = engine.decide_request(&req);
                        let Some(heur_act) = heur_decision.action.clone() else {
                            break;
                        };
                        let exp_score = heur_decision.expected_score;

                        let candidates =
                            if matches!(game.gs.phase, Phase::Shop | Phase::PackOpening) {
                                oracle_candidates(
                                    game.gs.phase,
                                    &mask,
                                    Some(&heur_act),
                                    rerolls_this_shop,
                                )
                            } else {
                                Vec::new()
                            };

                        let (chosen_act, is_oracle, oracle_ev) = if candidates.len() >= 2 {
                            let mut best_act = heur_act.clone();
                            let mut best_ev = f64::NEG_INFINITY;
                            for cand in &candidates {
                                if let Some(ev) = rollout_candidate_ev(
                                    &game,
                                    cand,
                                    seed_idx,
                                    steps,
                                    steps,
                                    blinds_beaten,
                                    rollouts,
                                ) && ev > best_ev + 1e-9
                                {
                                    best_ev = ev;
                                    best_act = cand.clone();
                                }
                            }
                            local_oracle_decisions += 1;
                            if best_act != heur_act {
                                local_oracle_overrides += 1;
                            }
                            (
                                best_act,
                                true,
                                if best_ev.is_finite() {
                                    Some(best_ev)
                                } else {
                                    None
                                },
                            )
                        } else {
                            (heur_act, false, None)
                        };

                        if game.gs.phase == Phase::Shop
                            && chosen_act.get(0).and_then(Value::as_str) == Some("Reroll")
                        {
                            rerolls_this_shop += 1;
                        }

                        let Ok(action) = Action::from_json(&chosen_act) else {
                            break;
                        };
                        let was_selecting = game.gs.phase == Phase::SelectingHand;
                        if game.step(&action).is_err() {
                            break;
                        }
                        if was_selecting && game.gs.phase == Phase::RoundEval {
                            blinds_beaten += 1;
                        }
                        buffer.push(RawStepRecord {
                            step: steps,
                            snap,
                            mask,
                            combat: if was_selecting { combat } else { None },
                            action: chosen_act,
                            expected_score: exp_score,
                            is_oracle,
                            oracle_ev,
                        });
                        steps += 1;
                    }

                    let final_ante = game.gs.round_resets.ante.max(1.0) as u32;
                    let won = balatro_core::is_true_win(&game.gs);
                    if won {
                        local_wins += 1;
                    }
                    local_total_ante += u64::from(final_ante);
                    local_max_ante = local_max_ante.max(final_ante);
                    local_total_blinds += blinds_beaten;

                    let lines =
                        serialize_game_lines(&seed, final_ante, won, blinds_beaten, buffer)?;
                    records.push(FinishedGameRecord {
                        seed_idx,
                        final_ante,
                        won,
                        lines,
                    });
                }

                Ok((
                    local_wins,
                    local_total_ante,
                    local_max_ante,
                    local_total_blinds,
                    local_oracle_decisions,
                    local_oracle_overrides,
                    records,
                ))
            }));
        }
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err("oracle worker panicked".to_string()))
            })
            .collect()
    });

    let mut wins = 0usize;
    let mut total_ante = 0u64;
    let mut max_ante = 0u32;
    let mut total_blinds = 0u64;
    let mut oracle_decisions = 0usize;
    let mut oracle_overrides = 0usize;
    let mut all_records: Vec<FinishedGameRecord> = Vec::with_capacity(n_games);

    for res in chunk_results {
        let (lw, la, lmax, lb, od, oo, recs) = res?;
        wins += lw;
        total_ante += la;
        max_ante = max_ante.max(lmax);
        total_blinds += lb;
        oracle_decisions += od;
        oracle_overrides += oo;
        all_records.extend(recs);
    }

    all_records.sort_by_key(|r| r.seed_idx);
    let file = File::create(&out_path).map_err(|e| e.to_string())?;
    let mut writer = BufWriter::new(file);
    let mut total_steps = 0usize;
    for rec in &all_records {
        for line in &rec.lines {
            writer
                .write_all(line.as_bytes())
                .map_err(|e| e.to_string())?;
            writer.write_all(b"\n").map_err(|e| e.to_string())?;
            total_steps += 1;
        }
    }
    writer.flush().map_err(|e| e.to_string())?;

    let summary = serde_json::json!({
        "output": out_path.display().to_string(),
        "games": n_games,
        "stake": stake,
        "rollouts": rollouts,
        "threads": threads,
        "wins": wins,
        "win_rate": wins as f64 / (n_games.max(1) as f64),
        "mean_ante": total_ante as f64 / (n_games.max(1) as f64),
        "max_ante": max_ante,
        "mean_blinds_beaten": total_blinds as f64 / (n_games.max(1) as f64),
        "oracle_decisions": oracle_decisions,
        "oracle_overrides": oracle_overrides,
        "override_rate": oracle_overrides as f64 / (oracle_decisions.max(1) as f64),
        "total_steps": total_steps,
        "elapsed_s": t0.elapsed().as_secs_f64(),
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&summary).unwrap_or_else(|_| "{}".to_string())
    );
    Ok(())
}

fn percentile_ms(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn run_arena(
    addr: std::net::SocketAddr,
    n_games: usize,
    stake: u8,
    external_mode: bool,
    seed_prefix: &str,
    seed_offset: usize,
    back: CenterId,
) -> Result<(), String> {
    let t0 = Instant::now();
    let mut completed = 0usize;
    let mut softlocks = 0usize;
    let mut refused_actions = 0usize;
    let mut guard_overrides = 0usize;
    let mut wins = 0usize;
    let mut total_steps = 0usize;
    let mut http_calls = 0usize;
    let mut total_ante = 0u64;
    let mut max_ante = 0u32;
    let mut total_blinds = 0u64;
    let mut latency_sum_ms = 0.0_f64;
    let mut latencies_ms: Vec<f64> = Vec::new();
    let mut ante_dist: BTreeMap<u32, usize> = BTreeMap::new();

    // Failure & tactical telemetry (for Schema v1.0 handoff reports)
    let mut death_by_ante = [0usize; 8];
    let mut boss_deaths: BTreeMap<String, usize> = BTreeMap::new();
    let mut shop_exit_count = 0usize;
    let mut shop_exit_dollars_sum = 0.0_f64;
    let mut shop_exit_at_cap_count = 0usize;
    let mut total_rerolls = 0usize;
    let mut ante4_jokers_sum = 0.0_f64;
    let mut ante4_jokers_samples = 0usize;
    let mut oneshot_opportunities = 0usize;
    let mut missed_oneshot_clears = 0usize;
    let mut discard_eval_total = 0usize;
    let mut discard_zero_gain = 0usize;
    let mut dead_runs = 0usize;
    let mut unused_consumables_at_death_sum = 0.0_f64;
    let mut hand_play_count = 0usize;
    let mut hand_discard_count = 0usize;
    let mut shop_buy_count = 0usize;
    let mut shop_reroll_count = 0usize;
    let mut shop_next_round_count = 0usize;

    for i in 0..n_games {
        let mut game = Game::new_run(&RunSpec {
            back,
            stake,
            seed: format!("{seed_prefix}{}", seed_offset + i),
            challenge: None,
        })?;

        let mut steps = 0usize;
        let max_steps = 2000usize;
        let mut blinds_beaten = 0u64;
        let mut swaps_this_hand = 0usize;
        let mut rerolls_this_shop = 0usize;
        let mut last_phase: Option<Phase> = None;
        let mut last_blind_name: Option<String> = None;
        let mut last_blind_is_boss = false;
        let mut last_consumables_len = 0usize;
        let mut recorded_ante4_jokers = false;
        let mut pending_discard_prev_score: Option<f64> = None;

        while game.gs.phase != Phase::GameOver && steps < max_steps {
            if last_phase != Some(game.gs.phase) {
                if game.gs.phase != Phase::SelectingHand {
                    swaps_this_hand = 0;
                    pending_discard_prev_score = None;
                }
                if game.gs.phase != Phase::Shop {
                    rerolls_this_shop = 0;
                }
                last_phase = Some(game.gs.phase);
            }

            let snap = extract_snapshot(&game);
            let mask = extract_action_mask(&game);
            let mut combat = solve_combat(&game);
            if let Some(sol) = combat.as_mut() {
                enrich_combat_features(&snap, &mask, sol);
            }

            last_consumables_len = snap.consumables.len();
            if let Some(ref b) = snap.blind {
                last_blind_name = Some(b.name.to_string());
                last_blind_is_boss = b.is_boss;
            }
            if !recorded_ante4_jokers && snap.ante == 4 && game.gs.phase == Phase::SelectingHand {
                ante4_jokers_sum += snap.jokers.len() as f64;
                ante4_jokers_samples += 1;
                recorded_ante4_jokers = true;
            }
            if game.gs.phase == Phase::SelectingHand
                && let Some(prev_score) = pending_discard_prev_score.take()
            {
                let cur_score = combat.as_ref().map_or(0.0, |c| c.expected_score);
                discard_eval_total += 1;
                if cur_score <= prev_score {
                    discard_zero_gain += 1;
                }
            }

            let snap_dollars = snap.dollars;
            let snap_interest_cap = snap.interest_cap;
            let cur_combat_clears = combat.as_ref().is_some_and(|c| c.clears_blind);
            let cur_combat_score = combat.as_ref().map(|c| c.expected_score);

            let action_json = if external_mode {
                if game.gs.phase == Phase::RoundEval && mask.can_cash_out {
                    serde_json::json!(["CashOut"])
                } else if game.gs.phase == Phase::SelectingHand
                    && let Some(ref sol) = combat
                    && let Some(&swap_idx) = sol.joker_swaps.first()
                    && swaps_this_hand < 4
                {
                    swaps_this_hand += 1;
                    serde_json::json!(["SwapJokersRight", swap_idx])
                } else {
                    let req = DecideRequest {
                        mode: OperationMode::Fsd,
                        snapshot: snap.clone(),
                        mask: mask.clone(),
                        combat: combat.clone(),
                    };
                    let dec = post_decide_http(addr, &req)?;
                    http_calls += 1;
                    latency_sum_ms += dec.latency_ms;
                    latencies_ms.push(dec.latency_ms);
                    let mut chosen = dec.action.ok_or_else(|| "missing action".to_string())?;
                    let op = chosen.get(0).and_then(Value::as_str);

                    if op == Some("UseConsumable")
                        && let Some(idx) = chosen.get(1).and_then(Value::as_u64).map(|v| v as usize)
                        && let Some(choice) = mask
                            .usable_consumable_choices
                            .iter()
                            .find(|c| c.index == idx)
                    {
                        if choice.targets.is_some()
                            && let Some(tgts) = choose_consumable_targets(&snap, &mask, idx)
                        {
                            chosen = serde_json::json!(["UseConsumable", idx, tgts]);
                        } else {
                            chosen = serde_json::json!(["UseConsumable", idx, Value::Null]);
                        }
                        swaps_this_hand = 0;
                    } else if op == Some("PickPackCard")
                        && let Some(idx) = chosen.get(1).and_then(Value::as_u64).map(|v| v as usize)
                        && let Some(choice) =
                            mask.pickable_pack_choices.iter().find(|c| c.index == idx)
                    {
                        if choice.targets.is_some()
                            && let Some(tgts) = choose_pack_card_targets(&snap, &mask, idx)
                        {
                            chosen = serde_json::json!(["PickPackCard", idx, tgts]);
                        } else {
                            chosen = serde_json::json!(["PickPackCard", idx, Value::Null]);
                        }
                    } else if game.gs.phase == Phase::SelectingHand {
                        if matches!(
                            op,
                            Some("PlayHand") | Some("SwapJokersRight") | Some("SwapJokersLeft")
                        ) && let Some(ref sol) = combat
                        {
                            chosen = serde_json::json!(["PlayHand", sol.play_indices]);
                            swaps_this_hand = 0;
                        } else if op == Some("Discard") {
                            let picks = smart_discard_indices(&snap, &mask, combat.as_ref());
                            if !picks.is_empty() {
                                chosen = serde_json::json!(["Discard", picks]);
                            }
                            swaps_this_hand = 0;
                        } else if op == Some("SellCard") {
                            swaps_this_hand = 0;
                        }
                    } else if game.gs.phase == Phase::Shop && op == Some("Reroll") {
                        if rerolls_this_shop >= MAX_SHOP_REROLLS_SAFETY_BOUND {
                            chosen = serde_json::json!(["NextRound"]);
                            guard_overrides += 1;
                        } else {
                            rerolls_this_shop += 1;
                        }
                    }
                    chosen
                }
            } else {
                let req = DecideRequest {
                    mode: OperationMode::Fsd,
                    snapshot: snap,
                    mask,
                    combat,
                };
                let dec = post_decide_http(addr, &req)?;
                http_calls += 1;
                latency_sum_ms += dec.latency_ms;
                latencies_ms.push(dec.latency_ms);
                let Some(act) = dec.action else {
                    softlocks += 1;
                    break;
                };
                act
            };

            let op_str = action_json.get(0).and_then(Value::as_str);
            if game.gs.phase == Phase::SelectingHand {
                if cur_combat_clears {
                    oneshot_opportunities += 1;
                    if op_str == Some("Discard") {
                        missed_oneshot_clears += 1;
                    }
                }
                match op_str {
                    Some("PlayHand") => hand_play_count += 1,
                    Some("Discard") => {
                        hand_discard_count += 1;
                        pending_discard_prev_score = cur_combat_score;
                    }
                    _ => {}
                }
            } else if game.gs.phase == Phase::Shop {
                match op_str {
                    Some("BuyCard")
                    | Some("BuyAndUse")
                    | Some("RedeemVoucher")
                    | Some("OpenBooster") => shop_buy_count += 1,
                    Some("Reroll") => {
                        shop_reroll_count += 1;
                        total_rerolls += 1;
                    }
                    Some("NextRound") => {
                        shop_next_round_count += 1;
                        shop_exit_count += 1;
                        shop_exit_dollars_sum += snap_dollars as f64;
                        if snap_dollars >= snap_interest_cap {
                            shop_exit_at_cap_count += 1;
                        }
                    }
                    _ => {}
                }
            }

            let was_selecting = game.gs.phase == Phase::SelectingHand;
            let action = match Action::from_json(&action_json) {
                Ok(a) => a,
                Err(err) => {
                    refused_actions += 1;
                    eprintln!("game {i} invalid action JSON {action_json}: {err}");
                    break;
                }
            };
            match game.step(&action) {
                Ok(()) => {
                    steps += 1;
                    if was_selecting && game.gs.phase == Phase::RoundEval {
                        blinds_beaten += 1;
                    }
                }
                Err(err) => {
                    refused_actions += 1;
                    eprintln!("game {i} step refused ({action_json}): {err}");
                    break;
                }
            }
        }

        if steps >= max_steps && game.gs.phase != Phase::GameOver {
            softlocks += 1;
        } else {
            completed += 1;
        }

        let ante = game.gs.round_resets.ante.max(1.0) as u32;
        if balatro_core::is_true_win(&game.gs) {
            wins += 1;
        } else {
            dead_runs += 1;
            let d_idx = (ante.clamp(1, 8) - 1) as usize;
            death_by_ante[d_idx] += 1;
            unused_consumables_at_death_sum += last_consumables_len as f64;
            if last_blind_is_boss && let Some(ref bname) = last_blind_name {
                *boss_deaths.entry(bname.clone()).or_insert(0) += 1;
            }
        }
        total_steps += steps;
        total_ante += u64::from(ante);
        max_ante = max_ante.max(ante);
        total_blinds += blinds_beaten;
        *ante_dist.entry(ante).or_insert(0) += 1;
    }

    latencies_ms.sort_by(|a, b| a.total_cmp(b));
    let latency_p50_ms = percentile_ms(&latencies_ms, 0.50);
    let latency_p95_ms = percentile_ms(&latencies_ms, 0.95);

    let mut killer_vec: Vec<(String, usize)> = boss_deaths.into_iter().collect();
    killer_vec.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let top_killers: Vec<Value> = killer_vec
        .into_iter()
        .take(5)
        .map(|(boss, deaths)| json!({ "boss": boss, "deaths": deaths }))
        .collect();

    let hand_total = (hand_play_count + hand_discard_count).max(1) as f64;
    let shop_total = (shop_buy_count + shop_reroll_count + shop_next_round_count).max(1) as f64;

    let elapsed = t0.elapsed().as_secs_f64();
    let summary = serde_json::json!({
        "games": n_games,
        "stake": stake,
        "seed_prefix": seed_prefix,
        "completed": completed,
        "softlocks": softlocks,
        "refused_actions": refused_actions,
        "guard_overrides": guard_overrides,
        "wins": wins,
        "win_rate": wins as f64 / n_games as f64,
        "mean_ante": total_ante as f64 / n_games as f64,
        "max_ante": max_ante,
        "mean_blinds_beaten": total_blinds as f64 / n_games as f64,
        "mean_episode_len": total_steps as f64 / n_games as f64,
        "ante_distribution": ante_dist,
        "total_steps": total_steps,
        "http_calls": http_calls,
        "mean_decision_latency_ms": latency_sum_ms / (http_calls.max(1) as f64),
        "latency_p50_ms": latency_p50_ms,
        "latency_p95_ms": latency_p95_ms,
        "failure_telemetry": {
            "death_by_ante": {
                "ante_1": death_by_ante[0],
                "ante_2": death_by_ante[1],
                "ante_3": death_by_ante[2],
                "ante_4": death_by_ante[3],
                "ante_5": death_by_ante[4],
                "ante_6": death_by_ante[5],
                "ante_7": death_by_ante[6],
                "ante_8": death_by_ante[7],
            },
            "top_killer_bosses": top_killers,
            "economy_health": {
                "mean_dollars_at_shop_exit": shop_exit_dollars_sum / (shop_exit_count.max(1) as f64),
                "pct_rounds_at_interest_cap_25": (shop_exit_at_cap_count as f64 / (shop_exit_count.max(1) as f64)) * 100.0,
                "mean_rerolls_per_run": total_rerolls as f64 / (n_games.max(1) as f64),
                "mean_jokers_held_ante4": ante4_jokers_sum / (ante4_jokers_samples.max(1) as f64),
            },
            "tactical_errors": {
                "missed_oneshot_clear_rate_pct": (missed_oneshot_clears as f64 / (oneshot_opportunities.max(1) as f64)) * 100.0,
                "zero_score_discard_waste_rate_pct": (discard_zero_gain as f64 / (discard_eval_total.max(1) as f64)) * 100.0,
                "unused_consumables_at_death_avg": unused_consumables_at_death_sum / (dead_runs.max(1) as f64),
            },
            "phase_action_distribution": {
                "selecting_hand_play_pct": (hand_play_count as f64 / hand_total) * 100.0,
                "selecting_hand_discard_pct": (hand_discard_count as f64 / hand_total) * 100.0,
                "shop_buy_pct": (shop_buy_count as f64 / shop_total) * 100.0,
                "shop_reroll_pct": (shop_reroll_count as f64 / shop_total) * 100.0,
                "shop_next_round_pct": (shop_next_round_count as f64 / shop_total) * 100.0,
            }
        },
        "elapsed_s": elapsed,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&summary).unwrap_or_else(|_| "{}".to_string())
    );
    Ok(())
}

fn run_benchmark(
    n_games: usize,
    stake: u8,
    seed_prefix: &str,
    seed_offset: usize,
    back: CenterId,
) -> Result<(), String> {
    let addr = spawn_background("127.0.0.1:0").map_err(|e| e.to_string())?;
    println!(
        "Sidecar bound on http://{addr} | running {n_games} headless E2E games (stake={stake}, prefix={seed_prefix}, offset={seed_offset}, deck={})...",
        back.key()
    );
    run_arena(addr, n_games, stake, false, seed_prefix, seed_offset, back)
}

fn build_env_state_json(
    game: &Game,
    blinds_beaten: u64,
    refused: bool,
    refused_error: Option<String>,
    combat: Option<&CombatSolution>,
) -> Value {
    let snap = extract_snapshot(game);
    let mask = extract_action_mask(game);
    json!({
        "snapshot": snap,
        "mask": mask,
        "combat": combat,
        "done": game.gs.phase == Phase::GameOver,
        "won": balatro_core::is_true_win(&game.gs),
        "ante": game.gs.round_resets.ante.max(1.0) as u32,
        "blinds_beaten": blinds_beaten,
        "dollars": snap.dollars,
        "chips": snap.chips,
        "blind_chips": snap.blind_chips,
        "refused": refused,
        "refused_error": refused_error,
    })
}

fn advance_env_auto_steps(game: &mut Game, swaps_this_hand: &mut usize) -> Option<CombatSolution> {
    loop {
        if game.gs.phase == Phase::GameOver {
            return None;
        }
        if game.gs.phase == Phase::RoundEval {
            let mask = extract_action_mask(game);
            let act = balatro_core::action_map::cash_out_action();
            if mask.can_cash_out && game.step(&act).is_ok() {
                *swaps_this_hand = 0;
                continue;
            }
            return None;
        }
        if game.gs.phase == Phase::SelectingHand {
            let check_swaps = *swaps_this_hand < 4;
            let mut combat = solve_combat_with_options(game, check_swaps);
            if check_swaps
                && let Some(ref sol) = combat
                && let Some(&swap_idx) = sol.joker_swaps.first()
            {
                let act = balatro_core::action_map::swap_jokers_right_action(swap_idx);
                if game.step(&act).is_ok() {
                    *swaps_this_hand += 1;
                    continue;
                }
            }
            if let Some(sol) = combat.as_mut() {
                let snap = extract_snapshot(game);
                let mask = extract_action_mask(game);
                enrich_combat_features(&snap, &mask, sol);
            }
            return combat;
        }
        return None;
    }
}

fn run_env_stdio() -> Result<(), String> {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = BufWriter::new(stdout.lock());

    let mut game: Option<Game> = None;
    let mut stored_combat: Option<CombatSolution> = None;
    let mut blinds_beaten = 0u64;
    let mut swaps_this_hand = 0usize;
    let mut rerolls_this_shop = 0usize;

    for line_res in stdin.lock().lines() {
        let line = line_res.map_err(|e| e.to_string())?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: Value = serde_json::from_str(trimmed).map_err(|e| e.to_string())?;
        let cmd = req.get("cmd").and_then(Value::as_str).unwrap_or("");
        match cmd {
            "close" => break,
            "reset" => {
                let seed = req
                    .get("seed")
                    .and_then(Value::as_str)
                    .unwrap_or("HYBRID_ENV_0")
                    .to_string();
                let stake = req.get("stake").and_then(Value::as_u64).unwrap_or(1) as u8;
                let deck_key = req
                    .get("deck")
                    .or_else(|| req.get("back"))
                    .and_then(Value::as_str)
                    .unwrap_or("b_red");
                let back = parse_deck_back(deck_key)?;
                let mut g = Game::new_run(&RunSpec {
                    back,
                    stake,
                    seed,
                    challenge: None,
                })?;
                blinds_beaten = 0;
                swaps_this_hand = 0;
                rerolls_this_shop = 0;
                stored_combat = advance_env_auto_steps(&mut g, &mut swaps_this_hand);
                repair_deadlocked_pack(&mut g);
                let payload =
                    build_env_state_json(&g, blinds_beaten, false, None, stored_combat.as_ref());
                serde_json::to_writer(&mut out, &payload).map_err(|e| e.to_string())?;
                out.write_all(b"\n").map_err(|e| e.to_string())?;
                out.flush().map_err(|e| e.to_string())?;
                game = Some(g);
            }
            "step" => {
                let Some(ref mut g) = game else {
                    return Err("env step called before reset".to_string());
                };
                // Mirror `HybridEnvCore::step` / `NativeEvalArena`: auto-swap and per-shop
                // reroll caps must reset whenever the current phase is not selecting_hand /
                // shop, respectively. (Previously `last_phase` was overwritten post-step, so
                // the reset branch never fired and Python/env-stdio diverged from the native
                // evaluator after the first 3 rerolls.)
                if g.gs.phase != Phase::SelectingHand {
                    swaps_this_hand = 0;
                }
                if g.gs.phase != Phase::Shop {
                    rerolls_this_shop = 0;
                }

                let raw_act = req
                    .get("action")
                    .cloned()
                    .ok_or_else(|| "missing action in step command".to_string())?;
                let mask = extract_action_mask(g);
                let combat = stored_combat.as_ref();
                let op = raw_act.get(0).and_then(Value::as_str);

                let chosen_json = if op == Some("UseConsumable")
                    && let Some(idx) = raw_act.get(1).and_then(Value::as_u64).map(|v| v as usize)
                    && let Some(choice) = mask
                        .usable_consumable_choices
                        .iter()
                        .find(|c| c.index == idx)
                {
                    swaps_this_hand = 0;
                    let snap = extract_snapshot(g);
                    if choice.targets.is_some()
                        && let Some(tgts) = choose_consumable_targets(&snap, &mask, idx)
                    {
                        json!(["UseConsumable", idx, tgts])
                    } else {
                        json!(["UseConsumable", idx, Value::Null])
                    }
                } else if op == Some("PickPackCard")
                    && let Some(idx) = raw_act.get(1).and_then(Value::as_u64).map(|v| v as usize)
                    && let Some(choice) = mask.pickable_pack_choices.iter().find(|c| c.index == idx)
                {
                    let snap = extract_snapshot(g);
                    if choice.targets.is_some()
                        && let Some(tgts) = choose_pack_card_targets(&snap, &mask, idx)
                    {
                        json!(["PickPackCard", idx, tgts])
                    } else {
                        json!(["PickPackCard", idx, Value::Null])
                    }
                } else if g.gs.phase == Phase::SelectingHand {
                    if matches!(
                        op,
                        Some("PlayHand") | Some("SwapJokersRight") | Some("SwapJokersLeft")
                    ) {
                        swaps_this_hand = 0;
                        if let Some(sol) = combat {
                            json!(["PlayHand", sol.play_indices])
                        } else if !mask.forced_hand_indices.is_empty() {
                            let forced: Vec<usize> =
                                mask.forced_hand_indices.iter().take(5).copied().collect();
                            json!(["PlayHand", forced])
                        } else {
                            json!(["PlayHand", [0]])
                        }
                    } else if op == Some("Discard") {
                        swaps_this_hand = 0;
                        let snap = extract_snapshot(g);
                        let mut picks = smart_discard_indices(&snap, &mask, combat);
                        if picks.is_empty() {
                            picks = mask.forced_hand_indices;
                            for i in 0..snap.hand.len() {
                                if picks.len() >= 5 {
                                    break;
                                }
                                if !picks.contains(&i) {
                                    picks.push(i);
                                }
                            }
                            picks.truncate(5);
                        }
                        json!(["Discard", picks])
                    } else {
                        if op == Some("SellCard") {
                            swaps_this_hand = 0;
                        }
                        raw_act
                    }
                } else if g.gs.phase == Phase::Shop && op == Some("Reroll") {
                    if rerolls_this_shop >= MAX_SHOP_REROLLS_SAFETY_BOUND {
                        json!(["NextRound"])
                    } else {
                        rerolls_this_shop += 1;
                        raw_act
                    }
                } else {
                    raw_act
                };

                let was_selecting = g.gs.phase == Phase::SelectingHand;
                let mut refused = false;
                let mut refused_error: Option<String> = None;

                match Action::from_json(&chosen_json) {
                    Ok(act) => match g.step(&act) {
                        Ok(()) => {
                            if was_selecting && g.gs.phase == Phase::RoundEval {
                                blinds_beaten += 1;
                            }
                            stored_combat = advance_env_auto_steps(g, &mut swaps_this_hand);
                        }
                        Err(err) => {
                            refused = true;
                            refused_error = Some(err.to_string());
                            stored_combat = solve_combat_with_options(g, false);
                        }
                    },
                    Err(err) => {
                        refused = true;
                        refused_error = Some(err);
                        stored_combat = solve_combat_with_options(g, false);
                    }
                }
                repair_deadlocked_pack(g);
                if let Some(sol) = stored_combat.as_mut() {
                    let snap = extract_snapshot(g);
                    let mask = extract_action_mask(g);
                    enrich_combat_features(&snap, &mask, sol);
                }

                let payload = build_env_state_json(
                    g,
                    blinds_beaten,
                    refused,
                    refused_error,
                    stored_combat.as_ref(),
                );
                serde_json::to_writer(&mut out, &payload).map_err(|e| e.to_string())?;
                out.write_all(b"\n").map_err(|e| e.to_string())?;
                out.flush().map_err(|e| e.to_string())?;
            }
            other => {
                return Err(format!("unknown env-stdio command: {other}"));
            }
        }
    }
    Ok(())
}

fn flag_str<'a>(args: &'a [String], name: &str, default: &'a str) -> &'a str {
    args.iter()
        .position(|a| a == name)
        .and_then(|pos| args.get(pos + 1))
        .map(String::as_str)
        .unwrap_or(default)
}

fn flag_u64(args: &[String], name: &str, default: u64) -> u64 {
    args.iter()
        .position(|a| a == name)
        .and_then(|pos| args.get(pos + 1))
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(default)
}

fn flag_f64(args: &[String], name: &str, default: f64) -> f64 {
    args.iter()
        .position(|a| a == name)
        .and_then(|pos| args.get(pos + 1))
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(default)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "Usage:\n  balatro-infer --serve [127.0.0.1:47810]\n  balatro-infer --export-fixtures <dir>\n  balatro-infer --export-trajectories <out.jsonl> [--games <N>] [--stake <1..8>] [--min-ante <A>] [--mix-mid-ante <F>] [--threads <T>] [--seed-offset <N>] [--deck <KEY>]\n  balatro-infer --export-oracle <out.jsonl> [--games <N>] [--stake <1..8>] [--rollouts <K>] [--threads <T>] [--seed-offset <N>]\n  balatro-infer --bench [n_games] [--stake <1..8>] [--seed-prefix <PREFIX>] [--seed-offset <N>]\n  balatro-infer --bench-external <host:port> [--games <N>] [--stake <1..8>] [--seed-prefix <PREFIX>] [--seed-offset <N>]\n  balatro-infer --env-stdio"
        );
        std::process::exit(2);
    }

    match args[1].as_str() {
        "--serve" => {
            let addr = args.get(2).map(String::as_str).unwrap_or("127.0.0.1:47810");
            if let Err(err) = serve_blocking(addr) {
                eprintln!("server error: {err}");
                std::process::exit(1);
            }
        }
        "--export-fixtures" => {
            let dir = args
                .get(2)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("tests/fixtures"));
            if let Err(err) = export_fixtures(dir) {
                eprintln!("export-fixtures error: {err}");
                std::process::exit(1);
            }
        }
        "--export-trajectories" => {
            let out_path = args
                .get(2)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("data/trajectories.jsonl"));
            let n_games = flag_u64(&args, "--games", 200) as usize;
            let stake = flag_u64(&args, "--stake", 1) as u8;
            let min_ante = flag_u64(&args, "--min-ante", 1) as u32;
            let mix_mid_ante = flag_f64(&args, "--mix-mid-ante", 0.0);
            let n_threads = flag_u64(&args, "--threads", 22) as usize;
            let seed_offset = flag_u64(&args, "--seed-offset", 0) as usize;
            let back = match parse_deck_back(flag_str(&args, "--deck", "b_red")) {
                Ok(b) => b,
                Err(err) => {
                    eprintln!("export-trajectories error: {err}");
                    std::process::exit(2);
                }
            };
            if let Err(err) = export_trajectories(
                out_path,
                n_games,
                stake,
                min_ante,
                mix_mid_ante,
                n_threads,
                seed_offset,
                back,
            ) {
                eprintln!("export-trajectories error: {err}");
                std::process::exit(1);
            }
        }
        "--export-oracle" => {
            let out_path = args
                .get(2)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("data/oracle_trajectories.jsonl"));
            let n_games = flag_u64(&args, "--games", 500) as usize;
            let stake = flag_u64(&args, "--stake", 1) as u8;
            let rollouts = flag_u64(&args, "--rollouts", 10) as usize;
            let n_threads = flag_u64(&args, "--threads", 22) as usize;
            let seed_offset = flag_u64(&args, "--seed-offset", 0) as usize;
            let back = match parse_deck_back(flag_str(&args, "--deck", "b_red")) {
                Ok(b) => b,
                Err(err) => {
                    eprintln!("export-oracle error: {err}");
                    std::process::exit(2);
                }
            };
            if let Err(err) = export_oracle(
                out_path,
                n_games,
                stake,
                rollouts,
                n_threads,
                seed_offset,
                back,
            ) {
                eprintln!("export-oracle error: {err}");
                std::process::exit(1);
            }
        }
        "--bench" => {
            let n_games = args
                .get(2)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(100);
            let stake = flag_u64(&args, "--stake", 1) as u8;
            let seed_prefix = flag_str(&args, "--seed-prefix", "FSD_BENCH_");
            let seed_offset = flag_u64(&args, "--seed-offset", 0) as usize;
            let back = match parse_deck_back(flag_str(&args, "--deck", "b_red")) {
                Ok(b) => b,
                Err(err) => {
                    eprintln!("benchmark error: {err}");
                    std::process::exit(2);
                }
            };
            if let Err(err) = run_benchmark(n_games, stake, seed_prefix, seed_offset, back) {
                eprintln!("benchmark error: {err}");
                std::process::exit(1);
            }
        }
        "--bench-external" => {
            let addr_str = args.get(2).map(String::as_str).unwrap_or("127.0.0.1:47820");
            let addr: std::net::SocketAddr = match addr_str.parse() {
                Ok(a) => a,
                Err(err) => {
                    eprintln!("invalid socket addr {addr_str}: {err}");
                    std::process::exit(2);
                }
            };
            let n_games = flag_u64(&args, "--games", 500) as usize;
            let stake = flag_u64(&args, "--stake", 1) as u8;
            let seed_prefix = flag_str(&args, "--seed-prefix", "FSD_BENCH_");
            let seed_offset = flag_u64(&args, "--seed-offset", 0) as usize;
            let back = match parse_deck_back(flag_str(&args, "--deck", "b_red")) {
                Ok(b) => b,
                Err(err) => {
                    eprintln!("external benchmark error: {err}");
                    std::process::exit(2);
                }
            };
            println!(
                "Connecting Arena to external policy http://{addr} ({n_games} games, prefix={seed_prefix}, offset={seed_offset}, deck={})...",
                back.key()
            );
            if let Err(err) = run_arena(addr, n_games, stake, true, seed_prefix, seed_offset, back)
            {
                eprintln!("external benchmark error: {err}");
                std::process::exit(1);
            }
        }
        "--env-stdio" => {
            if let Err(err) = run_env_stdio() {
                eprintln!("env-stdio error: {err}");
                std::process::exit(1);
            }
        }
        other => {
            eprintln!("unknown command: {other}");
            std::process::exit(2);
        }
    }
}
