//! Full-fidelity single-engine live physics & observation entry points driven by `PlayerView`.
//!
//! Every entry point reconstructs a determinized public-state-only `jackdaw_core::Game` via
//! [`balatro_core::public_reseed::restore_game_from_public_view`] (preserving `joker.extra`,
//! `t_mult`/`t_chips`, vouchers, consumables, seals, editions, blinds, and remaining deck cards)
//! and neutralizes any face-down cards/jokers with [`balatro_solver::sanitize_hidden_public_cards_in_place`]
//! before running physics, scoring, subset extraction, or token encoding.
//!
//! Zero strategy heuristics live here; this module is pure physics & canonical schema projection.

use std::cell::RefCell;

use balatro_core::encoder::{CombatHint, NUM_MACRO_ACTIONS, encode_macro_mask};
use balatro_core::physics_summary::{PHYSICS_SUMMARY_DIM, ProbePhysicsDetail};
use balatro_core::pointer::PointerMask;
use balatro_core::public_reseed::restore_game_from_public_view;
use balatro_core::token_encoder::{EntityTokens, TokenVersion, encode_entity_tokens_into};
use balatro_core::{
    ActionMask, PhaseKind, StateSnapshot, extract_action_mask_and_pointer_mask_into,
    extract_snapshot,
};
use balatro_solver::{
    CombatSolution, HandSubsetScore, PhysicsProbeCache, PlaySubsets, SolverScratch,
    compute_physics_hint_cached_with_detail, estimate_boss_impact_detail,
    sanitize_hidden_public_cards_in_place, score_hand_subset_with_scratch,
    solve_combat_with_subsets_opt,
};
use jackdaw_core::area::AreaId;
use jackdaw_core::game::Game;
use serde_json::{Value, json};

use crate::action_helpers::enrich_combat_features;
use crate::discard_subsets::{DiscardScratch, DiscardSubset, extract_discard_subsets_with_scratch};
use crate::hybrid_env::build_physics_summary;
use crate::live_order::{JokerReorderPlan, joker_reorder_from_game};

/// Fixed seed label passed to [`restore_game_from_public_view`] for public-state reconstruction.
pub const PLAYVIEW_SEED: &str = "PLAYVIEW";

/// Physics summary schema version populated by this module (`2` = H3 slots 50..63 populated).
pub const LIVE_PHYSICS_SUMMARY_VERSION: u32 = 2;

struct LiveFrameCache {
    scratch: SolverScratch,
    play_subsets: PlaySubsets,
    disc_subsets: Vec<DiscardSubset>,
    disc_scratch: DiscardScratch,
    probe_cache: PhysicsProbeCache,
    tokens: EntityTokens,
    action_mask: ActionMask,
    pointer_mask: PointerMask,
}

impl Default for LiveFrameCache {
    fn default() -> Self {
        Self {
            scratch: SolverScratch::default(),
            play_subsets: PlaySubsets::default(),
            disc_subsets: Vec::with_capacity(balatro_solver::SUBSET_MAX),
            disc_scratch: DiscardScratch::default(),
            probe_cache: PhysicsProbeCache::default(),
            tokens: EntityTokens::zeroed_for(TokenVersion::V11ZeroDropP2),
            action_mask: ActionMask::default(),
            pointer_mask: PointerMask::default(),
        }
    }
}

thread_local! {
    static LIVE_FRAME_CACHE: RefCell<LiveFrameCache> = RefCell::new(LiveFrameCache::default());
}

/// Last successfully restored public game for this thread, keyed by the exact `PlayerView`
/// JSON string. Policy frame encoding and follow-up subset/base-hand queries share the same
/// view JSON, so this removes the duplicate JSON parse + full Game restore per live step.
struct CachedPublicGame {
    source: String,
    game: Game,
    snapshot: StateSnapshot,
}

thread_local! {
    static LIVE_PUBLIC_CACHE: RefCell<Option<CachedPublicGame>> = const { RefCell::new(None) };
}

fn restore_public_game_and_snapshot(view: &Value) -> Result<(Game, StateSnapshot), String> {
    let game = restore_sanitized_public_game(view)?;
    let snapshot = extract_snapshot(&game);
    Ok((game, snapshot))
}

/// Run `f` against a sanitized `Game` + `StateSnapshot` restored from `player_view_json`,
/// reusing the thread-local restore when the JSON string is byte-identical to the last call.
fn with_cached_public_game_json<R>(
    player_view_json: &str,
    f: impl FnOnce(&Game, &StateSnapshot) -> Result<R, String>,
) -> Result<R, String> {
    let hit = LIVE_PUBLIC_CACHE.with(|cell| {
        cell.borrow()
            .as_ref()
            .is_some_and(|cached| cached.source == player_view_json)
    });
    if !hit {
        let view: Value = serde_json::from_str(player_view_json).map_err(|err| err.to_string())?;
        let (game, snapshot) = restore_public_game_and_snapshot(&view)?;
        LIVE_PUBLIC_CACHE.with(|cell| {
            *cell.borrow_mut() = Some(CachedPublicGame {
                source: player_view_json.to_owned(),
                game,
                snapshot,
            });
        });
    }
    LIVE_PUBLIC_CACHE.with(|cell| {
        let cache = cell.borrow();
        let cached = cache.as_ref().expect("public game cache populated");
        f(&cached.game, &cached.snapshot)
    })
}

fn combat_hint_from_solution(sol: &CombatSolution) -> CombatHint {
    CombatHint {
        expected_score: sol.expected_score,
        clears_blind: sol.clears_blind,
        hand_type: sol.hand_type.clone(),
        best_discard_ev: sol.best_discard_ev,
        discard_upgrade_prob: sol.discard_upgrade_prob,
        best_chips: sol.best_chips,
        best_mult: sol.best_mult,
    }
}

fn combat_json_value(h: &CombatHint) -> Value {
    json!({
        "expected_score": h.expected_score,
        "clears_blind": h.clears_blind,
        "hand_type": h.hand_type,
        "best_discard_ev": h.best_discard_ev,
        "discard_upgrade_prob": h.discard_upgrade_prob,
        "best_chips": h.best_chips,
        "best_mult": h.best_mult,
    })
}

fn pointer_mask_json_value(pm: &PointerMask) -> Value {
    json!({
        "action_type_mask": pm.action_type_mask,
        "entity_mask": pm.entity_mask,
        "card_active": pm.card_active,
        "card_min": pm.card_min,
        "card_max": pm.card_max,
        "card_allowed_mask": pm.card_allowed_mask,
        "card_forced_mask": pm.card_forced_mask,
    })
}

fn joker_reorder_json_value(plan: &JokerReorderPlan, snap: &StateSnapshot) -> Value {
    let joker_keys: Vec<&str> = snap.jokers.iter().map(|j| j.key.as_ref()).collect();
    json!({
        "available": true,
        "target_order": plan.target_order,
        "swaps": plan.swaps,
        "swap_count": plan.swaps.len(),
        "before_score": plan.before_score,
        "after_score": plan.after_score,
        "hand_type": plan.hand_type,
        "improved": plan.improved,
        "reason": plan.reason,
        "joker_keys": joker_keys,
    })
}

fn play_subsets_json_value(ps: &PlaySubsets) -> Value {
    let masks: Vec<u16> = ps.items.iter().map(|item| item.mask).collect();
    let feats: Vec<[f32; balatro_solver::SUBSET_FEAT_DIM]> =
        ps.items.iter().map(|item| item.feats).collect();
    let s = &ps.summary;
    json!({
        "masks": masks,
        "feats": feats,
        "count": ps.items.len(),
        "summary": {
            "total_subsets": s.total_subsets,
            "clearing_subsets": s.clearing_subsets,
            "best_score": s.best_score,
            "best_chips": s.best_chips,
            "best_mult": s.best_mult,
            "best_ht_id": s.best_ht_id,
            "best_len": s.best_len,
            "best_scoring_count": s.best_scoring_count,
        },
    })
}

fn disc_subsets_json_value(ds: &[DiscardSubset]) -> Value {
    let masks: Vec<u16> = ds.iter().map(|item| item.mask).collect();
    let feats: Vec<[f32; balatro_solver::SUBSET_FEAT_DIM]> =
        ds.iter().map(|item| item.feats).collect();
    json!({
        "masks": masks,
        "feats": feats,
        "count": ds.len(),
    })
}

fn restore_sanitized_public_game(view: &Value) -> Result<Game, String> {
    let mut game =
        restore_game_from_public_view(view, PLAYVIEW_SEED).map_err(|err| err.to_string())?;
    sanitize_hidden_public_cards_in_place(&mut game);
    Ok(game)
}

/// Core single-engine encoder operating on a parsed `jackdaw.player_view/1` JSON value.
///
/// Restores `Game` from the public view exactly once, sanitizes hidden face-down cards,
/// and computes snapshot, masks, subsets, physics probe, physics summary, entity tokens,
/// and optional joker reorder plan using thread-local reusable scratch buffers.
pub fn encode_live_frame_from_player_view_value(
    view: &Value,
    obs_version: &str,
    include_joker_reorder: bool,
    include_physics_probe: bool,
) -> Result<Value, String> {
    let version = TokenVersion::parse(obs_version)
        .ok_or_else(|| format!("unknown obs_version: {obs_version}"))?;
    let (game, snap) = restore_public_game_and_snapshot(view)?;
    encode_live_frame_from_restored_game(
        &game,
        &snap,
        version,
        include_joker_reorder,
        include_physics_probe,
    )
}

fn encode_live_frame_from_restored_game(
    game: &Game,
    snap: &StateSnapshot,
    version: TokenVersion,
    include_joker_reorder: bool,
    include_physics_probe: bool,
) -> Result<Value, String> {
    let (boss_impact, boss_detail) = estimate_boss_impact_detail(snap);

    LIVE_FRAME_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        let LiveFrameCache {
            scratch,
            play_subsets,
            disc_subsets,
            disc_scratch,
            probe_cache,
            tokens,
            action_mask,
            pointer_mask,
        } = &mut *cache;

        *action_mask = ActionMask::default();
        *pointer_mask = PointerMask::default();
        extract_action_mask_and_pointer_mask_into(game, action_mask, pointer_mask);

        play_subsets.clear();
        disc_subsets.clear();
        let auto_combat = if snap.phase == PhaseKind::SelectingHand && !snap.hand.is_empty() {
            let mut sol = solve_combat_with_subsets_opt(game, false, false, scratch, play_subsets);
            if let Some(ref mut s) = sol {
                enrich_combat_features(snap, action_mask, s);
            }
            extract_discard_subsets_with_scratch(snap, action_mask, disc_scratch, disc_subsets);
            sol
        } else {
            None
        };

        let (physics_hint, probe_detail) = if include_physics_probe {
            let (hint, detail) = compute_physics_hint_cached_with_detail(game, probe_cache);
            (Some(hint), detail)
        } else {
            (None, ProbePhysicsDetail::default())
        };

        let reorder_plan = if include_joker_reorder {
            Some(joker_reorder_from_game(game)?)
        } else {
            None
        };

        let combat_hint = auto_combat.as_ref().map(combat_hint_from_solution);
        let macro_mask =
            encode_macro_mask(snap, action_mask, combat_hint.as_ref(), NUM_MACRO_ACTIONS);
        let summary = build_physics_summary(
            snap,
            auto_combat.as_ref(),
            play_subsets,
            &boss_detail,
            &probe_detail,
        );
        debug_assert_eq!(summary.as_slice().len(), PHYSICS_SUMMARY_DIM);

        tokens.version = version;
        encode_entity_tokens_into(
            version,
            snap,
            combat_hint.as_ref(),
            Some(&boss_impact),
            physics_hint.as_ref(),
            tokens,
        );

        let pad_mask: Vec<bool> = tokens.pad_mask.iter().map(|&v| v != 0).collect();
        let combat_json = combat_hint.as_ref().map(combat_json_value);
        let reorder_json = reorder_plan
            .as_ref()
            .map(|plan| joker_reorder_json_value(plan, snap));

        Ok(json!({
            "obs_version": version.as_str(),
            "has_live_game": true,
            "global": tokens.global_active(),
            "group_feats": tokens.group_active(),
            "cat_ids": tokens.cat_ids.as_slice(),
            "pad_mask": pad_mask,
            "truncation": tokens.truncation.as_slice(),
            "physics_summary": summary.as_slice(),
            "physics_summary_version": LIVE_PHYSICS_SUMMARY_VERSION,
            "boss_impact": {
                "boss_score_ratio": boss_impact.boss_score_ratio,
                "boss_expected_hands_ratio": boss_impact.boss_expected_hands_ratio,
            },
            "action_mask": macro_mask.as_slice(),
            "pointer_mask": pointer_mask_json_value(pointer_mask),
            "play_subsets": play_subsets_json_value(play_subsets),
            "disc_subsets": disc_subsets_json_value(disc_subsets),
            "combat": combat_json,
            "joker_reorder": reorder_json,
            "snapshot": snap,
            "mask": &*action_mask,
        }))
    })
}

/// JSON string wrapper around [`encode_live_frame_from_player_view_value`].
pub fn encode_live_frame_from_player_view_json(
    player_view_json: &str,
    obs_version: &str,
    include_joker_reorder: bool,
    include_physics_probe: bool,
) -> Result<String, String> {
    let version = TokenVersion::parse(obs_version)
        .ok_or_else(|| format!("unknown obs_version: {obs_version}"))?;
    let payload = with_cached_public_game_json(player_view_json, |game, snap| {
        encode_live_frame_from_restored_game(
            game,
            snap,
            version,
            include_joker_reorder,
            include_physics_probe,
        )
    })?;
    serde_json::to_string(&payload).map_err(|err| err.to_string())
}

/// Score one `PlayHand` index list against a full-fidelity restored `PlayerView`.
///
/// When `strip_jokers` is `true`, held jokers are cleared before simulation so callers
/// can compute the exact jokerless base score for a specific subset.
pub fn score_hand_subset_from_player_view_value_opt(
    view: &Value,
    indices: &[usize],
    strip_jokers: bool,
) -> Result<HandSubsetScore, String> {
    let game = restore_sanitized_public_game(view)?;
    score_hand_subset_from_restored_game(&game, indices, strip_jokers)
}

fn score_hand_subset_from_restored_game(
    game: &Game,
    indices: &[usize],
    strip_jokers: bool,
) -> Result<HandSubsetScore, String> {
    let mut stripped;
    let game = if strip_jokers {
        stripped = game.clone();
        stripped.gs.areas.clear(AreaId::Jokers);
        &stripped
    } else {
        game
    };
    LIVE_FRAME_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        score_hand_subset_with_scratch(game, indices, &mut cache.scratch)
    })
}

/// Score one `PlayHand` index list against a full-fidelity restored `PlayerView`.
pub fn score_hand_subset_from_player_view_value(
    view: &Value,
    indices: &[usize],
) -> Result<HandSubsetScore, String> {
    score_hand_subset_from_player_view_value_opt(view, indices, false)
}

/// JSON string wrapper around [`score_hand_subset_from_player_view_value_opt`].
pub fn score_hand_subset_from_player_view_json_opt(
    player_view_json: &str,
    indices: &[usize],
    strip_jokers: bool,
) -> Result<String, String> {
    let res = with_cached_public_game_json(player_view_json, |game, _snap| {
        score_hand_subset_from_restored_game(game, indices, strip_jokers)
    })?;
    serde_json::to_string(&json!({
        "score": res.score,
        "chips": res.chips,
        "mult": res.mult,
        "hand_type": res.hand_type,
        "scoring_count": res.scoring_count,
        "debuffed": res.debuffed,
    }))
    .map_err(|err| err.to_string())
}

/// JSON string wrapper around [`score_hand_subset_from_player_view_value`].
pub fn score_hand_subset_from_player_view_json(
    player_view_json: &str,
    indices: &[usize],
) -> Result<String, String> {
    score_hand_subset_from_player_view_json_opt(player_view_json, indices, false)
}

/// Build sorted pure-physics `PlaySubsets` + `combat` summary from a `PlayerView`.
///
/// When `strip_jokers` is `true`, all held jokers are cleared before solving so callers can
/// compute exact base hand chips/mult without jokers (e.g. joker-order arithmetic baseline).
pub fn build_play_subsets_from_player_view_value(
    view: &Value,
    strip_jokers: bool,
) -> Result<Value, String> {
    let mut game = restore_sanitized_public_game(view)?;
    if strip_jokers {
        game.gs.areas.clear(AreaId::Jokers);
    }
    let snap = extract_snapshot(&game);
    build_play_subsets_from_restored_game(&game, &snap)
}

fn build_play_subsets_from_restored_game(
    game: &Game,
    snap: &StateSnapshot,
) -> Result<Value, String> {
    LIVE_FRAME_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        let LiveFrameCache {
            scratch,
            play_subsets,
            ..
        } = &mut *cache;
        play_subsets.clear();
        let combat = if snap.phase == PhaseKind::SelectingHand && !snap.hand.is_empty() {
            solve_combat_with_subsets_opt(game, false, false, scratch, play_subsets)
        } else {
            None
        };
        let mut out = play_subsets_json_value(play_subsets);
        let combat_val = combat
            .as_ref()
            .map(combat_hint_from_solution)
            .map(|h| combat_json_value(&h));
        if let Some(obj) = out.as_object_mut() {
            obj.insert("combat".to_string(), combat_val.unwrap_or(Value::Null));
        }
        Ok(out)
    })
}

/// JSON string wrapper around [`build_play_subsets_from_player_view_value`].
pub fn build_play_subsets_from_player_view_json(
    player_view_json: &str,
    strip_jokers: bool,
) -> Result<String, String> {
    let out = with_cached_public_game_json(player_view_json, |game, snap| {
        if strip_jokers {
            let mut stripped = game.clone();
            stripped.gs.areas.clear(AreaId::Jokers);
            // Stripping jokers leaves the cached phase/hand snapshot unchanged.
            build_play_subsets_from_restored_game(&stripped, snap)
        } else {
            build_play_subsets_from_restored_game(game, snap)
        }
    })?;
    serde_json::to_string(&out).map_err(|err| err.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use balatro_core::public_reseed::{DEFAULT_VIEW_KEY, public_player_view};
    use jackdaw_core::action::Action;
    use jackdaw_core::run::RunSpec;
    use jackdaw_data::centers;

    #[test]
    fn encode_live_frame_from_player_view_rejects_bad_inputs() {
        assert!(
            encode_live_frame_from_player_view_json("{bad", "v11_zero_drop_p2", false, false)
                .is_err()
        );
        let game = Game::new_run(&RunSpec {
            back: centers::B_RED,
            stake: 1,
            seed: "LF_BAD_VER".to_string(),
            challenge: None,
        })
        .expect("new_run");
        let view_json = serde_json::to_string(&public_player_view(&game, DEFAULT_VIEW_KEY))
            .expect("serialize view");
        assert!(
            encode_live_frame_from_player_view_json(&view_json, "unknown_v99", false, false)
                .is_err()
        );
    }

    #[test]
    fn player_view_json_cache_matches_value_path() {
        let mut game = Game::new_run(&RunSpec {
            back: centers::B_RED,
            stake: 1,
            seed: "LF_CACHE_PARITY".to_string(),
            challenge: None,
        })
        .expect("new_run");
        game.step_in_place(&Action::SelectBlind)
            .expect("select blind");
        let view = public_player_view(&game, DEFAULT_VIEW_KEY);
        let view_json = serde_json::to_string(&view).expect("serialize view");

        let encoded_json =
            encode_live_frame_from_player_view_json(&view_json, "v11_zero_drop_p2", false, true)
                .expect("cached encode");
        let encoded_value = serde_json::to_string(
            &encode_live_frame_from_player_view_value(&view, "v11_zero_drop_p2", false, true)
                .expect("value encode"),
        )
        .expect("serialize value encode");
        assert_eq!(encoded_json, encoded_value);
        assert_eq!(
            encode_live_frame_from_player_view_json(&view_json, "v11_zero_drop_p2", false, true)
                .expect("second cached encode"),
            encoded_json
        );

        let score_json = score_hand_subset_from_player_view_json_opt(&view_json, &[0, 1], true)
            .expect("cached score");
        let score_value = score_hand_subset_from_player_view_value_opt(&view, &[0, 1], true)
            .expect("value score");
        let score_value_json = serde_json::to_string(&json!({
            "score": score_value.score,
            "chips": score_value.chips,
            "mult": score_value.mult,
            "hand_type": score_value.hand_type,
            "scoring_count": score_value.scoring_count,
            "debuffed": score_value.debuffed,
        }))
        .expect("serialize score");
        assert_eq!(score_json, score_value_json);

        let subsets_json =
            build_play_subsets_from_player_view_json(&view_json, false).expect("cached subsets");
        let subsets_value = serde_json::to_string(
            &build_play_subsets_from_player_view_value(&view, false).expect("value subsets"),
        )
        .expect("serialize subsets");
        assert_eq!(subsets_json, subsets_value);

        let stripped_json = build_play_subsets_from_player_view_json(&view_json, true)
            .expect("cached stripped subsets");
        let stripped_value = serde_json::to_string(
            &build_play_subsets_from_player_view_value(&view, true)
                .expect("value stripped subsets"),
        )
        .expect("serialize stripped subsets");
        assert_eq!(stripped_json, stripped_value);
    }

    #[test]
    fn encode_live_frame_from_player_view_roundtrips_combat_and_blind() {
        let mut game = Game::new_run(&RunSpec {
            back: centers::B_RED,
            stake: 1,
            seed: "LF_ROUNDTRIP".to_string(),
            challenge: None,
        })
        .expect("new_run");
        let blind_view = public_player_view(&game, DEFAULT_VIEW_KEY);
        let blind =
            encode_live_frame_from_player_view_value(&blind_view, "v11_zero_drop_p2", true, true)
                .expect("blind frame");
        assert_eq!(blind["has_live_game"], true);
        assert_eq!(blind["physics_summary_version"], 2);
        assert_eq!(
            blind["physics_summary"].as_array().expect("ps").len(),
            PHYSICS_SUMMARY_DIM
        );
        assert_eq!(blind["play_subsets"]["count"], 0);
        assert_eq!(blind["disc_subsets"]["count"], 0);
        assert!(blind["pointer_mask"].is_object());
        assert_eq!(
            blind["action_mask"].as_array().expect("amask").len(),
            NUM_MACRO_ACTIONS
        );

        game.step(&Action::SelectBlind).expect("select blind");
        let combat_view = public_player_view(&game, DEFAULT_VIEW_KEY);
        let combat =
            encode_live_frame_from_player_view_value(&combat_view, "v11_zero_drop_p2", true, true)
                .expect("combat frame");
        assert!(combat["play_subsets"]["count"].as_u64().expect("pc") > 0);
        assert!(combat["disc_subsets"]["count"].as_u64().expect("dc") > 0);
        assert!(combat["combat"]["expected_score"].as_f64().expect("score") > 0.0);
        assert_eq!(
            combat["global"].as_array().expect("global").len(),
            TokenVersion::V11ZeroDropP2.global_dim()
        );
        assert_eq!(
            combat["group_feats"].as_array().expect("group_feats").len(),
            TokenVersion::V11ZeroDropP2.group_flat_dim()
        );
        let ps = combat["physics_summary"].as_array().expect("ps");
        assert_eq!(ps.len(), PHYSICS_SUMMARY_DIM);
        for v in ps {
            assert!(v.as_f64().expect("finite").is_finite());
        }
    }
}
