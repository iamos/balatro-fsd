//! Stateless JSON parity, boss-impact, and warmstart loader PyO3 functions.

use super::*;

use balatro_core::physics_summary::ProbePhysicsDetail;
use balatro_core::pointer::PointerMask;
use balatro_core::token_encoder::{EntityTokens, encode_entity_tokens_into};
use balatro_core::{PhaseKind, extract_action_mask_and_pointer_mask_into};
use balatro_infer::hybrid_env::build_physics_summary;
use balatro_infer::{JokerReorderPlan, public_game_from_snapshot};
use balatro_solver::{
    CombatSolution, PhysicsProbeCache, PlaySubsets, SolverScratch,
    compute_physics_hint_cached_with_detail, estimate_boss_impact_detail,
    solve_combat_with_subsets_opt,
};

const MAX_HINT_STRING_LEN: usize = 64;

fn parse_hint_object(
    text: &str,
    what: &str,
) -> PyResult<Option<serde_json::Map<String, serde_json::Value>>> {
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed == "null" {
        return Ok(None);
    }
    let value: serde_json::Value = serde_json::from_str(text)
        .map_err(|err| value_error(format!("{what}: invalid hint JSON: {err}")))?;
    match value {
        serde_json::Value::Object(map) => Ok(Some(map)),
        _ => Err(value_error(format!("{what}: hint JSON must be an object"))),
    }
}

fn hint_f64(
    obj: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    default: f64,
    what: &str,
) -> PyResult<f64> {
    match obj.get(key) {
        None => Ok(default),
        Some(value) => {
            let x = value
                .as_f64()
                .ok_or_else(|| value_error(format!("{what}.{key} must be a finite number")))?;
            if !x.is_finite() {
                return Err(value_error(format!("{what}.{key} must be a finite number")));
            }
            Ok(x)
        }
    }
}

fn hint_bool(
    obj: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    default: bool,
    what: &str,
) -> PyResult<bool> {
    match obj.get(key) {
        None => Ok(default),
        Some(value) => value
            .as_bool()
            .ok_or_else(|| value_error(format!("{what}.{key} must be a boolean"))),
    }
}

fn hint_string(
    obj: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    default: &str,
    what: &str,
) -> PyResult<String> {
    match obj.get(key) {
        None => Ok(default.to_string()),
        Some(value) => {
            let text = value
                .as_str()
                .ok_or_else(|| value_error(format!("{what}.{key} must be a string")))?;
            if text.len() > MAX_HINT_STRING_LEN {
                return Err(value_error(format!(
                    "{what}.{key} exceeds max length {MAX_HINT_STRING_LEN}"
                )));
            }
            Ok(text.to_string())
        }
    }
}

fn hint_array<const N: usize>(
    obj: &serde_json::Map<String, serde_json::Value>,
    key: &str,
    what: &str,
) -> PyResult<[f64; N]> {
    let mut out = [0.0f64; N];
    let Some(value) = obj.get(key) else {
        return Ok(out);
    };
    let arr = value
        .as_array()
        .ok_or_else(|| value_error(format!("{what}.{key} must be an array of numbers")))?;
    if arr.len() > N {
        return Err(value_error(format!(
            "{what}.{key} length {} exceeds expected max {N}",
            arr.len()
        )));
    }
    for (i, item) in arr.iter().enumerate() {
        let x = item
            .as_f64()
            .ok_or_else(|| value_error(format!("{what}.{key}[{i}] must be a finite number")))?;
        if !x.is_finite() {
            return Err(value_error(format!(
                "{what}.{key}[{i}] must be a finite number"
            )));
        }
        out[i] = x;
    }
    Ok(out)
}

pub(super) fn parse_combat_hint(combat_json: Option<&str>) -> PyResult<Option<CombatHint>> {
    let Some(s) = combat_json else {
        return Ok(None);
    };
    let Some(obj) = parse_hint_object(s, "combat")? else {
        return Ok(None);
    };
    Ok(Some(CombatHint {
        expected_score: hint_f64(&obj, "expected_score", 0.0, "combat")?,
        clears_blind: hint_bool(&obj, "clears_blind", false, "combat")?,
        hand_type: hint_string(&obj, "hand_type", "", "combat")?,
        best_discard_ev: hint_f64(&obj, "best_discard_ev", 0.0, "combat")?,
        discard_upgrade_prob: hint_f64(&obj, "discard_upgrade_prob", 0.0, "combat")?,
        best_chips: hint_f64(&obj, "best_chips", 0.0, "combat")?,
        best_mult: hint_f64(&obj, "best_mult", 0.0, "combat")?,
    }))
}

#[pyfunction]
#[pyo3(signature = (snapshot_json, mask_json, combat_json = None, num_macro_actions = 36))]
pub(super) fn encode_hybrid_obs_and_mask_json(
    py: Python<'_>,
    snapshot_json: &str,
    mask_json: &str,
    combat_json: Option<&str>,
    num_macro_actions: i64,
) -> PyResult<(Vec<f32>, Vec<bool>)> {
    py.detach(|| {
        let snap: StateSnapshot = serde_json::from_str(snapshot_json).map_err(value_error)?;
        let mask: ActionMask = serde_json::from_str(mask_json).map_err(value_error)?;
        let combat = parse_combat_hint(combat_json)?;
        if !(1..=NUM_MACRO_ACTIONS as i64).contains(&num_macro_actions) {
            return Err(value_error(format!(
                "num_macro_actions must be in 1..={NUM_MACRO_ACTIONS}, got {num_macro_actions}"
            )));
        }
        let limit = num_macro_actions as usize;
        let (obs, amask) = encode_hybrid_obs_and_mask(&snap, &mask, combat.as_ref(), limit);
        Ok((obs.to_vec(), amask[..limit].to_vec()))
    })
}

pub(super) fn parse_boss_impact(
    boss_impact_json: Option<&str>,
) -> PyResult<Option<BossImpactHint>> {
    let Some(s) = boss_impact_json else {
        return Ok(None);
    };
    let Some(obj) = parse_hint_object(s, "boss_impact")? else {
        return Ok(None);
    };
    Ok(Some(BossImpactHint {
        boss_score_ratio: hint_f64(&obj, "boss_score_ratio", 1.0, "boss_impact")?,
        boss_expected_hands_ratio: hint_f64(&obj, "boss_expected_hands_ratio", 0.0, "boss_impact")?,
    }))
}

pub(super) fn parse_physics_hint(physics_json: Option<&str>) -> PyResult<Option<PhysicsHint>> {
    let Some(s) = physics_json else {
        return Ok(None);
    };
    let Some(obj) = parse_hint_object(s, "physics")? else {
        return Ok(None);
    };
    Ok(Some(PhysicsHint {
        joker_drop_delta_score: hint_array::<10>(&obj, "joker_drop_delta_score", "physics")?,
        joker_drop_delta_chips: hint_array::<10>(&obj, "joker_drop_delta_chips", "physics")?,
        joker_drop_delta_mult: hint_array::<10>(&obj, "joker_drop_delta_mult", "physics")?,
        shop_delta_score: hint_array::<8>(&obj, "shop_delta_score", "physics")?,
        shop_delta_chips: hint_array::<8>(&obj, "shop_delta_chips", "physics")?,
        shop_delta_mult: hint_array::<8>(&obj, "shop_delta_mult", "physics")?,
        pack_delta_score: hint_array::<5>(&obj, "pack_delta_score", "physics")?,
        pack_delta_chips: hint_array::<5>(&obj, "pack_delta_chips", "physics")?,
        pack_delta_mult: hint_array::<5>(&obj, "pack_delta_mult", "physics")?,
    }))
}

#[pyfunction]
#[pyo3(signature = (snapshot_json, combat_json = None, boss_impact_json = None, obs_version = "v7", physics_json = None))]
#[allow(clippy::type_complexity)]
pub(super) fn encode_entity_tokens_json(
    py: Python<'_>,
    snapshot_json: &str,
    combat_json: Option<&str>,
    boss_impact_json: Option<&str>,
    obs_version: &str,
    physics_json: Option<&str>,
) -> PyResult<(Vec<f32>, Vec<f32>, Vec<i64>, Vec<bool>, Vec<u32>)> {
    py.detach(|| {
        let snap: StateSnapshot = serde_json::from_str(snapshot_json).map_err(value_error)?;
        let combat = parse_combat_hint(combat_json)?;
        let boss_impact = parse_boss_impact(boss_impact_json)?;
        let physics = parse_physics_hint(physics_json)?;
        let version = TokenVersion::parse(obs_version)
            .ok_or_else(|| value_error(format!("unknown obs_version: {obs_version}")))?;
        let tokens = encode_entity_tokens_for(
            version,
            &snap,
            combat.as_ref(),
            boss_impact.as_ref(),
            physics.as_ref(),
        );
        Ok((
            tokens.global_active().to_vec(),
            tokens.group_active().to_vec(),
            tokens.cat_ids.to_vec(),
            tokens.pad_mask.iter().map(|&v| v != 0).collect(),
            tokens.truncation.to_vec(),
        ))
    })
}

#[pyfunction]
pub(super) fn physics_summary_version() -> u32 {
    // 2 = H3 physics_summary slots 50..63 are populated by this native build (v39b+).
    2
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

fn combat_solution_from_hint(h: CombatHint) -> CombatSolution {
    CombatSolution {
        play_indices: Vec::new(),
        joker_swaps: Vec::new(),
        expected_score: h.expected_score,
        hand_type: h.hand_type,
        clears_blind: h.clears_blind,
        top_hands: Vec::new(),
        best_discard_ev: h.best_discard_ev,
        discard_upgrade_prob: h.discard_upgrade_prob,
        best_chips: h.best_chips,
        best_mult: h.best_mult,
    }
}

fn joker_reorder_json_value(plan: &JokerReorderPlan, snap: &StateSnapshot) -> serde_json::Value {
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

fn pointer_mask_json_value(pm: &PointerMask) -> serde_json::Value {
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

#[pyfunction]
#[pyo3(signature = (snapshot_json, combat_json = None, compute_physics = false))]
pub(super) fn physics_summary_json(
    py: Python<'_>,
    snapshot_json: &str,
    combat_json: Option<&str>,
    compute_physics: bool,
) -> PyResult<Vec<f32>> {
    py.detach(|| {
        let snap: StateSnapshot = serde_json::from_str(snapshot_json).map_err(value_error)?;
        let combat_hint = parse_combat_hint(combat_json)?;
        let (_, boss_detail) = estimate_boss_impact_detail(&snap);
        let mut play_subsets = PlaySubsets::default();
        let mut probe_detail = ProbePhysicsDetail::default();
        let mut combat = combat_hint.map(combat_solution_from_hint);
        if compute_physics
            && snap.phase == PhaseKind::SelectingHand
            && !snap.hand.is_empty()
            && let Ok(game) = public_game_from_snapshot(&snap)
        {
            let mut scratch = SolverScratch::default();
            if let Some(sol) =
                solve_combat_with_subsets_opt(&game, false, false, &mut scratch, &mut play_subsets)
                && combat.is_none()
            {
                combat = Some(sol);
            }
            let mut probe_cache = PhysicsProbeCache::default();
            let (_, detail) = compute_physics_hint_cached_with_detail(&game, &mut probe_cache);
            probe_detail = detail;
        }
        let summary = build_physics_summary(
            &snap,
            combat.as_ref(),
            &play_subsets,
            &boss_detail,
            &probe_detail,
        );
        Ok(summary.as_slice().to_vec())
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_live_frame_core(
    snapshot_json: &str,
    obs_version: &str,
    combat_override: Option<CombatHint>,
    boss_impact_override: Option<BossImpactHint>,
    physics_override: Option<PhysicsHint>,
    include_joker_reorder: bool,
    include_physics_probe: bool,
) -> Result<String, String> {
    // Parse StateSnapshot exactly once for the entire live inference frame.
    let snap: StateSnapshot = serde_json::from_str(snapshot_json).map_err(|err| err.to_string())?;
    let version = TokenVersion::parse(obs_version)
        .ok_or_else(|| format!("unknown obs_version: {obs_version}"))?;
    let (auto_boss_impact, boss_detail) = estimate_boss_impact_detail(&snap);
    let effective_boss_impact = boss_impact_override.as_ref().unwrap_or(&auto_boss_impact);

    let mut play_subsets = PlaySubsets::default();
    let mut probe_detail = ProbePhysicsDetail::default();
    let mut auto_physics: Option<PhysicsHint> = None;
    let mut auto_combat: Option<CombatSolution> = None;
    let mut pointer_mask_val: Option<PointerMask> = None;
    let mut reorder_plan: Option<JokerReorderPlan> = None;
    let mut has_live_game = false;

    if snap.phase == PhaseKind::SelectingHand
        && !snap.hand.is_empty()
        && let Ok(game) = public_game_from_snapshot(&snap)
    {
        has_live_game = true;
        let mut action_mask = ActionMask::default();
        let mut pointer_mask = PointerMask::default();
        extract_action_mask_and_pointer_mask_into(&game, &mut action_mask, &mut pointer_mask);
        pointer_mask_val = Some(pointer_mask);

        let mut scratch = SolverScratch::default();
        auto_combat =
            solve_combat_with_subsets_opt(&game, false, false, &mut scratch, &mut play_subsets);
        if include_physics_probe {
            let mut probe_cache = PhysicsProbeCache::default();
            let (hint, detail) = compute_physics_hint_cached_with_detail(&game, &mut probe_cache);
            auto_physics = Some(hint);
            probe_detail = detail;
        }
    }
    if include_joker_reorder {
        reorder_plan = Some(balatro_infer::joker_reorder_from_snapshot(&snap)?);
    }

    let combat_for_summary: Option<CombatSolution> = match combat_override {
        Some(h) => Some(combat_solution_from_hint(h)),
        None => auto_combat,
    };
    let combat_hint_for_tokens = combat_for_summary.as_ref().map(combat_hint_from_solution);
    let physics_for_tokens = physics_override.as_ref().or(auto_physics.as_ref());

    let summary = build_physics_summary(
        &snap,
        combat_for_summary.as_ref(),
        &play_subsets,
        &boss_detail,
        &probe_detail,
    );
    let mut tokens = EntityTokens::zeroed_for(version);
    encode_entity_tokens_into(
        version,
        &snap,
        combat_hint_for_tokens.as_ref(),
        Some(effective_boss_impact),
        physics_for_tokens,
        &mut tokens,
    );

    let combat_json_val = combat_hint_for_tokens.as_ref().map(|h| {
        json!({
            "expected_score": h.expected_score,
            "clears_blind": h.clears_blind,
            "hand_type": h.hand_type,
            "best_discard_ev": h.best_discard_ev,
            "discard_upgrade_prob": h.discard_upgrade_prob,
            "best_chips": h.best_chips,
            "best_mult": h.best_mult,
        })
    });
    let reorder_json_val = reorder_plan
        .as_ref()
        .map(|plan| joker_reorder_json_value(plan, &snap));
    let pointer_json_val = pointer_mask_val.as_ref().map(pointer_mask_json_value);
    let pad_mask: Vec<bool> = tokens.pad_mask.iter().map(|&v| v != 0).collect();

    Ok(json!({
        "obs_version": version.as_str(),
        "has_live_game": has_live_game,
        "global": tokens.global_active(),
        "group_feats": tokens.group_active(),
        "cat_ids": tokens.cat_ids.as_slice(),
        "pad_mask": pad_mask,
        "truncation": tokens.truncation.as_slice(),
        "physics_summary": summary.as_slice(),
        "physics_summary_version": 2u32,
        "boss_impact": {
            "boss_score_ratio": effective_boss_impact.boss_score_ratio,
            "boss_expected_hands_ratio": effective_boss_impact.boss_expected_hands_ratio,
        },
        "pointer_mask": pointer_json_val,
        "combat": combat_json_val,
        "joker_reorder": reorder_json_val,
    })
    .to_string())
}

/// Fused live-frame encoder: parses `snapshot_json` once and computes entity tokens,
/// pointer mask (combat), boss impact detail, `physics_summary` (with real subset/probe
/// features in combat), and joker reorder plan inside `py.detach`.
#[pyfunction]
#[pyo3(signature = (
    snapshot_json,
    obs_version = "v9_all_deck",
    combat_json = None,
    boss_impact_json = None,
    physics_json = None,
    include_joker_reorder = true,
    include_physics_probe = true
))]
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_live_frame_json(
    py: Python<'_>,
    snapshot_json: &str,
    obs_version: &str,
    combat_json: Option<&str>,
    boss_impact_json: Option<&str>,
    physics_json: Option<&str>,
    include_joker_reorder: bool,
    include_physics_probe: bool,
) -> PyResult<String> {
    py.detach(|| {
        let combat_override = parse_combat_hint(combat_json)?;
        let boss_impact_override = parse_boss_impact(boss_impact_json)?;
        let physics_override = parse_physics_hint(physics_json)?;
        encode_live_frame_core(
            snapshot_json,
            obs_version,
            combat_override,
            boss_impact_override,
            physics_override,
            include_joker_reorder,
            include_physics_probe,
        )
        .map_err(value_error)
    })
}

#[pyfunction]
#[pyo3(signature = (
    player_view_json,
    obs_version = "v11_zero_drop_p2",
    include_joker_reorder = true,
    include_physics_probe = true
))]
pub(super) fn encode_live_frame_from_player_view_json(
    py: Python<'_>,
    player_view_json: &str,
    obs_version: &str,
    include_joker_reorder: bool,
    include_physics_probe: bool,
) -> PyResult<String> {
    py.detach(|| {
        balatro_infer::live_frame::encode_live_frame_from_player_view_json(
            player_view_json,
            obs_version,
            include_joker_reorder,
            include_physics_probe,
        )
        .map_err(value_error)
    })
}

#[pyfunction]
#[pyo3(signature = (player_view_json, indices, strip_jokers = false))]
pub(super) fn score_hand_subset_from_player_view_json(
    py: Python<'_>,
    player_view_json: &str,
    indices: Vec<usize>,
    strip_jokers: bool,
) -> PyResult<String> {
    py.detach(|| {
        balatro_infer::live_frame::score_hand_subset_from_player_view_json_opt(
            player_view_json,
            &indices,
            strip_jokers,
        )
        .map_err(value_error)
    })
}

#[pyfunction]
#[pyo3(signature = (player_view_json, strip_jokers = false))]
pub(super) fn build_play_subsets_from_player_view_json(
    py: Python<'_>,
    player_view_json: &str,
    strip_jokers: bool,
) -> PyResult<String> {
    py.detach(|| {
        balatro_infer::live_frame::build_play_subsets_from_player_view_json(
            player_view_json,
            strip_jokers,
        )
        .map_err(value_error)
    })
}

#[pyfunction]
pub(super) fn joker_reorder_json(py: Python<'_>, snapshot_json: &str) -> PyResult<String> {
    py.detach(|| {
        let snap: StateSnapshot = serde_json::from_str(snapshot_json).map_err(value_error)?;
        let plan = balatro_infer::joker_reorder_from_snapshot(&snap).map_err(value_error)?;
        Ok(joker_reorder_json_value(&plan, &snap).to_string())
    })
}

#[pyfunction]
pub(super) fn estimate_boss_impact_json(py: Python<'_>, snapshot_json: &str) -> PyResult<String> {
    py.detach(|| {
        let snap: StateSnapshot = serde_json::from_str(snapshot_json).map_err(value_error)?;
        let impact = estimate_boss_impact(&snap);
        Ok(json!({
            "boss_score_ratio": impact.boss_score_ratio,
            "boss_expected_hands_ratio": impact.boss_expected_hands_ratio,
        })
        .to_string())
    })
}

#[derive(Deserialize)]
pub(super) struct RawCombatHint {
    #[serde(default)]
    pub(super) expected_score: f64,
    #[serde(default)]
    pub(super) clears_blind: bool,
    #[serde(default)]
    pub(super) hand_type: String,
    #[serde(default)]
    pub(super) best_discard_ev: f64,
    #[serde(default)]
    pub(super) discard_upgrade_prob: f64,
    #[serde(default)]
    pub(super) best_chips: f64,
    #[serde(default)]
    pub(super) best_mult: f64,
}

#[derive(Deserialize)]
pub(super) struct RawWarmstartRow {
    pub(super) seed: String,
    pub(super) snapshot: StateSnapshot,
    pub(super) mask: ActionMask,
    #[serde(default)]
    pub(super) combat: Option<RawCombatHint>,
    #[serde(default)]
    pub(super) action: Option<Vec<serde_json::Value>>,
}

pub(super) fn action_value_to_macro_id(action: Option<&[serde_json::Value]>) -> Option<usize> {
    let act = action?;
    let op = act.first()?.as_str()?;
    let arg1_usize = act.get(1).and_then(serde_json::Value::as_i64);
    let arg2_usize = act.get(2).and_then(serde_json::Value::as_i64);
    match op {
        "SelectBlind" => Some(0),
        "SkipBlind" => Some(1),
        "CashOut" => Some(2),
        "PlayHand" => Some(3),
        "Discard" => Some(4),
        "SwapJokersRight" | "SwapJokersLeft" => Some(5),
        "BuyCard" => arg1_usize
            .filter(|&i| (0..4).contains(&i))
            .map(|i| 6 + i as usize),
        "BuyAndUse" => arg1_usize
            .filter(|&i| (0..4).contains(&i))
            .map(|i| 10 + i as usize),
        "RedeemVoucher" => arg1_usize
            .filter(|&i| (0..2).contains(&i))
            .map(|i| 14 + i as usize),
        "OpenBooster" => arg1_usize
            .filter(|&i| (0..2).contains(&i))
            .map(|i| 16 + i as usize),
        "Reroll" => Some(18),
        "NextRound" => Some(19),
        "PickPackCard" => arg1_usize
            .filter(|&i| (0..5).contains(&i))
            .map(|i| 20 + i as usize),
        "SkipPack" => Some(25),
        "SellCard" => {
            let area = act.get(1).and_then(serde_json::Value::as_str)?;
            let idx = arg2_usize?;
            if area == "jokers" && (0..5).contains(&idx) {
                Some(26 + idx as usize)
            } else if area == "consumables" && (0..2).contains(&idx) {
                Some(34 + idx as usize)
            } else {
                None
            }
        }
        "UseConsumable" => arg1_usize
            .filter(|&i| (0..2).contains(&i))
            .map(|i| 31 + i as usize),
        "RerollBoss" => Some(MACRO_ID_REROLL_BOSS),
        _ => None,
    }
}

pub(super) struct EncodedWarmstartItem {
    pub(super) seed: String,
    pub(super) obs: [f32; HYBRID_OBS_DIM],
    pub(super) mask: [u8; NUM_MACRO_ACTIONS],
    pub(super) target: i64,
}

pub(super) type WarmstartLoadedTuple<'py> = (
    Bound<'py, PyByteArray>,
    Bound<'py, PyByteArray>,
    Bound<'py, PyByteArray>,
    Bound<'py, PyByteArray>,
    Bound<'py, PyByteArray>,
    Bound<'py, PyByteArray>,
    String,
);

pub(super) struct PackedWarmstartData {
    pub(super) train_obs: Vec<f32>,
    pub(super) train_masks: Vec<u8>,
    pub(super) train_targets: Vec<i64>,
    pub(super) val_obs: Vec<f32>,
    pub(super) val_masks: Vec<u8>,
    pub(super) val_targets: Vec<i64>,
    pub(super) stats_json: String,
}

pub(super) fn load_warmstart_jsonl_core(
    path: &str,
    n_threads: usize,
) -> Result<PackedWarmstartData, String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("failed to read {path}: {e}"))?;
    let lines: Vec<&str> = raw.lines().filter(|l| !l.trim().is_empty()).collect();
    if lines.is_empty() {
        return Err(format!("No valid warmstart rows loaded from {path}"));
    }

    let threads = if n_threads == 0 {
        16
    } else {
        n_threads.clamp(1, 24)
    }
    .min(lines.len());
    let chunk_size = lines.len().div_ceil(threads);

    let chunk_results: Vec<Result<(Vec<EncodedWarmstartItem>, usize), String>> =
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(threads);
            for chunk in lines.chunks(chunk_size) {
                handles.push(scope.spawn(move || {
                    let mut kept = Vec::with_capacity(chunk.len());
                    let mut skipped = 0usize;
                    for &line in chunk {
                        let row: RawWarmstartRow =
                            serde_json::from_str(line).map_err(|e| e.to_string())?;
                        let Some(macro_id) = action_value_to_macro_id(row.action.as_deref()) else {
                            skipped += 1;
                            continue;
                        };
                        let hint = row.combat.as_ref().map(|c| CombatHint {
                            expected_score: c.expected_score,
                            clears_blind: c.clears_blind,
                            hand_type: c.hand_type.clone(),
                            best_discard_ev: c.best_discard_ev,
                            discard_upgrade_prob: c.discard_upgrade_prob,
                            best_chips: c.best_chips,
                            best_mult: c.best_mult,
                        });
                        let (obs, amask) = encode_hybrid_obs_and_mask(
                            &row.snapshot,
                            &row.mask,
                            hint.as_ref(),
                            NUM_MACRO_ACTIONS,
                        );
                        if !amask[macro_id] {
                            skipped += 1;
                            continue;
                        }
                        let mut mask_u8 = [0u8; NUM_MACRO_ACTIONS];
                        for (dst, &val) in mask_u8.iter_mut().zip(amask.iter()) {
                            *dst = u8::from(val);
                        }
                        kept.push(EncodedWarmstartItem {
                            seed: row.seed,
                            obs,
                            mask: mask_u8,
                            target: macro_id as i64,
                        });
                    }
                    Ok((kept, skipped))
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err("warmstart worker panicked".to_string()))
                })
                .collect()
        });

    let mut items: Vec<EncodedWarmstartItem> = Vec::with_capacity(lines.len());
    let mut skipped_total = 0usize;
    let mut seed_set: HashSet<String> = HashSet::new();
    for res in chunk_results {
        let (chunk_items, sk) = res?;
        skipped_total += sk;
        for it in chunk_items {
            seed_set.insert(it.seed.clone());
            items.push(it);
        }
    }
    if items.is_empty() {
        return Err(format!("No valid warmstart rows loaded from {path}"));
    }

    let mut seeds: Vec<String> = seed_set.into_iter().collect();
    seeds.sort();
    let num_seeds = seeds.len();
    let split_idx = ((num_seeds as f64) * 0.9).floor().max(1.0) as usize;
    let val_seeds: HashSet<String> = if num_seeds > 1 && split_idx < num_seeds {
        seeds.into_iter().skip(split_idx).collect()
    } else {
        HashSet::new()
    };

    let mut train_obs = Vec::with_capacity(items.len() * HYBRID_OBS_DIM);
    let mut train_masks = Vec::with_capacity(items.len() * NUM_MACRO_ACTIONS);
    let mut train_targets = Vec::with_capacity(items.len());
    let mut val_obs = Vec::new();
    let mut val_masks = Vec::new();
    let mut val_targets = Vec::new();

    for it in &items {
        if val_seeds.contains(&it.seed) {
            val_obs.extend_from_slice(&it.obs);
            val_masks.extend_from_slice(&it.mask);
            val_targets.push(it.target);
        } else {
            train_obs.extend_from_slice(&it.obs);
            train_masks.extend_from_slice(&it.mask);
            train_targets.push(it.target);
        }
    }

    if val_targets.is_empty() && !train_targets.is_empty() {
        let fallback_n = (train_targets.len() / 10).max(1);
        val_obs.extend_from_slice(&train_obs[..fallback_n * HYBRID_OBS_DIM]);
        val_masks.extend_from_slice(&train_masks[..fallback_n * NUM_MACRO_ACTIONS]);
        val_targets.extend_from_slice(&train_targets[..fallback_n]);
    }

    let stats_json = json!({
        "total_kept": items.len(),
        "skipped": skipped_total,
        "train_steps": train_targets.len(),
        "val_steps": val_targets.len(),
        "num_seeds": num_seeds,
    })
    .to_string();

    Ok(PackedWarmstartData {
        train_obs,
        train_masks,
        train_targets,
        val_obs,
        val_masks,
        val_targets,
        stats_json,
    })
}

#[pyfunction]
#[pyo3(signature = (path, n_threads = 0))]
pub(super) fn load_warmstart_jsonl<'py>(
    py: Python<'py>,
    path: String,
    n_threads: usize,
) -> PyResult<WarmstartLoadedTuple<'py>> {
    let packed = py
        .detach(|| load_warmstart_jsonl_core(&path, n_threads))
        .map_err(value_error)?;
    Ok((
        f32_slice_to_pybytes(py, &packed.train_obs)?,
        u8_slice_to_pybytes(py, &packed.train_masks)?,
        i64_slice_to_pybytes(py, &packed.train_targets)?,
        f32_slice_to_pybytes(py, &packed.val_obs)?,
        u8_slice_to_pybytes(py, &packed.val_masks)?,
        i64_slice_to_pybytes(py, &packed.val_targets)?,
        packed.stats_json,
    ))
}

#[pyfunction]
pub(super) fn hybrid_obs_dim() -> usize {
    HYBRID_OBS_DIM
}

#[pyfunction]
pub(super) fn num_macro_actions() -> usize {
    NUM_MACRO_ACTIONS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_snapshot_json(raw: &str) -> String {
        let value: serde_json::Value = serde_json::from_str(raw).expect("fixture JSON");
        serde_json::to_string(&value["snapshot"]).expect("snapshot JSON")
    }

    #[test]
    fn encode_live_frame_core_single_parse_combat_and_non_combat() {
        let combat_json =
            fixture_snapshot_json(include_str!("../../../tests/fixtures/selecting_hand.json"));
        let out_str =
            encode_live_frame_core(&combat_json, "v9_all_deck", None, None, None, true, true)
                .expect("combat frame");
        let out: serde_json::Value = serde_json::from_str(&out_str).expect("parse output");
        assert_eq!(out["obs_version"], "v9_all_deck");
        assert_eq!(out["has_live_game"], true);
        assert_eq!(out["physics_summary_version"], 2);
        assert_eq!(
            out["global"].as_array().expect("global").len(),
            TokenVersion::V9AllDeck.global_dim()
        );
        assert_eq!(
            out["physics_summary"].as_array().expect("phys").len(),
            PHYSICS_SUMMARY_DIM
        );
        assert!(out["pointer_mask"].is_object());
        assert!(out["combat"].is_object());
        assert!(out["joker_reorder"].is_object());
        assert_eq!(out["joker_reorder"]["available"], true);
        assert!(
            out["combat"]["expected_score"]
                .as_f64()
                .expect("expected_score")
                > 0.0
        );
        // Real combat subset physics features populated (best_score_log1p_20 > 0).
        let phys = out["physics_summary"].as_array().expect("phys");
        assert!(
            phys[4].as_f64().expect("best_score_log1p_20") > 0.0,
            "expected non-zero best_score_log1p_20"
        );

        let blind_json =
            fixture_snapshot_json(include_str!("../../../tests/fixtures/blind_select.json"));
        let blind_str =
            encode_live_frame_core(&blind_json, "v9_all_deck", None, None, None, true, true)
                .expect("blind frame");
        let blind: serde_json::Value = serde_json::from_str(&blind_str).expect("parse blind");
        assert_eq!(blind["has_live_game"], false);
        assert!(blind["pointer_mask"].is_null());
        assert_eq!(blind["joker_reorder"]["reason"], "noop_phase");
    }

    #[test]
    fn encode_live_frame_core_rejects_bad_inputs() {
        assert!(
            encode_live_frame_core("{invalid", "v9_all_deck", None, None, None, true, true)
                .is_err()
        );
        let blind_json =
            fixture_snapshot_json(include_str!("../../../tests/fixtures/blind_select.json"));
        assert!(
            encode_live_frame_core(&blind_json, "unknown_v99", None, None, None, true, true)
                .is_err()
        );
    }
}
