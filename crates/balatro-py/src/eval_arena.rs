//! PyO3 `NativeEvalArena` binding.

use super::*;
use balatro_infer::{
    MAX_CLOSED_LOOP_WORLDS, MAX_CLOSED_LOOP_WORLDS_PER_CANDIDATE, MAX_ENV_COUNT,
    MAX_LOOKAHEAD_CANDIDATES, MAX_LOOKAHEAD_SHUFFLES, MAX_LOOKAHEAD_TOTAL_CANDS,
    MAX_LOOKAHEAD_TOTAL_ROWS, MAX_THREAD_COUNT,
};
use numpy::PyReadonlyArray1;

fn checked_mul_usize(a: usize, b: usize, what: &str) -> PyResult<usize> {
    a.checked_mul(b)
        .ok_or_else(|| value_error(format!("integer overflow while computing {what}")))
}

#[pyclass(name = "NativeEvalArena", module = "balatro_fsd._native")]
pub(super) struct NativeEvalArena {
    pub(super) inner: NativeEvalArenaCore,
}

#[pymethods]
impl NativeEvalArena {
    #[new]
    #[pyo3(signature = (
        n_games,
        seed_prefix = "FSD_BENCH_".to_string(),
        seed_offset = 0,
        stake = 1,
        n_slots = 64,
        n_threads = 16,
        max_steps = 2000,
        num_macro_actions = 36,
        stop_on_win = false,
        optimize_order = false,
        obs_version = "v7".to_string(),
        deck = "b_red".to_string(),
        back = None,
        hard_seeds = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        py: Python<'_>,
        n_games: usize,
        seed_prefix: String,
        seed_offset: usize,
        stake: u8,
        n_slots: usize,
        n_threads: usize,
        max_steps: u64,
        num_macro_actions: usize,
        stop_on_win: bool,
        optimize_order: bool,
        obs_version: String,
        deck: String,
        back: Option<String>,
        hard_seeds: Option<Vec<String>>,
    ) -> PyResult<Self> {
        if n_games > MAX_ENV_COUNT || n_slots > MAX_ENV_COUNT {
            return Err(value_error(format!(
                "n_games and n_slots must be <= {MAX_ENV_COUNT}, got n_games={n_games} n_slots={n_slots}"
            )));
        }
        if n_threads > MAX_THREAD_COUNT {
            return Err(value_error(format!(
                "n_threads must be <= {MAX_THREAD_COUNT}, got {n_threads}"
            )));
        }
        let token_version = TokenVersion::parse(&obs_version)
            .ok_or_else(|| value_error(format!("unknown obs_version: {obs_version}")))?;
        let back_id =
            parse_deck_back(back.as_deref().unwrap_or(deck.as_str())).map_err(value_error)?;
        let inner = py
            .detach(|| {
                NativeEvalArenaCore::new_with_order_back_and_seeds(
                    n_games,
                    seed_offset,
                    seed_prefix,
                    stake,
                    n_slots,
                    n_threads,
                    max_steps,
                    num_macro_actions,
                    stop_on_win,
                    optimize_order,
                    token_version,
                    Some(back_id),
                    hard_seeds.unwrap_or_default(),
                )
            })
            .map_err(value_error)?;
        Ok(Self { inner })
    }

    #[getter]
    pub(super) fn max_slots(&self) -> usize {
        self.inner.max_slots()
    }

    #[getter]
    pub(super) fn active_count(&self) -> usize {
        self.inner.active_count()
    }

    #[getter]
    pub(super) fn is_done(&self) -> bool {
        self.inner.is_done()
    }

    #[pyo3(signature = (row_index, key = None))]
    pub(super) fn capture_public_snapshot_json(
        &self,
        py: Python<'_>,
        row_index: usize,
        key: Option<u64>,
    ) -> PyResult<String> {
        let inner = &self.inner;
        py.detach(|| inner.capture_public_snapshot_json(row_index, key))
            .map_err(value_error)
    }

    #[pyo3(signature = (max_ante = 3))]
    pub(super) fn enable_recent_ante_ring(&mut self, max_ante: u32) -> PyResult<()> {
        self.inner
            .enable_recent_ante_ring(max_ante)
            .map_err(value_error)
    }

    pub(super) fn recent_ante_snapshots_json(&self, row_index: usize) -> PyResult<String> {
        self.inner
            .recent_ante_snapshots_json(row_index)
            .map_err(value_error)
    }

    pub(super) fn disable_auto_joker_swaps(&mut self) {
        self.inner.disable_auto_joker_swaps();
    }

    pub(super) fn enable_postmortem_capture(&mut self) {
        self.inner.enable_postmortem_capture();
    }

    pub(super) fn take_postmortem_records_json(&mut self) -> String {
        self.inner.take_postmortem_records_json()
    }

    #[pyo3(signature = (seed, action_types, entity_slots, card_masks, target_masks))]
    pub(super) fn replay_pointer_actions_json(
        &self,
        py: Python<'_>,
        seed: String,
        action_types: Vec<u8>,
        entity_slots: Vec<u8>,
        card_masks: Vec<u32>,
        target_masks: Vec<u32>,
    ) -> PyResult<String> {
        let inner = &self.inner;
        py.detach(|| {
            inner.replay_pointer_actions_json(
                &seed,
                &action_types,
                &entity_slots,
                &card_masks,
                &target_masks,
            )
        })
        .map_err(value_error)
    }

    #[pyo3(signature = (
        mode, row_indices, action_types, entity_slots, card_masks, target_masks, counts,
        max_candidates, worlds_per_candidate, max_play_actions = 4, max_steps = 32,
        budget_ms = 100.0, world_stride = None, world_k_offset = 0
    ))]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn start_closed_loop_rollout(
        &self,
        py: Python<'_>,
        mode: &str,
        row_indices: Vec<usize>,
        action_types: PyBuffer<u8>,
        entity_slots: PyBuffer<u8>,
        card_masks: PyBuffer<u32>,
        target_masks: PyBuffer<u32>,
        counts: PyBuffer<u8>,
        max_candidates: usize,
        worlds_per_candidate: usize,
        max_play_actions: u32,
        max_steps: u32,
        budget_ms: f64,
        world_stride: Option<usize>,
        world_k_offset: usize,
    ) -> PyResult<NativeClosedLoopRollout> {
        let k = row_indices.len();
        let active_count = self.inner.active_count();
        if row_indices.iter().any(|&r| r >= active_count) {
            return Err(value_error("closed-loop row_indices out of range"));
        }
        if !budget_ms.is_finite() || budget_ms < 0.0 {
            return Err(value_error("budget_ms must be finite and >= 0"));
        }
        let stride = world_stride.unwrap_or(worlds_per_candidate);
        if worlds_per_candidate == 0 || max_candidates == 0 {
            return Err(value_error(
                "max_candidates and worlds_per_candidate must be > 0",
            ));
        }
        let offset_end = world_k_offset
            .checked_add(worlds_per_candidate)
            .ok_or_else(|| value_error("world_k_offset overflow"))?;
        if stride < worlds_per_candidate || offset_end > stride {
            return Err(value_error(format!(
                "closed-loop world_stride/offset invalid: stride={stride} offset={world_k_offset} active={worlds_per_candidate}"
            )));
        }
        if max_candidates > MAX_LOOKAHEAD_CANDIDATES {
            return Err(value_error(format!(
                "max_candidates must be <= {MAX_LOOKAHEAD_CANDIDATES}, got {max_candidates}"
            )));
        }
        if worlds_per_candidate > MAX_CLOSED_LOOP_WORLDS_PER_CANDIDATE {
            return Err(value_error(format!(
                "worlds_per_candidate must be <= {MAX_CLOSED_LOOP_WORLDS_PER_CANDIDATE}, got {worlds_per_candidate}"
            )));
        }
        let need = checked_mul_usize(k, max_candidates, "closed-loop candidate buffers")?;
        if need > MAX_LOOKAHEAD_TOTAL_CANDS {
            return Err(value_error(format!(
                "closed-loop total candidates must be <= {MAX_LOOKAHEAD_TOTAL_CANDS}, got {need}"
            )));
        }
        let n_worlds = checked_mul_usize(need, worlds_per_candidate, "closed-loop worlds")?;
        if n_worlds > MAX_CLOSED_LOOP_WORLDS {
            return Err(value_error(format!(
                "closed-loop total worlds must be <= {MAX_CLOSED_LOOP_WORLDS}, got {n_worlds}"
            )));
        }
        let at = readable(&action_types, need, "action_types")?.to_vec();
        let es = readable(&entity_slots, need, "entity_slots")?.to_vec();
        let cm = readable(&card_masks, need, "card_masks")?.to_vec();
        let tm = readable(&target_masks, need, "target_masks")?.to_vec();
        let cnt = readable(&counts, k, "counts")?.to_vec();
        let mode = parse_closed_loop_mode(mode)?;
        let inner = &self.inner;
        let rollout = py
            .detach(|| {
                inner.start_closed_loop_rollout_strided(
                    mode,
                    &row_indices,
                    &at,
                    &es,
                    &cm,
                    &tm,
                    &cnt,
                    max_candidates,
                    worlds_per_candidate,
                    max_play_actions,
                    max_steps,
                    budget_ms,
                    stride,
                    world_k_offset,
                )
            })
            .map_err(value_error)?;
        Ok(NativeClosedLoopRollout { inner: rollout })
    }

    #[pyo3(signature = (
        row_index, mode, action_types, entity_slots, card_masks, target_masks,
        max_candidates, worlds_per_candidate, max_play_actions, max_steps, budget_ms,
        seed_index, decision_index, inflection_idx
    ))]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn create_closed_loop_task(
        &self,
        py: Python<'_>,
        row_index: usize,
        mode: &str,
        action_types: PyReadonlyArray1<'_, u8>,
        entity_slots: PyReadonlyArray1<'_, u8>,
        card_masks: PyReadonlyArray1<'_, u32>,
        target_masks: PyReadonlyArray1<'_, u32>,
        max_candidates: usize,
        worlds_per_candidate: usize,
        max_play_actions: u32,
        max_steps: u32,
        budget_ms: f64,
        seed_index: u32,
        decision_index: u32,
        inflection_idx: u16,
    ) -> PyResult<NativeClosedLoopTask> {
        let mode = parse_closed_loop_mode(mode)?;
        if !budget_ms.is_finite() || budget_ms < 0.0 {
            return Err(value_error("budget_ms must be finite and >= 0"));
        }
        let at = action_types.as_slice().map_err(value_error)?.to_vec();
        let es = entity_slots.as_slice().map_err(value_error)?.to_vec();
        let cm = card_masks.as_slice().map_err(value_error)?.to_vec();
        let tm = target_masks.as_slice().map_err(value_error)?.to_vec();
        let inner = &self.inner;
        let spec = py
            .detach(|| {
                inner.create_closed_loop_task(
                    row_index,
                    mode,
                    &at,
                    &es,
                    &cm,
                    &tm,
                    max_candidates,
                    worlds_per_candidate,
                    max_play_actions,
                    max_steps,
                    budget_ms,
                    seed_index,
                    decision_index,
                    inflection_idx,
                )
            })
            .map_err(value_error)?;
        Ok(NativeClosedLoopTask { inner: Some(spec) })
    }

    pub(super) fn write_batch_into(
        &self,
        py: Python<'_>,
        mut obs: PyBuffer<f32>,
        mut masks: PyBuffer<u8>,
    ) -> PyResult<usize> {
        let k = self.inner.active_count();
        let m = self.inner.num_macro_actions();
        let max_slots = self.inner.max_slots();
        disjoint(&[span(&obs)?, span(&masks)?])?;
        if obs.item_count() < max_slots * HYBRID_OBS_DIM && obs.item_count() < k * HYBRID_OBS_DIM {
            return Err(value_error("obs buffer too small for active batch"));
        }
        if masks.item_count() < max_slots * m && masks.item_count() < k * m {
            return Err(value_error("masks buffer too small for active batch"));
        }
        let obs_len = obs.item_count();
        let mask_len = masks.item_count();
        let obs_slice = writable(&mut obs, obs_len, "obs")?;
        let mask_slice = writable(&mut masks, mask_len, "masks")?;
        let inner = &self.inner;
        py.detach(|| inner.write_batch_into(obs_slice, mask_slice))
            .map_err(value_error)
    }

    pub(super) fn write_token_batch_into(
        &self,
        py: Python<'_>,
        mut global_feats: PyBuffer<f32>,
        mut group_feats: PyBuffer<f32>,
        mut cat_ids: PyBuffer<i64>,
        mut pad_mask: PyBuffer<u8>,
    ) -> PyResult<usize> {
        let k = self.inner.active_count();
        let max_slots = self.inner.max_slots();
        let tv = self.inner.token_version();
        let cat_stride = ENTITY_SLOTS * NUM_CAT_FIELDS;
        let check = |buf_len: usize, stride: usize, what: &str| -> PyResult<()> {
            if buf_len < k * stride && buf_len < max_slots * stride {
                return Err(value_error(format!(
                    "{what} buffer too small for active batch"
                )));
            }
            Ok(())
        };
        check(global_feats.item_count(), tv.global_dim(), "global_feats")?;
        check(group_feats.item_count(), tv.group_flat_dim(), "group_feats")?;
        check(cat_ids.item_count(), cat_stride, "cat_ids")?;
        check(pad_mask.item_count(), TOKEN_SEQ_LEN, "pad_mask")?;
        disjoint(&[
            span(&global_feats)?,
            span(&group_feats)?,
            span(&cat_ids)?,
            span(&pad_mask)?,
        ])?;
        let global_len = global_feats.item_count();
        let group_len = group_feats.item_count();
        let cat_len = cat_ids.item_count();
        let pad_len = pad_mask.item_count();
        let global_slice = writable(&mut global_feats, global_len, "global_feats")?;
        let group_slice = writable(&mut group_feats, group_len, "group_feats")?;
        let cat_slice = writable(&mut cat_ids, cat_len, "cat_ids")?;
        let pad_slice = writable(&mut pad_mask, pad_len, "pad_mask")?;
        let inner = &self.inner;
        py.detach(|| inner.write_token_batch_into(global_slice, group_slice, cat_slice, pad_slice))
            .map_err(value_error)
    }

    #[pyo3(signature = (actions, batch_latency_ms = 0.0))]
    pub(super) fn step_batch(
        &mut self,
        py: Python<'_>,
        actions: Vec<i64>,
        batch_latency_ms: f64,
    ) -> PyResult<usize> {
        let actions = decode_action_slice_i64(&actions, self.inner.num_macro_actions(), "actions")?;
        let inner = &mut self.inner;
        py.detach(|| inner.step_batch(&actions, batch_latency_ms))
            .map_err(value_error)
    }

    #[pyo3(signature = (actions, batch_latency_ms = 0.0))]
    pub(super) fn step_batch_i64(
        &mut self,
        py: Python<'_>,
        actions: PyBuffer<i64>,
        batch_latency_ms: f64,
    ) -> PyResult<usize> {
        let k = self.inner.active_count();
        let act_usize: Vec<usize> =
            decode_i64_actions(&actions, k, self.inner.num_macro_actions(), "actions")?;
        let inner = &mut self.inner;
        py.detach(|| inner.step_batch(&act_usize, batch_latency_ms))
            .map_err(value_error)
    }

    #[pyo3(signature = (actions, card_masks, batch_latency_ms = 0.0))]
    pub(super) fn step_batch_with_cards_i64(
        &mut self,
        py: Python<'_>,
        actions: PyBuffer<i64>,
        card_masks: PyBuffer<u32>,
        batch_latency_ms: f64,
    ) -> PyResult<usize> {
        let k = self.inner.active_count();
        let act_usize: Vec<usize> =
            decode_i64_actions(&actions, k, self.inner.num_macro_actions(), "actions")?;
        let card_vec: Vec<u32> = readable(&card_masks, k, "card_masks")?.to_vec();
        let inner = &mut self.inner;
        py.detach(|| inner.step_batch_with_cards(&act_usize, &card_vec, batch_latency_ms))
            .map_err(value_error)
    }

    #[pyo3(signature = (actions, card_masks, followups, batch_latency_ms = 0.0))]
    pub(super) fn step_batch_with_cards_followups_i64(
        &mut self,
        py: Python<'_>,
        actions: PyBuffer<i64>,
        card_masks: PyBuffer<u32>,
        followups: PyBuffer<i64>,
        batch_latency_ms: f64,
    ) -> PyResult<usize> {
        let k = self.inner.active_count();
        let limit = self.inner.num_macro_actions();
        let act_usize: Vec<usize> = decode_i64_actions(&actions, k, limit, "actions")?;
        let card_vec: Vec<u32> = readable(&card_masks, k, "card_masks")?.to_vec();
        let follow_vec: Vec<i64> = validate_followup_ids(&followups, k, limit, "followups")?;
        let inner = &mut self.inner;
        py.detach(|| {
            inner.step_batch_with_cards_followups(
                &act_usize,
                &card_vec,
                &follow_vec,
                batch_latency_ms,
            )
        })
        .map_err(value_error)
    }

    pub(super) fn write_physics_summary_into(
        &self,
        py: Python<'_>,
        mut physics_summary: PyBuffer<f32>,
    ) -> PyResult<usize> {
        let k = self.inner.active_count();
        if physics_summary.item_count() < k * PHYSICS_SUMMARY_DIM {
            return Err(value_error(
                "physics_summary buffer too small for active batch",
            ));
        }
        let len = physics_summary.item_count();
        let slice = writable(&mut physics_summary, len, "physics_summary")?;
        let inner = &self.inner;
        py.detach(|| inner.write_physics_summary_into(slice))
            .map_err(value_error)
    }

    pub(super) fn write_solver_card_masks_into(
        &self,
        py: Python<'_>,
        mut play_masks: PyBuffer<u32>,
        mut discard_masks: PyBuffer<u32>,
    ) -> PyResult<usize> {
        let k = self.inner.active_count();
        if play_masks.item_count() < k || discard_masks.item_count() < k {
            return Err(value_error("card mask buffer too small for active batch"));
        }
        disjoint(&[span(&play_masks)?, span(&discard_masks)?])?;
        let play_len = play_masks.item_count();
        let discard_len = discard_masks.item_count();
        let play_slice = writable(&mut play_masks, play_len, "play_masks")?;
        let discard_slice = writable(&mut discard_masks, discard_len, "discard_masks")?;
        let inner = &self.inner;
        py.detach(|| inner.write_solver_card_masks_into(play_slice, discard_slice))
            .map_err(value_error)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_pointer_mask_batch_into(
        &self,
        py: Python<'_>,
        mut action_type_mask: PyBuffer<u32>,
        mut entity_mask: PyBuffer<u64>,
        mut card_active: PyBuffer<u8>,
        mut card_min: PyBuffer<u8>,
        mut card_max: PyBuffer<u8>,
        mut card_allowed: PyBuffer<u32>,
        mut card_forced: PyBuffer<u32>,
    ) -> PyResult<usize> {
        let k = self.inner.active_count();
        let max_slots = self.inner.max_slots();
        let c = POINTER_NUM_CARD_ENTITIES;
        let check = |buf_len: usize, stride: usize, what: &str| -> PyResult<()> {
            if buf_len < k * stride && buf_len < max_slots * stride {
                return Err(value_error(format!(
                    "{what} buffer too small for active batch"
                )));
            }
            Ok(())
        };
        check(action_type_mask.item_count(), 1, "action_type_mask")?;
        check(
            entity_mask.item_count(),
            NUM_POINTER_ACTION_TYPES,
            "entity_mask",
        )?;
        check(card_active.item_count(), c, "card_active")?;
        check(card_min.item_count(), c, "card_min")?;
        check(card_max.item_count(), c, "card_max")?;
        check(card_allowed.item_count(), c, "card_allowed")?;
        check(card_forced.item_count(), c, "card_forced")?;
        disjoint(&[
            span(&action_type_mask)?,
            span(&entity_mask)?,
            span(&card_active)?,
            span(&card_min)?,
            span(&card_max)?,
            span(&card_allowed)?,
            span(&card_forced)?,
        ])?;
        let action_type_len = action_type_mask.item_count();
        let entity_len = entity_mask.item_count();
        let card_active_len = card_active.item_count();
        let card_min_len = card_min.item_count();
        let card_max_len = card_max.item_count();
        let card_allowed_len = card_allowed.item_count();
        let card_forced_len = card_forced.item_count();
        let action_type_slice =
            writable(&mut action_type_mask, action_type_len, "action_type_mask")?;
        let entity_slice = writable(&mut entity_mask, entity_len, "entity_mask")?;
        let card_active_slice = writable(&mut card_active, card_active_len, "card_active")?;
        let card_min_slice = writable(&mut card_min, card_min_len, "card_min")?;
        let card_max_slice = writable(&mut card_max, card_max_len, "card_max")?;
        let card_allowed_slice = writable(&mut card_allowed, card_allowed_len, "card_allowed")?;
        let card_forced_slice = writable(&mut card_forced, card_forced_len, "card_forced")?;
        let inner = &self.inner;
        py.detach(|| {
            inner.write_pointer_mask_batch_into(
                action_type_slice,
                entity_slice,
                card_active_slice,
                card_min_slice,
                card_max_slice,
                card_allowed_slice,
                card_forced_slice,
            )
        })
        .map_err(value_error)
    }

    #[pyo3(signature = (action_types, entity_slots, card_masks, target_masks, batch_latency_ms = 0.0))]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_batch_pointer(
        &mut self,
        py: Python<'_>,
        action_types: PyBuffer<u8>,
        entity_slots: PyBuffer<u8>,
        card_masks: PyBuffer<u32>,
        target_masks: PyBuffer<u32>,
        batch_latency_ms: f64,
    ) -> PyResult<usize> {
        let k = self.inner.active_count();
        let at_vec: Vec<u8> = readable(&action_types, k, "action_types")?.to_vec();
        let es_vec: Vec<u8> = readable(&entity_slots, k, "entity_slots")?.to_vec();
        let cm_vec: Vec<u32> = readable(&card_masks, k, "card_masks")?.to_vec();
        let tm_vec: Vec<u32> = readable(&target_masks, k, "target_masks")?.to_vec();
        let inner = &mut self.inner;
        py.detach(|| inner.step_batch_pointer(&at_vec, &es_vec, &cm_vec, &tm_vec, batch_latency_ms))
            .map_err(value_error)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_combat_candidates_into(
        &self,
        py: Python<'_>,
        mut play_feats: PyBuffer<f32>,
        mut play_masks: PyBuffer<u32>,
        mut play_valid: PyBuffer<u8>,
        mut disc_feats: PyBuffer<f32>,
        mut disc_masks: PyBuffer<u32>,
        mut disc_valid: PyBuffer<u8>,
    ) -> PyResult<usize> {
        let k = self.inner.active_count();
        let req_play_feats = k * K_PLAY * PLAY_CAND_FEAT_DIM;
        let req_play_masks = k * K_PLAY;
        let req_play_valid = k * K_PLAY;
        let req_disc_feats = k * K_DISC * DISC_CAND_FEAT_DIM;
        let req_disc_masks = k * K_DISC;
        let req_disc_valid = k * K_DISC;
        if play_feats.item_count() < req_play_feats
            || play_masks.item_count() < req_play_masks
            || play_valid.item_count() < req_play_valid
            || disc_feats.item_count() < req_disc_feats
            || disc_masks.item_count() < req_disc_masks
            || disc_valid.item_count() < req_disc_valid
        {
            return Err(value_error(
                "combat candidate buffer too small for active batch",
            ));
        }
        disjoint(&[
            span(&play_feats)?,
            span(&play_masks)?,
            span(&play_valid)?,
            span(&disc_feats)?,
            span(&disc_masks)?,
            span(&disc_valid)?,
        ])?;
        let pf_len = play_feats.item_count();
        let pm_len = play_masks.item_count();
        let pv_len = play_valid.item_count();
        let df_len = disc_feats.item_count();
        let dm_len = disc_masks.item_count();
        let dv_len = disc_valid.item_count();
        let pf = writable(&mut play_feats, pf_len, "play_feats")?;
        let pm = writable(&mut play_masks, pm_len, "play_masks")?;
        let pv = writable(&mut play_valid, pv_len, "play_valid")?;
        let df = writable(&mut disc_feats, df_len, "disc_feats")?;
        let dm = writable(&mut disc_masks, dm_len, "disc_masks")?;
        let dv = writable(&mut disc_valid, dv_len, "disc_valid")?;
        let inner = &self.inner;
        py.detach(|| inner.write_combat_candidates_into(pf, pm, pv, df, dm, dv))
            .map_err(value_error)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_combat_subsets_into(
        &self,
        py: Python<'_>,
        mut play_masks: PyBuffer<u16>,
        mut play_feats: PyBuffer<f32>,
        mut play_count: PyBuffer<i32>,
        mut disc_masks: PyBuffer<u16>,
        mut disc_feats: PyBuffer<f32>,
        mut disc_count: PyBuffer<i32>,
    ) -> PyResult<usize> {
        let k = self.inner.active_count();
        let req_play_masks = k * SUBSET_MAX;
        let req_play_feats = k * SUBSET_MAX * SUBSET_FEAT_DIM;
        let req_play_count = k;
        let req_disc_masks = k * SUBSET_MAX;
        let req_disc_feats = k * SUBSET_MAX * SUBSET_FEAT_DIM;
        let req_disc_count = k;
        if play_masks.item_count() < req_play_masks
            || play_feats.item_count() < req_play_feats
            || play_count.item_count() < req_play_count
            || disc_masks.item_count() < req_disc_masks
            || disc_feats.item_count() < req_disc_feats
            || disc_count.item_count() < req_disc_count
        {
            return Err(value_error(
                "combat subset buffer too small for active batch",
            ));
        }
        disjoint(&[
            span(&play_masks)?,
            span(&play_feats)?,
            span(&play_count)?,
            span(&disc_masks)?,
            span(&disc_feats)?,
            span(&disc_count)?,
        ])?;
        let pm_len = play_masks.item_count();
        let pf_len = play_feats.item_count();
        let pc_len = play_count.item_count();
        let dm_len = disc_masks.item_count();
        let df_len = disc_feats.item_count();
        let dc_len = disc_count.item_count();
        let pm = writable(&mut play_masks, pm_len, "play_masks")?;
        let pf = writable(&mut play_feats, pf_len, "play_feats")?;
        let pc = writable(&mut play_count, pc_len, "play_count")?;
        let dm = writable(&mut disc_masks, dm_len, "disc_masks")?;
        let df = writable(&mut disc_feats, df_len, "disc_feats")?;
        let dc = writable(&mut disc_count, dc_len, "disc_count")?;
        let inner = &self.inner;
        py.detach(|| inner.write_combat_subsets_into(pm, pf, pc, dm, df, dc))
            .map_err(value_error)
    }

    pub(super) fn active_seeds(&self) -> Vec<String> {
        self.inner.active_slot_seeds()
    }

    #[pyo3(signature = (
        action_types, card_masks, counts, max_candidates, k_shuffles, budget_ms,
        debug_hidden_deck_salt, cand_flags, terminal, global_feats, group_feats,
        cat_ids, pad_mask, physics_summary = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_combat_lookahead_into(
        &self,
        py: Python<'_>,
        action_types: PyBuffer<u8>,
        card_masks: PyBuffer<u32>,
        counts: PyBuffer<u8>,
        max_candidates: usize,
        k_shuffles: usize,
        budget_ms: f64,
        debug_hidden_deck_salt: u64,
        mut cand_flags: PyBuffer<u8>,
        mut terminal: PyBuffer<u8>,
        mut global_feats: PyBuffer<f32>,
        mut group_feats: PyBuffer<f32>,
        mut cat_ids: PyBuffer<i64>,
        mut pad_mask: PyBuffer<u8>,
        mut physics_summary: Option<PyBuffer<f32>>,
    ) -> PyResult<usize> {
        let k = self.inner.active_count();
        let action_types_len = action_types.item_count();
        let card_masks_len = card_masks.item_count();
        let counts_len = counts.item_count();
        if !budget_ms.is_finite() || budget_ms < 0.0 {
            return Err(value_error("budget_ms must be finite and >= 0"));
        }
        if max_candidates == 0 || max_candidates > MAX_LOOKAHEAD_CANDIDATES {
            return Err(value_error(format!(
                "max_candidates must be in 1..={MAX_LOOKAHEAD_CANDIDATES}, got {max_candidates}"
            )));
        }
        if k_shuffles == 0 || k_shuffles > MAX_LOOKAHEAD_SHUFFLES {
            return Err(value_error(format!(
                "k_shuffles must be in 1..={MAX_LOOKAHEAD_SHUFFLES}, got {k_shuffles}"
            )));
        }
        let total_cands = checked_mul_usize(k, max_candidates, "lookahead candidates")?;
        if total_cands > MAX_LOOKAHEAD_TOTAL_CANDS {
            return Err(value_error(format!(
                "lookahead total candidates must be <= {MAX_LOOKAHEAD_TOTAL_CANDS}, got {total_cands}"
            )));
        }
        if action_types_len < total_cands || card_masks_len < total_cands || counts_len < k {
            return Err(value_error("lookahead input buffers too small"));
        }
        let total_rows = checked_mul_usize(total_cands, k_shuffles, "lookahead rows")?;
        if total_rows > MAX_LOOKAHEAD_TOTAL_ROWS {
            return Err(value_error(format!(
                "lookahead total rows must be <= {MAX_LOOKAHEAD_TOTAL_ROWS}, got {total_rows}"
            )));
        }
        let summary_len = checked_mul_usize(
            total_rows,
            PHYSICS_SUMMARY_DIM,
            "lookahead physics_summary buffer size",
        )?;
        if let Some(ref s) = physics_summary
            && s.item_count() < summary_len
        {
            return Err(value_error("lookahead physics_summary buffer too small"));
        }
        let mut spans = vec![
            span(&cand_flags)?,
            span(&terminal)?,
            span(&global_feats)?,
            span(&group_feats)?,
            span(&cat_ids)?,
            span(&pad_mask)?,
        ];
        if let Some(ref s) = physics_summary {
            spans.push(span(s)?);
        }
        disjoint(&spans)?;
        let at_vec = readable(&action_types, action_types_len, "action_types")?.to_vec();
        let cm_vec = readable(&card_masks, card_masks_len, "card_masks")?.to_vec();
        let cnt_vec = readable(&counts, counts_len, "counts")?.to_vec();
        let cf_len = cand_flags.item_count();
        let term_len = terminal.item_count();
        let g_len = global_feats.item_count();
        let grp_len = group_feats.item_count();
        let cat_len = cat_ids.item_count();
        let pad_len = pad_mask.item_count();
        let cf = writable(&mut cand_flags, cf_len, "cand_flags")?;
        let term = writable(&mut terminal, term_len, "terminal")?;
        let g = writable(&mut global_feats, g_len, "global_feats")?;
        let grp = writable(&mut group_feats, grp_len, "group_feats")?;
        let cat = writable(&mut cat_ids, cat_len, "cat_ids")?;
        let pad = writable(&mut pad_mask, pad_len, "pad_mask")?;
        let summary_slice = match physics_summary.as_mut() {
            Some(buf) => {
                let sl = buf.item_count();
                Some(writable(buf, sl, "physics_summary")?)
            }
            None => None,
        };
        let inner = &self.inner;
        py.detach(|| {
            inner.write_combat_lookahead_into(
                &at_vec,
                &cm_vec,
                &cnt_vec,
                max_candidates,
                k_shuffles,
                budget_ms,
                debug_hidden_deck_salt,
                cf,
                term,
                g,
                grp,
                cat,
                pad,
                summary_slice,
            )
        })
        .map_err(value_error)
    }

    #[pyo3(signature = (
        actions_flat,
        counts,
        max_candidates,
        valid,
        global_feats,
        group_feats,
        cat_ids,
        pad_mask,
        budget_ms = 25.0,
        flags = None,
        physics_summary = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_shop_lookahead_into(
        &self,
        py: Python<'_>,
        actions_flat: PyBuffer<i64>,
        counts: PyBuffer<i64>,
        max_candidates: usize,
        mut valid: PyBuffer<u8>,
        mut global_feats: PyBuffer<f32>,
        mut group_feats: PyBuffer<f32>,
        mut cat_ids: PyBuffer<i64>,
        mut pad_mask: PyBuffer<u8>,
        budget_ms: f64,
        mut flags: Option<PyBuffer<u8>>,
        mut physics_summary: Option<PyBuffer<f32>>,
    ) -> PyResult<usize> {
        let k = self.inner.active_count();
        let actions_len = actions_flat.item_count();
        let counts_len = counts.item_count();
        if !budget_ms.is_finite() || budget_ms < 0.0 {
            return Err(value_error("budget_ms must be finite and >= 0"));
        }
        if max_candidates == 0 || max_candidates > MAX_LOOKAHEAD_CANDIDATES {
            return Err(value_error(format!(
                "max_candidates must be in 1..={MAX_LOOKAHEAD_CANDIDATES}, got {max_candidates}"
            )));
        }
        let total_cands = checked_mul_usize(k, max_candidates, "shop lookahead candidates")?;
        if total_cands > MAX_LOOKAHEAD_TOTAL_CANDS {
            return Err(value_error(format!(
                "shop lookahead total candidates must be <= {MAX_LOOKAHEAD_TOTAL_CANDS}, got {total_cands}"
            )));
        }
        let needed_actions = checked_mul_usize(total_cands, 2, "shop lookahead actions")?;
        if actions_len < needed_actions || counts_len < k {
            return Err(value_error("shop lookahead input buffers too small"));
        }
        let summary_len = checked_mul_usize(
            total_cands,
            PHYSICS_SUMMARY_DIM,
            "shop physics_summary buffer size",
        )?;
        if let Some(ref s) = physics_summary
            && s.item_count() < summary_len
        {
            return Err(value_error(
                "shop lookahead physics_summary buffer too small",
            ));
        }
        let mut spans = vec![
            span(&valid)?,
            span(&global_feats)?,
            span(&group_feats)?,
            span(&cat_ids)?,
            span(&pad_mask)?,
        ];
        if let Some(f) = flags.as_ref() {
            spans.push(span(f)?);
        }
        if let Some(ref s) = physics_summary {
            spans.push(span(s)?);
        }
        disjoint(&spans)?;
        let actions_vec = readable(&actions_flat, actions_len, "actions_flat")?.to_vec();
        let counts_vec = readable(&counts, counts_len, "counts")?.to_vec();
        let valid_len = valid.item_count();
        let g_len = global_feats.item_count();
        let grp_len = group_feats.item_count();
        let cat_len = cat_ids.item_count();
        let pad_len = pad_mask.item_count();
        let valid_slice = writable(&mut valid, valid_len, "valid")?;
        let g = writable(&mut global_feats, g_len, "global_feats")?;
        let grp = writable(&mut group_feats, grp_len, "group_feats")?;
        let cat = writable(&mut cat_ids, cat_len, "cat_ids")?;
        let pad = writable(&mut pad_mask, pad_len, "pad_mask")?;
        let flags_slice: Option<&mut [u8]> = match flags.as_mut() {
            Some(f) => {
                let fl = f.item_count();
                Some(writable(f, fl, "flags")?)
            }
            None => None,
        };
        let summary_slice = match physics_summary.as_mut() {
            Some(buf) => {
                let sl = buf.item_count();
                Some(writable(buf, sl, "physics_summary")?)
            }
            None => None,
        };
        let inner = &self.inner;
        py.detach(|| {
            inner.write_shop_lookahead_into(
                &actions_vec,
                &counts_vec,
                max_candidates,
                budget_ms,
                valid_slice,
                flags_slice,
                g,
                grp,
                cat,
                pad,
                summary_slice,
            )
        })
        .map_err(value_error)
    }

    pub(super) fn summary_json(&mut self, py: Python<'_>) -> String {
        let inner = &mut self.inner;
        py.detach(|| inner.summary_json())
    }
}
