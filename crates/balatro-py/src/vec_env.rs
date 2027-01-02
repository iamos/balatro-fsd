//! PyO3 `NativeHybridVecEnv` binding.

use super::*;

#[pyclass(name = "NativeHybridVecEnv", module = "balatro_fsd._native")]
pub(super) struct NativeHybridVecEnv {
    pub(super) inner: HybridVecEnvCore,
}

#[pymethods]
impl NativeHybridVecEnv {
    #[new]
    #[pyo3(signature = (
        n_envs,
        n_threads = 0,
        stake = 1,
        seed_prefix = "HYBRID_PPO_".to_string(),
        max_steps = 1500,
        reward_mode = "v2".to_string(),
        reward_config_json = None,
        hard_seeds = None,
        num_macro_actions = 36,
        stop_on_win = false,
        stake_mixture = None,
        optimize_order = false,
        obs_version = "v7".to_string(),
        deck = "b_red".to_string(),
        back = None,
        fdr_mix_ratio = 0.0,
        fdr_min_ante = 2,
        fdr_max_ante = 5,
        fdr_ring_cap = 512,
        fdr_max_replays = 4,
        deck_mixture = None,
        fdr_weighted_selection = false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        py: Python<'_>,
        n_envs: usize,
        n_threads: usize,
        stake: u8,
        seed_prefix: String,
        max_steps: usize,
        reward_mode: String,
        reward_config_json: Option<String>,
        hard_seeds: Option<Vec<String>>,
        num_macro_actions: usize,
        stop_on_win: bool,
        stake_mixture: Option<Vec<(u8, f64)>>,
        optimize_order: bool,
        obs_version: String,
        deck: String,
        back: Option<String>,
        fdr_mix_ratio: f64,
        fdr_min_ante: u8,
        fdr_max_ante: u8,
        fdr_ring_cap: usize,
        fdr_max_replays: u32,
        deck_mixture: Option<Vec<(String, f64)>>,
        fdr_weighted_selection: bool,
    ) -> PyResult<Self> {
        let token_version = TokenVersion::parse(&obs_version)
            .ok_or_else(|| value_error(format!("unknown obs_version: {obs_version}")))?;
        let back_id =
            parse_deck_back(back.as_deref().unwrap_or(deck.as_str())).map_err(value_error)?;
        let deck_mixture =
            parse_deck_mixture(deck_mixture.unwrap_or_default()).map_err(value_error)?;
        let reward_cfg: RewardConfig = match reward_config_json {
            Some(ref s) if !s.trim().is_empty() => serde_json::from_str(s).map_err(value_error)?,
            _ => RewardConfig::default(),
        };
        let fdr_config = FdrConfig {
            mix_ratio: fdr_mix_ratio,
            min_ante: fdr_min_ante,
            max_ante: fdr_max_ante,
            ring_cap: fdr_ring_cap,
            max_replays: fdr_max_replays,
            weighted_selection: fdr_weighted_selection,
        }
        .validated()
        .map_err(value_error)?;
        let threads = if n_threads == 0 {
            n_envs.clamp(1, 24)
        } else {
            n_threads
        };
        let seeds = hard_seeds.unwrap_or_default();
        let mixture = stake_mixture.unwrap_or_default();
        let inner = py
            .detach(|| {
                HybridVecEnvCore::new_with_back_fdr_and_deck_mixture(
                    n_envs,
                    threads,
                    stake,
                    mixture,
                    seed_prefix,
                    max_steps,
                    &reward_mode,
                    reward_cfg,
                    seeds,
                    num_macro_actions,
                    stop_on_win,
                    optimize_order,
                    token_version,
                    Some(back_id),
                    fdr_config,
                    deck_mixture,
                )
            })
            .map_err(value_error)?;
        Ok(Self { inner })
    }

    #[getter]
    pub(super) fn n_envs(&self) -> usize {
        self.inner.len()
    }

    #[getter]
    pub(super) fn num_macro_actions(&self) -> usize {
        self.inner.num_macro_actions()
    }

    pub(super) fn reset_all_into(
        &mut self,
        py: Python<'_>,
        mut obs: PyBuffer<f32>,
        mut masks: PyBuffer<u8>,
    ) -> PyResult<()> {
        let n = self.inner.len();
        let m = self.inner.num_macro_actions();
        disjoint(&[span(&obs)?, span(&masks)?])?;
        let obs_slice = writable(&mut obs, n * HYBRID_OBS_DIM, "obs")?;
        let mask_slice = writable(&mut masks, n * m, "masks")?;
        let inner = &mut self.inner;
        py.detach(|| inner.reset_all_into(obs_slice, mask_slice))
            .map_err(value_error)
    }

    #[pyo3(signature = (actions, obs, masks, full_infos = false))]
    pub(super) fn step_batch_into<'py>(
        &mut self,
        py: Python<'py>,
        actions: Vec<i64>,
        mut obs: PyBuffer<f32>,
        mut masks: PyBuffer<u8>,
        full_infos: bool,
    ) -> PyResult<StepInfos<'py>> {
        let n = self.inner.len();
        let m = self.inner.num_macro_actions();
        let include_fdr_fields = self.inner.fdr_enabled();
        let actions = decode_action_slice_i64(&actions, m, "actions")?;
        disjoint(&[span(&obs)?, span(&masks)?])?;
        let obs_slice = writable(&mut obs, n * HYBRID_OBS_DIM, "obs")?;
        let mask_slice = writable(&mut masks, n * m, "masks")?;
        let inner = &mut self.inner;
        let outcomes = py
            .detach(|| inner.step_batch_into(&actions, obs_slice, mask_slice))
            .map_err(value_error)?;
        build_infos(py, outcomes, full_infos, include_fdr_fields)
    }

    #[pyo3(signature = (actions, card_masks, obs, masks, full_infos = false))]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_batch_with_cards_i64<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyBuffer<i64>,
        card_masks: PyBuffer<u32>,
        mut obs: PyBuffer<f32>,
        mut masks: PyBuffer<u8>,
        full_infos: bool,
    ) -> PyResult<StepInfos<'py>> {
        let n = self.inner.len();
        let m = self.inner.num_macro_actions();
        let include_fdr_fields = self.inner.fdr_enabled();
        disjoint(&[span(&obs)?, span(&masks)?])?;
        let act_usize: Vec<usize> = decode_i64_actions(&actions, n, m, "actions")?;
        let card_vec: Vec<u32> = readable(&card_masks, n, "card_masks")?.to_vec();
        let obs_slice = writable(&mut obs, n * HYBRID_OBS_DIM, "obs")?;
        let mask_slice = writable(&mut masks, n * m, "masks")?;
        let inner = &mut self.inner;
        let outcomes = py
            .detach(|| {
                inner.step_batch_with_cards_into(&act_usize, &card_vec, obs_slice, mask_slice)
            })
            .map_err(value_error)?;
        build_infos(py, outcomes, full_infos, include_fdr_fields)
    }

    pub(super) fn write_solver_card_masks_into(
        &mut self,
        py: Python<'_>,
        mut play_masks: PyBuffer<u32>,
        mut discard_masks: PyBuffer<u32>,
    ) -> PyResult<()> {
        let n = self.inner.len();
        disjoint(&[span(&play_masks)?, span(&discard_masks)?])?;
        let play_slice = writable(&mut play_masks, n, "play_masks")?;
        let discard_slice = writable(&mut discard_masks, n, "discard_masks")?;
        let inner = &mut self.inner;
        py.detach(|| inner.write_solver_card_masks_into(play_slice, discard_slice))
            .map_err(value_error)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_pointer_masks_into(
        &mut self,
        py: Python<'_>,
        mut action_type_mask: PyBuffer<u32>,
        mut entity_mask: PyBuffer<u64>,
        mut card_active: PyBuffer<u8>,
        mut card_min: PyBuffer<u8>,
        mut card_max: PyBuffer<u8>,
        mut card_allowed: PyBuffer<u32>,
        mut card_forced: PyBuffer<u32>,
    ) -> PyResult<()> {
        let n = self.inner.len();
        let c = POINTER_NUM_CARD_ENTITIES;
        disjoint(&[
            span(&action_type_mask)?,
            span(&entity_mask)?,
            span(&card_active)?,
            span(&card_min)?,
            span(&card_max)?,
            span(&card_allowed)?,
            span(&card_forced)?,
        ])?;
        let action_type_slice = writable(&mut action_type_mask, n, "action_type_mask")?;
        let entity_slice = writable(
            &mut entity_mask,
            n * NUM_POINTER_ACTION_TYPES,
            "entity_mask",
        )?;
        let card_active_slice = writable(&mut card_active, n * c, "card_active")?;
        let card_min_slice = writable(&mut card_min, n * c, "card_min")?;
        let card_max_slice = writable(&mut card_max, n * c, "card_max")?;
        let card_allowed_slice = writable(&mut card_allowed, n * c, "card_allowed")?;
        let card_forced_slice = writable(&mut card_forced, n * c, "card_forced")?;
        let inner = &mut self.inner;
        py.detach(|| {
            inner.write_pointer_masks_into(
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

    #[pyo3(signature = (
        action_types, entity_slots, card_masks, target_masks,
        obs, masks, rewards, dones,
        global_feats, group_feats, cat_ids, pad_mask, privileged,
        full_infos = false, physics_summary = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_batch_pointer_zero_copy_tokens_priv<'py>(
        &mut self,
        py: Python<'py>,
        action_types: PyBuffer<u8>,
        entity_slots: PyBuffer<u8>,
        card_masks: PyBuffer<u32>,
        target_masks: PyBuffer<u32>,
        mut obs: PyBuffer<f32>,
        mut masks: PyBuffer<u8>,
        mut rewards: PyBuffer<f32>,
        mut dones: PyBuffer<u8>,
        mut global_feats: PyBuffer<f32>,
        mut group_feats: PyBuffer<f32>,
        mut cat_ids: PyBuffer<i64>,
        mut pad_mask: PyBuffer<u8>,
        mut privileged: PyBuffer<f32>,
        full_infos: bool,
        mut physics_summary: Option<PyBuffer<f32>>,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let n = self.inner.len();
        let m = self.inner.num_macro_actions();
        let tv = self.inner.token_version();
        let include_fdr_fields = self.inner.fdr_enabled();
        token_buffer_check(n, tv, &global_feats, &group_feats, &cat_ids, &pad_mask)?;
        priv_buffer_check(n, &privileged)?;
        if let Some(ref s) = physics_summary {
            physics_summary_buffer_check(n, s)?;
        }
        let mut spans = [
            span(&action_types)?,
            span(&entity_slots)?,
            span(&card_masks)?,
            span(&target_masks)?,
            span(&obs)?,
            span(&masks)?,
            span(&rewards)?,
            span(&dones)?,
            span(&global_feats)?,
            span(&group_feats)?,
            span(&cat_ids)?,
            span(&pad_mask)?,
            span(&privileged)?,
            0..0,
        ];
        if let Some(ref s) = physics_summary {
            spans[13] = span(s)?;
            disjoint(&spans[..14])?;
        } else {
            disjoint(&spans[..13])?;
        }
        let at_slice = readable(&action_types, n, "action_types")?;
        let es_slice = readable(&entity_slots, n, "entity_slots")?;
        let cm_slice = readable(&card_masks, n, "card_masks")?;
        let tm_slice = readable(&target_masks, n, "target_masks")?;
        let obs_slice = writable(&mut obs, n * HYBRID_OBS_DIM, "obs")?;
        let mask_slice = writable(&mut masks, n * m, "masks")?;
        let rewards_slice = writable(&mut rewards, n, "rewards")?;
        let dones_slice = writable(&mut dones, n, "dones")?;
        let global_slice = writable(&mut global_feats, n * tv.global_dim(), "global_feats")?;
        let group_slice = writable(&mut group_feats, n * tv.group_flat_dim(), "group_feats")?;
        let cat_slice = writable(&mut cat_ids, n * TOKEN_CAT_STRIDE, "cat_ids")?;
        let pad_slice = writable(&mut pad_mask, n * TOKEN_SEQ_LEN, "pad_mask")?;
        let priv_slice = writable(&mut privileged, n * PRIV_DIM, "privileged")?;
        let summary_slice = match physics_summary.as_mut() {
            Some(buf) => Some(writable(buf, n * PHYSICS_SUMMARY_DIM, "physics_summary")?),
            None => None,
        };
        let inner = &mut self.inner;
        py.detach(|| {
            inner.step_batch_pointer_into_reuse_with_summary(
                at_slice,
                es_slice,
                cm_slice,
                tm_slice,
                obs_slice,
                mask_slice,
                TokenBatchOut {
                    global: global_slice,
                    group_feats: group_slice,
                    cat_ids: cat_slice,
                    pad_mask: pad_slice,
                },
                PrivilegedBatchOut {
                    privileged: priv_slice,
                },
                summary_slice,
            )
        })
        .map_err(value_error)?;
        build_infos_zero_copy(
            py,
            inner.outcomes(),
            rewards_slice,
            dones_slice,
            full_infos,
            include_fdr_fields,
        )
    }

    #[pyo3(signature = (
        action_types, entity_slots, card_masks, target_masks,
        rewards, dones,
        global_feats, group_feats, cat_ids, pad_mask, privileged,
        play_masks, play_feats, play_count,
        disc_masks, disc_feats, disc_count,
        action_type_mask, entity_mask,
        card_active, card_min, card_max, card_allowed, card_forced,
        full_infos = false, physics_summary = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_batch_pointer_full_zero_copy<'py>(
        &mut self,
        py: Python<'py>,
        action_types: PyBuffer<u8>,
        entity_slots: PyBuffer<u8>,
        card_masks: PyBuffer<u32>,
        target_masks: PyBuffer<u32>,
        mut rewards: PyBuffer<f32>,
        mut dones: PyBuffer<u8>,
        mut global_feats: PyBuffer<f32>,
        mut group_feats: PyBuffer<f32>,
        mut cat_ids: PyBuffer<i64>,
        mut pad_mask: PyBuffer<u8>,
        mut privileged: PyBuffer<f32>,
        mut play_masks: PyBuffer<u16>,
        mut play_feats: PyBuffer<f32>,
        mut play_count: PyBuffer<i32>,
        mut disc_masks: PyBuffer<u16>,
        mut disc_feats: PyBuffer<f32>,
        mut disc_count: PyBuffer<i32>,
        mut action_type_mask: PyBuffer<u32>,
        mut entity_mask: PyBuffer<u64>,
        mut card_active: PyBuffer<u8>,
        mut card_min: PyBuffer<u8>,
        mut card_max: PyBuffer<u8>,
        mut card_allowed: PyBuffer<u32>,
        mut card_forced: PyBuffer<u32>,
        full_infos: bool,
        mut physics_summary: Option<PyBuffer<f32>>,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let n = self.inner.len();
        let tv = self.inner.token_version();
        let include_fdr_fields = self.inner.fdr_enabled();
        let c = POINTER_NUM_CARD_ENTITIES;
        let feat_row = SUBSET_MAX * SUBSET_FEAT_DIM;
        token_buffer_check(n, tv, &global_feats, &group_feats, &cat_ids, &pad_mask)?;
        priv_buffer_check(n, &privileged)?;
        if let Some(ref s) = physics_summary {
            physics_summary_buffer_check(n, s)?;
        }
        let mut spans = [
            span(&action_types)?,
            span(&entity_slots)?,
            span(&card_masks)?,
            span(&target_masks)?,
            span(&rewards)?,
            span(&dones)?,
            span(&global_feats)?,
            span(&group_feats)?,
            span(&cat_ids)?,
            span(&pad_mask)?,
            span(&privileged)?,
            span(&play_masks)?,
            span(&play_feats)?,
            span(&play_count)?,
            span(&disc_masks)?,
            span(&disc_feats)?,
            span(&disc_count)?,
            span(&action_type_mask)?,
            span(&entity_mask)?,
            span(&card_active)?,
            span(&card_min)?,
            span(&card_max)?,
            span(&card_allowed)?,
            span(&card_forced)?,
            0..0,
        ];
        if let Some(ref s) = physics_summary {
            spans[24] = span(s)?;
            disjoint(&spans[..25])?;
        } else {
            disjoint(&spans[..24])?;
        }
        let at_slice = readable(&action_types, n, "action_types")?;
        let es_slice = readable(&entity_slots, n, "entity_slots")?;
        let cm_slice = readable(&card_masks, n, "card_masks")?;
        let tm_slice = readable(&target_masks, n, "target_masks")?;
        let rewards_slice = writable(&mut rewards, n, "rewards")?;
        let dones_slice = writable(&mut dones, n, "dones")?;
        let global_slice = writable(&mut global_feats, n * tv.global_dim(), "global_feats")?;
        let group_slice = writable(&mut group_feats, n * tv.group_flat_dim(), "group_feats")?;
        let cat_slice = writable(&mut cat_ids, n * TOKEN_CAT_STRIDE, "cat_ids")?;
        let pad_slice = writable(&mut pad_mask, n * TOKEN_SEQ_LEN, "pad_mask")?;
        let priv_slice = writable(&mut privileged, n * PRIV_DIM, "privileged")?;
        let play_m_slice = writable(&mut play_masks, n * SUBSET_MAX, "play_masks")?;
        let play_f_slice = writable(&mut play_feats, n * feat_row, "play_feats")?;
        let play_c_slice = writable(&mut play_count, n, "play_count")?;
        let disc_m_slice = writable(&mut disc_masks, n * SUBSET_MAX, "disc_masks")?;
        let disc_f_slice = writable(&mut disc_feats, n * feat_row, "disc_feats")?;
        let disc_c_slice = writable(&mut disc_count, n, "disc_count")?;
        let at_mask_slice = writable(&mut action_type_mask, n, "action_type_mask")?;
        let ent_mask_slice = writable(
            &mut entity_mask,
            n * NUM_POINTER_ACTION_TYPES,
            "entity_mask",
        )?;
        let card_active_slice = writable(&mut card_active, n * c, "card_active")?;
        let card_min_slice = writable(&mut card_min, n * c, "card_min")?;
        let card_max_slice = writable(&mut card_max, n * c, "card_max")?;
        let card_allowed_slice = writable(&mut card_allowed, n * c, "card_allowed")?;
        let card_forced_slice = writable(&mut card_forced, n * c, "card_forced")?;
        let summary_slice = match physics_summary.as_mut() {
            Some(buf) => Some(writable(buf, n * PHYSICS_SUMMARY_DIM, "physics_summary")?),
            None => None,
        };
        let inner = &mut self.inner;
        py.detach(|| {
            inner.step_batch_pointer_full_into_reuse_with_summary(
                at_slice,
                es_slice,
                cm_slice,
                tm_slice,
                None,
                None,
                TokenBatchOut {
                    global: global_slice,
                    group_feats: group_slice,
                    cat_ids: cat_slice,
                    pad_mask: pad_slice,
                },
                PrivilegedBatchOut {
                    privileged: priv_slice,
                },
                play_m_slice,
                play_f_slice,
                play_c_slice,
                disc_m_slice,
                disc_f_slice,
                disc_c_slice,
                at_mask_slice,
                ent_mask_slice,
                card_active_slice,
                card_min_slice,
                card_max_slice,
                card_allowed_slice,
                card_forced_slice,
                summary_slice,
            )
        })
        .map_err(value_error)?;
        build_infos_zero_copy(
            py,
            inner.outcomes(),
            rewards_slice,
            dones_slice,
            full_infos,
            include_fdr_fields,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_combat_candidates_into(
        &mut self,
        py: Python<'_>,
        mut play_feats: PyBuffer<f32>,
        mut play_masks: PyBuffer<u32>,
        mut play_valid: PyBuffer<u8>,
        mut disc_feats: PyBuffer<f32>,
        mut disc_masks: PyBuffer<u32>,
        mut disc_valid: PyBuffer<u8>,
    ) -> PyResult<()> {
        let n = self.inner.len();
        disjoint(&[
            span(&play_feats)?,
            span(&play_masks)?,
            span(&play_valid)?,
            span(&disc_feats)?,
            span(&disc_masks)?,
            span(&disc_valid)?,
        ])?;
        let play_feats_slice = writable(
            &mut play_feats,
            n * K_PLAY * PLAY_CAND_FEAT_DIM,
            "play_feats",
        )?;
        let play_masks_slice = writable(&mut play_masks, n * K_PLAY, "play_masks")?;
        let play_valid_slice = writable(&mut play_valid, n * K_PLAY, "play_valid")?;
        let disc_feats_slice = writable(
            &mut disc_feats,
            n * K_DISC * DISC_CAND_FEAT_DIM,
            "disc_feats",
        )?;
        let disc_masks_slice = writable(&mut disc_masks, n * K_DISC, "disc_masks")?;
        let disc_valid_slice = writable(&mut disc_valid, n * K_DISC, "disc_valid")?;
        let inner = &mut self.inner;
        py.detach(|| {
            inner.write_combat_candidates_into(
                play_feats_slice,
                play_masks_slice,
                play_valid_slice,
                disc_feats_slice,
                disc_masks_slice,
                disc_valid_slice,
            )
        })
        .map_err(value_error)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_combat_subsets_into(
        &mut self,
        py: Python<'_>,
        mut play_masks: PyBuffer<u16>,
        mut play_feats: PyBuffer<f32>,
        mut play_count: PyBuffer<i32>,
        mut disc_masks: PyBuffer<u16>,
        mut disc_feats: PyBuffer<f32>,
        mut disc_count: PyBuffer<i32>,
    ) -> PyResult<()> {
        let n = self.inner.len();
        disjoint(&[
            span(&play_masks)?,
            span(&play_feats)?,
            span(&play_count)?,
            span(&disc_masks)?,
            span(&disc_feats)?,
            span(&disc_count)?,
        ])?;
        let play_masks_slice = writable(&mut play_masks, n * SUBSET_MAX, "play_masks")?;
        let play_feats_slice = writable(
            &mut play_feats,
            n * SUBSET_MAX * SUBSET_FEAT_DIM,
            "play_feats",
        )?;
        let play_count_slice = writable(&mut play_count, n, "play_count")?;
        let disc_masks_slice = writable(&mut disc_masks, n * SUBSET_MAX, "disc_masks")?;
        let disc_feats_slice = writable(
            &mut disc_feats,
            n * SUBSET_MAX * SUBSET_FEAT_DIM,
            "disc_feats",
        )?;
        let disc_count_slice = writable(&mut disc_count, n, "disc_count")?;
        let inner = &mut self.inner;
        py.detach(|| {
            inner.write_combat_subsets_into(
                play_masks_slice,
                play_feats_slice,
                play_count_slice,
                disc_masks_slice,
                disc_feats_slice,
                disc_count_slice,
            )
        })
        .map_err(value_error)
    }

    pub(super) fn card_mask_fallbacks(&self) -> u64 {
        self.inner.card_mask_fallbacks()
    }

    pub(super) fn card_mask_attempts(&self) -> u64 {
        self.inner.card_mask_attempts()
    }

    pub(super) fn fdr_stats_json(&self) -> String {
        self.inner.fdr_stats_json()
    }

    #[pyo3(signature = (actions, obs, masks, rewards, dones, full_infos = false))]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_batch_zero_copy<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyBuffer<i64>,
        mut obs: PyBuffer<f32>,
        mut masks: PyBuffer<u8>,
        mut rewards: PyBuffer<f32>,
        mut dones: PyBuffer<u8>,
        full_infos: bool,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let n = self.inner.len();
        let m = self.inner.num_macro_actions();
        let include_fdr_fields = self.inner.fdr_enabled();
        disjoint(&[span(&obs)?, span(&masks)?, span(&rewards)?, span(&dones)?])?;
        let act_usize: Vec<usize> = decode_i64_actions(&actions, n, m, "actions")?;
        let obs_slice = writable(&mut obs, n * HYBRID_OBS_DIM, "obs")?;
        let mask_slice = writable(&mut masks, n * m, "masks")?;
        let rewards_slice = writable(&mut rewards, n, "rewards")?;
        let dones_slice = writable(&mut dones, n, "dones")?;
        let inner = &mut self.inner;
        let outcomes = py
            .detach(|| inner.step_batch_into(&act_usize, obs_slice, mask_slice))
            .map_err(value_error)?;
        build_infos_zero_copy(
            py,
            &outcomes,
            rewards_slice,
            dones_slice,
            full_infos,
            include_fdr_fields,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn reset_all_tokens_into(
        &mut self,
        py: Python<'_>,
        mut obs: PyBuffer<f32>,
        mut masks: PyBuffer<u8>,
        mut global_feats: PyBuffer<f32>,
        mut group_feats: PyBuffer<f32>,
        mut cat_ids: PyBuffer<i64>,
        mut pad_mask: PyBuffer<u8>,
    ) -> PyResult<()> {
        let n = self.inner.len();
        let m = self.inner.num_macro_actions();
        let tv = self.inner.token_version();
        token_buffer_check(n, tv, &global_feats, &group_feats, &cat_ids, &pad_mask)?;
        disjoint(&[
            span(&obs)?,
            span(&masks)?,
            span(&global_feats)?,
            span(&group_feats)?,
            span(&cat_ids)?,
            span(&pad_mask)?,
        ])?;
        let obs_slice = writable(&mut obs, n * HYBRID_OBS_DIM, "obs")?;
        let mask_slice = writable(&mut masks, n * m, "masks")?;
        let global_slice = writable(&mut global_feats, n * tv.global_dim(), "global_feats")?;
        let group_slice = writable(&mut group_feats, n * tv.group_flat_dim(), "group_feats")?;
        let cat_slice = writable(&mut cat_ids, n * TOKEN_CAT_STRIDE, "cat_ids")?;
        let pad_slice = writable(&mut pad_mask, n * TOKEN_SEQ_LEN, "pad_mask")?;
        let inner = &mut self.inner;
        py.detach(|| {
            inner.reset_all_with_tokens_into(
                obs_slice,
                mask_slice,
                TokenBatchOut {
                    global: global_slice,
                    group_feats: group_slice,
                    cat_ids: cat_slice,
                    pad_mask: pad_slice,
                },
            )
        })
        .map_err(value_error)
    }

    #[pyo3(signature = (actions, obs, masks, global_feats, group_feats, cat_ids, pad_mask, full_infos = false))]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_batch_tokens_into<'py>(
        &mut self,
        py: Python<'py>,
        actions: Vec<i64>,
        mut obs: PyBuffer<f32>,
        mut masks: PyBuffer<u8>,
        mut global_feats: PyBuffer<f32>,
        mut group_feats: PyBuffer<f32>,
        mut cat_ids: PyBuffer<i64>,
        mut pad_mask: PyBuffer<u8>,
        full_infos: bool,
    ) -> PyResult<StepInfos<'py>> {
        let n = self.inner.len();
        let m = self.inner.num_macro_actions();
        let tv = self.inner.token_version();
        let include_fdr_fields = self.inner.fdr_enabled();
        let actions = decode_action_slice_i64(&actions, m, "actions")?;
        token_buffer_check(n, tv, &global_feats, &group_feats, &cat_ids, &pad_mask)?;
        disjoint(&[
            span(&obs)?,
            span(&masks)?,
            span(&global_feats)?,
            span(&group_feats)?,
            span(&cat_ids)?,
            span(&pad_mask)?,
        ])?;
        let obs_slice = writable(&mut obs, n * HYBRID_OBS_DIM, "obs")?;
        let mask_slice = writable(&mut masks, n * m, "masks")?;
        let global_slice = writable(&mut global_feats, n * tv.global_dim(), "global_feats")?;
        let group_slice = writable(&mut group_feats, n * tv.group_flat_dim(), "group_feats")?;
        let cat_slice = writable(&mut cat_ids, n * TOKEN_CAT_STRIDE, "cat_ids")?;
        let pad_slice = writable(&mut pad_mask, n * TOKEN_SEQ_LEN, "pad_mask")?;
        let inner = &mut self.inner;
        let outcomes = py
            .detach(|| {
                inner.step_batch_with_tokens_into(
                    &actions,
                    obs_slice,
                    mask_slice,
                    TokenBatchOut {
                        global: global_slice,
                        group_feats: group_slice,
                        cat_ids: cat_slice,
                        pad_mask: pad_slice,
                    },
                )
            })
            .map_err(value_error)?;
        build_infos(py, outcomes, full_infos, include_fdr_fields)
    }

    #[pyo3(signature = (
        actions, obs, masks, rewards, dones,
        global_feats, group_feats, cat_ids, pad_mask,
        full_infos = false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_batch_zero_copy_tokens<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyBuffer<i64>,
        mut obs: PyBuffer<f32>,
        mut masks: PyBuffer<u8>,
        mut rewards: PyBuffer<f32>,
        mut dones: PyBuffer<u8>,
        mut global_feats: PyBuffer<f32>,
        mut group_feats: PyBuffer<f32>,
        mut cat_ids: PyBuffer<i64>,
        mut pad_mask: PyBuffer<u8>,
        full_infos: bool,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let n = self.inner.len();
        let m = self.inner.num_macro_actions();
        let tv = self.inner.token_version();
        let include_fdr_fields = self.inner.fdr_enabled();
        token_buffer_check(n, tv, &global_feats, &group_feats, &cat_ids, &pad_mask)?;
        disjoint(&[
            span(&obs)?,
            span(&masks)?,
            span(&rewards)?,
            span(&dones)?,
            span(&global_feats)?,
            span(&group_feats)?,
            span(&cat_ids)?,
            span(&pad_mask)?,
        ])?;
        let act_usize: Vec<usize> = decode_i64_actions(&actions, n, m, "actions")?;
        let obs_slice = writable(&mut obs, n * HYBRID_OBS_DIM, "obs")?;
        let mask_slice = writable(&mut masks, n * m, "masks")?;
        let rewards_slice = writable(&mut rewards, n, "rewards")?;
        let dones_slice = writable(&mut dones, n, "dones")?;
        let global_slice = writable(&mut global_feats, n * tv.global_dim(), "global_feats")?;
        let group_slice = writable(&mut group_feats, n * tv.group_flat_dim(), "group_feats")?;
        let cat_slice = writable(&mut cat_ids, n * TOKEN_CAT_STRIDE, "cat_ids")?;
        let pad_slice = writable(&mut pad_mask, n * TOKEN_SEQ_LEN, "pad_mask")?;
        let inner = &mut self.inner;
        let outcomes = py
            .detach(|| {
                inner.step_batch_with_tokens_into(
                    &act_usize,
                    obs_slice,
                    mask_slice,
                    TokenBatchOut {
                        global: global_slice,
                        group_feats: group_slice,
                        cat_ids: cat_slice,
                        pad_mask: pad_slice,
                    },
                )
            })
            .map_err(value_error)?;
        build_infos_zero_copy(
            py,
            &outcomes,
            rewards_slice,
            dones_slice,
            full_infos,
            include_fdr_fields,
        )
    }

    #[pyo3(signature = (
        actions, card_masks, obs, masks, rewards, dones,
        global_feats, group_feats, cat_ids, pad_mask,
        full_infos = false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_batch_zero_copy_tokens_with_cards<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyBuffer<i64>,
        card_masks: PyBuffer<u32>,
        mut obs: PyBuffer<f32>,
        mut masks: PyBuffer<u8>,
        mut rewards: PyBuffer<f32>,
        mut dones: PyBuffer<u8>,
        mut global_feats: PyBuffer<f32>,
        mut group_feats: PyBuffer<f32>,
        mut cat_ids: PyBuffer<i64>,
        mut pad_mask: PyBuffer<u8>,
        full_infos: bool,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let n = self.inner.len();
        let m = self.inner.num_macro_actions();
        let tv = self.inner.token_version();
        let include_fdr_fields = self.inner.fdr_enabled();
        token_buffer_check(n, tv, &global_feats, &group_feats, &cat_ids, &pad_mask)?;
        disjoint(&[
            span(&obs)?,
            span(&masks)?,
            span(&rewards)?,
            span(&dones)?,
            span(&global_feats)?,
            span(&group_feats)?,
            span(&cat_ids)?,
            span(&pad_mask)?,
        ])?;
        let act_usize: Vec<usize> = decode_i64_actions(&actions, n, m, "actions")?;
        let card_vec: Vec<u32> = readable(&card_masks, n, "card_masks")?.to_vec();
        let obs_slice = writable(&mut obs, n * HYBRID_OBS_DIM, "obs")?;
        let mask_slice = writable(&mut masks, n * m, "masks")?;
        let rewards_slice = writable(&mut rewards, n, "rewards")?;
        let dones_slice = writable(&mut dones, n, "dones")?;
        let global_slice = writable(&mut global_feats, n * tv.global_dim(), "global_feats")?;
        let group_slice = writable(&mut group_feats, n * tv.group_flat_dim(), "group_feats")?;
        let cat_slice = writable(&mut cat_ids, n * TOKEN_CAT_STRIDE, "cat_ids")?;
        let pad_slice = writable(&mut pad_mask, n * TOKEN_SEQ_LEN, "pad_mask")?;
        let inner = &mut self.inner;
        let outcomes = py
            .detach(|| {
                inner.step_batch_with_cards_and_tokens_into(
                    &act_usize,
                    &card_vec,
                    obs_slice,
                    mask_slice,
                    TokenBatchOut {
                        global: global_slice,
                        group_feats: group_slice,
                        cat_ids: cat_slice,
                        pad_mask: pad_slice,
                    },
                )
            })
            .map_err(value_error)?;
        build_infos_zero_copy(
            py,
            &outcomes,
            rewards_slice,
            dones_slice,
            full_infos,
            include_fdr_fields,
        )
    }

    #[pyo3(signature = (
        actions, card_masks, obs, masks, rewards, dones,
        global_feats, group_feats, cat_ids, pad_mask, privileged,
        full_infos = false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_batch_zero_copy_tokens_priv_with_cards<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyBuffer<i64>,
        card_masks: PyBuffer<u32>,
        mut obs: PyBuffer<f32>,
        mut masks: PyBuffer<u8>,
        mut rewards: PyBuffer<f32>,
        mut dones: PyBuffer<u8>,
        mut global_feats: PyBuffer<f32>,
        mut group_feats: PyBuffer<f32>,
        mut cat_ids: PyBuffer<i64>,
        mut pad_mask: PyBuffer<u8>,
        mut privileged: PyBuffer<f32>,
        full_infos: bool,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let n = self.inner.len();
        let m = self.inner.num_macro_actions();
        let tv = self.inner.token_version();
        let include_fdr_fields = self.inner.fdr_enabled();
        token_buffer_check(n, tv, &global_feats, &group_feats, &cat_ids, &pad_mask)?;
        priv_buffer_check(n, &privileged)?;
        disjoint(&[
            span(&obs)?,
            span(&masks)?,
            span(&rewards)?,
            span(&dones)?,
            span(&global_feats)?,
            span(&group_feats)?,
            span(&cat_ids)?,
            span(&pad_mask)?,
            span(&privileged)?,
        ])?;
        let act_usize: Vec<usize> = decode_i64_actions(&actions, n, m, "actions")?;
        let card_vec: Vec<u32> = readable(&card_masks, n, "card_masks")?.to_vec();
        let obs_slice = writable(&mut obs, n * HYBRID_OBS_DIM, "obs")?;
        let mask_slice = writable(&mut masks, n * m, "masks")?;
        let rewards_slice = writable(&mut rewards, n, "rewards")?;
        let dones_slice = writable(&mut dones, n, "dones")?;
        let global_slice = writable(&mut global_feats, n * tv.global_dim(), "global_feats")?;
        let group_slice = writable(&mut group_feats, n * tv.group_flat_dim(), "group_feats")?;
        let cat_slice = writable(&mut cat_ids, n * TOKEN_CAT_STRIDE, "cat_ids")?;
        let pad_slice = writable(&mut pad_mask, n * TOKEN_SEQ_LEN, "pad_mask")?;
        let priv_slice = writable(&mut privileged, n * PRIV_DIM, "privileged")?;
        let inner = &mut self.inner;
        let outcomes = py
            .detach(|| {
                inner.step_batch_with_cards_and_tokens_and_priv_into(
                    &act_usize,
                    &card_vec,
                    obs_slice,
                    mask_slice,
                    TokenBatchOut {
                        global: global_slice,
                        group_feats: group_slice,
                        cat_ids: cat_slice,
                        pad_mask: pad_slice,
                    },
                    PrivilegedBatchOut {
                        privileged: priv_slice,
                    },
                )
            })
            .map_err(value_error)?;
        build_infos_zero_copy(
            py,
            &outcomes,
            rewards_slice,
            dones_slice,
            full_infos,
            include_fdr_fields,
        )
    }

    #[pyo3(signature = (
        obs, masks, global_feats, group_feats, cat_ids, pad_mask, privileged,
        physics_summary = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn reset_all_priv_into(
        &mut self,
        py: Python<'_>,
        mut obs: PyBuffer<f32>,
        mut masks: PyBuffer<u8>,
        mut global_feats: PyBuffer<f32>,
        mut group_feats: PyBuffer<f32>,
        mut cat_ids: PyBuffer<i64>,
        mut pad_mask: PyBuffer<u8>,
        mut privileged: PyBuffer<f32>,
        mut physics_summary: Option<PyBuffer<f32>>,
    ) -> PyResult<()> {
        let n = self.inner.len();
        let m = self.inner.num_macro_actions();
        let tv = self.inner.token_version();
        token_buffer_check(n, tv, &global_feats, &group_feats, &cat_ids, &pad_mask)?;
        priv_buffer_check(n, &privileged)?;
        if let Some(ref s) = physics_summary {
            physics_summary_buffer_check(n, s)?;
        }
        let mut spans = vec![
            span(&obs)?,
            span(&masks)?,
            span(&global_feats)?,
            span(&group_feats)?,
            span(&cat_ids)?,
            span(&pad_mask)?,
            span(&privileged)?,
        ];
        if let Some(ref s) = physics_summary {
            spans.push(span(s)?);
        }
        disjoint(&spans)?;
        let obs_slice = writable(&mut obs, n * HYBRID_OBS_DIM, "obs")?;
        let mask_slice = writable(&mut masks, n * m, "masks")?;
        let global_slice = writable(&mut global_feats, n * tv.global_dim(), "global_feats")?;
        let group_slice = writable(&mut group_feats, n * tv.group_flat_dim(), "group_feats")?;
        let cat_slice = writable(&mut cat_ids, n * TOKEN_CAT_STRIDE, "cat_ids")?;
        let pad_slice = writable(&mut pad_mask, n * TOKEN_SEQ_LEN, "pad_mask")?;
        let priv_slice = writable(&mut privileged, n * PRIV_DIM, "privileged")?;
        let summary_slice = match physics_summary.as_mut() {
            Some(buf) => Some(writable(buf, n * PHYSICS_SUMMARY_DIM, "physics_summary")?),
            None => None,
        };
        let inner = &mut self.inner;
        py.detach(|| {
            inner.reset_all_with_tokens_and_priv_and_summary_into(
                obs_slice,
                mask_slice,
                TokenBatchOut {
                    global: global_slice,
                    group_feats: group_slice,
                    cat_ids: cat_slice,
                    pad_mask: pad_slice,
                },
                PrivilegedBatchOut {
                    privileged: priv_slice,
                },
                summary_slice,
            )
        })
        .map_err(value_error)
    }

    #[pyo3(signature = (
        actions, obs, masks, rewards, dones,
        global_feats, group_feats, cat_ids, pad_mask, privileged,
        full_infos = false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_batch_priv_into<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyBuffer<i64>,
        mut obs: PyBuffer<f32>,
        mut masks: PyBuffer<u8>,
        mut rewards: PyBuffer<f32>,
        mut dones: PyBuffer<u8>,
        mut global_feats: PyBuffer<f32>,
        mut group_feats: PyBuffer<f32>,
        mut cat_ids: PyBuffer<i64>,
        mut pad_mask: PyBuffer<u8>,
        mut privileged: PyBuffer<f32>,
        full_infos: bool,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let n = self.inner.len();
        let m = self.inner.num_macro_actions();
        let tv = self.inner.token_version();
        let include_fdr_fields = self.inner.fdr_enabled();
        token_buffer_check(n, tv, &global_feats, &group_feats, &cat_ids, &pad_mask)?;
        priv_buffer_check(n, &privileged)?;
        disjoint(&[
            span(&obs)?,
            span(&masks)?,
            span(&rewards)?,
            span(&dones)?,
            span(&global_feats)?,
            span(&group_feats)?,
            span(&cat_ids)?,
            span(&pad_mask)?,
            span(&privileged)?,
        ])?;
        let act_usize: Vec<usize> = decode_i64_actions(&actions, n, m, "actions")?;
        let obs_slice = writable(&mut obs, n * HYBRID_OBS_DIM, "obs")?;
        let mask_slice = writable(&mut masks, n * m, "masks")?;
        let rewards_slice = writable(&mut rewards, n, "rewards")?;
        let dones_slice = writable(&mut dones, n, "dones")?;
        let global_slice = writable(&mut global_feats, n * tv.global_dim(), "global_feats")?;
        let group_slice = writable(&mut group_feats, n * tv.group_flat_dim(), "group_feats")?;
        let cat_slice = writable(&mut cat_ids, n * TOKEN_CAT_STRIDE, "cat_ids")?;
        let pad_slice = writable(&mut pad_mask, n * TOKEN_SEQ_LEN, "pad_mask")?;
        let priv_slice = writable(&mut privileged, n * PRIV_DIM, "privileged")?;
        let inner = &mut self.inner;
        let outcomes = py
            .detach(|| {
                inner.step_batch_with_tokens_and_priv_into(
                    &act_usize,
                    obs_slice,
                    mask_slice,
                    TokenBatchOut {
                        global: global_slice,
                        group_feats: group_slice,
                        cat_ids: cat_slice,
                        pad_mask: pad_slice,
                    },
                    PrivilegedBatchOut {
                        privileged: priv_slice,
                    },
                )
            })
            .map_err(value_error)?;
        build_infos_zero_copy(
            py,
            &outcomes,
            rewards_slice,
            dones_slice,
            full_infos,
            include_fdr_fields,
        )
    }

    pub(super) fn token_truncation_totals(&self) -> [u64; TOKEN_GROUPS] {
        self.inner.token_truncation_totals()
    }

    pub(super) fn steering_metrics_json(&self) -> String {
        self.inner.steering_metrics_json()
    }

    /// Training-infrastructure hook for PLR: enqueue an explicit `(seed, stake[, deck])`
    /// for the next auto-reset of `env_idx`. No game/strategy logic.
    #[pyo3(signature = (env_idx, seed, stake, deck = None))]
    pub(super) fn push_reset_seed(
        &mut self,
        env_idx: usize,
        seed: String,
        stake: u8,
        deck: Option<String>,
    ) -> PyResult<usize> {
        let deck_id = match deck.as_deref() {
            Some(key) => Some(parse_deck_back(key).map_err(value_error)?),
            None => None,
        };
        self.inner
            .push_reset_seed_with_deck(env_idx, seed, stake, deck_id)
            .map_err(value_error)
    }

    /// Training-infrastructure PLR hook: set FDR snapshot priority metadata (optionally
    /// scoped to one deck key). Returns the number of existing snapshots updated.
    #[pyo3(signature = (priority, deck = None))]
    pub(super) fn set_fdr_priority(
        &mut self,
        priority: f64,
        deck: Option<String>,
    ) -> PyResult<usize> {
        let deck_id = match deck.as_deref() {
            Some(key) => Some(parse_deck_back(key).map_err(value_error)?),
            None => None,
        };
        self.inner
            .set_fdr_priority(priority, deck_id)
            .map_err(value_error)
    }

    pub(super) fn pending_reset_counts(&self) -> Vec<usize> {
        self.inner.pending_reset_counts()
    }

    pub(super) fn reset_all<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyByteArray>, Bound<'py, PyByteArray>)> {
        let inner = &mut self.inner;
        let (obs_vec, mask_vec) = py.detach(|| inner.reset_all_vecs()).map_err(value_error)?;
        let obs_arr = f32_slice_to_pybytes(py, &obs_vec)?;
        let mask_arr = PyByteArray::new_with(py, mask_vec.len(), |buf| {
            buf.copy_from_slice(&mask_vec);
            Ok(())
        })?;
        Ok((obs_arr, mask_arr))
    }

    #[allow(clippy::type_complexity)]
    pub(super) fn step_batch<'py>(
        &mut self,
        py: Python<'py>,
        actions: Vec<i64>,
    ) -> PyResult<(
        Bound<'py, PyByteArray>,
        Bound<'py, PyByteArray>,
        Vec<f32>,
        Vec<bool>,
        Vec<Bound<'py, PyDict>>,
    )> {
        let include_fdr_fields = self.inner.fdr_enabled();
        let limit = self.inner.num_macro_actions();
        let actions = decode_action_slice_i64(&actions, limit, "actions")?;
        let inner = &mut self.inner;
        let (obs_vec, mask_vec, outcomes) = py
            .detach(|| inner.step_batch_vecs(&actions))
            .map_err(value_error)?;
        let obs_arr = f32_slice_to_pybytes(py, &obs_vec)?;
        let mask_arr = PyByteArray::new_with(py, mask_vec.len(), |buf| {
            buf.copy_from_slice(&mask_vec);
            Ok(())
        })?;
        let (rewards, dones, infos) = build_infos(py, outcomes, true, include_fdr_fields)?;
        Ok((obs_arr, mask_arr, rewards, dones, infos))
    }
}
