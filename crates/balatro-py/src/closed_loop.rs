//! PyO3 binding for the public-state-only closed-loop rollout batcher.

use super::*;

use balatro_infer::closed_loop::{ClosedLoopMode, ClosedLoopRollout};

#[pyclass(name = "NativeClosedLoopRollout", module = "balatro_fsd._native")]
pub(super) struct NativeClosedLoopRollout {
    pub(super) inner: ClosedLoopRollout,
}

#[pymethods]
impl NativeClosedLoopRollout {
    #[getter]
    pub(super) fn world_count(&self) -> usize {
        self.inner.world_count()
    }

    #[getter]
    pub(super) fn max_candidates(&self) -> usize {
        self.inner.max_candidates()
    }

    #[getter]
    pub(super) fn worlds_per_candidate(&self) -> usize {
        self.inner.worlds_per_candidate()
    }

    #[getter]
    pub(super) fn row_count(&self) -> usize {
        self.inner.n_rows()
    }

    #[getter]
    pub(super) fn guard_overrides(&self) -> usize {
        self.inner.guard_override_count()
    }

    /// Per-world `(status, blinds_cleared, final_score_ratio)` outcomes.
    pub(super) fn world_outcomes(&self) -> Vec<(u8, u32, f32)> {
        self.inner.world_outcomes()
    }

    #[pyo3(signature = (
        status, global_feats, group_feats, cat_ids, pad_mask, physics_summary,
        action_type_mask, entity_mask, card_active, card_min, card_max,
        card_allowed, card_forced, play_masks, play_feats, play_counts,
        disc_masks, disc_feats, disc_counts
    ))]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn write_obs(
        &self,
        py: Python<'_>,
        mut status: PyBuffer<u8>,
        mut global_feats: PyBuffer<f32>,
        mut group_feats: PyBuffer<f32>,
        mut cat_ids: PyBuffer<i64>,
        mut pad_mask: PyBuffer<u8>,
        mut physics_summary: PyBuffer<f32>,
        mut action_type_mask: PyBuffer<u32>,
        mut entity_mask: PyBuffer<u64>,
        mut card_active: PyBuffer<u8>,
        mut card_min: PyBuffer<u8>,
        mut card_max: PyBuffer<u8>,
        mut card_allowed: PyBuffer<u32>,
        mut card_forced: PyBuffer<u32>,
        mut play_masks: PyBuffer<u16>,
        mut play_feats: PyBuffer<f32>,
        mut play_counts: PyBuffer<i32>,
        mut disc_masks: PyBuffer<u16>,
        mut disc_feats: PyBuffer<f32>,
        mut disc_counts: PyBuffer<i32>,
    ) -> PyResult<usize> {
        // B4-01: validate all 19 output buffer spans and prove pairwise disjointness
        // before constructing any mutable Rust slice (aliasing UB fix).
        let spans = [
            span(&status)?,
            span(&global_feats)?,
            span(&group_feats)?,
            span(&cat_ids)?,
            span(&pad_mask)?,
            span(&physics_summary)?,
            span(&action_type_mask)?,
            span(&entity_mask)?,
            span(&card_active)?,
            span(&card_min)?,
            span(&card_max)?,
            span(&card_allowed)?,
            span(&card_forced)?,
            span(&play_masks)?,
            span(&play_feats)?,
            span(&play_counts)?,
            span(&disc_masks)?,
            span(&disc_feats)?,
            span(&disc_counts)?,
        ];
        disjoint(&spans)?;
        let s_len = status.item_count();
        let status_slice = writable(&mut status, s_len, "status")?;
        let g_len = global_feats.item_count();
        let g_slice = writable(&mut global_feats, g_len, "global_feats")?;
        let grp_len = group_feats.item_count();
        let grp_slice = writable(&mut group_feats, grp_len, "group_feats")?;
        let cat_len = cat_ids.item_count();
        let cat_slice = writable(&mut cat_ids, cat_len, "cat_ids")?;
        let pad_len = pad_mask.item_count();
        let pad_slice = writable(&mut pad_mask, pad_len, "pad_mask")?;
        let ps_len = physics_summary.item_count();
        let ps_slice = writable(&mut physics_summary, ps_len, "physics_summary")?;
        let atm_len = action_type_mask.item_count();
        let atm_slice = writable(&mut action_type_mask, atm_len, "action_type_mask")?;
        let em_len = entity_mask.item_count();
        let em_slice = writable(&mut entity_mask, em_len, "entity_mask")?;
        let ca_len = card_active.item_count();
        let ca_slice = writable(&mut card_active, ca_len, "card_active")?;
        let cmin_len = card_min.item_count();
        let cmin_slice = writable(&mut card_min, cmin_len, "card_min")?;
        let cmax_len = card_max.item_count();
        let cmax_slice = writable(&mut card_max, cmax_len, "card_max")?;
        let call_len = card_allowed.item_count();
        let call_slice = writable(&mut card_allowed, call_len, "card_allowed")?;
        let cfor_len = card_forced.item_count();
        let cfor_slice = writable(&mut card_forced, cfor_len, "card_forced")?;
        let pm_len = play_masks.item_count();
        let pm_slice = writable(&mut play_masks, pm_len, "play_masks")?;
        let pf_len = play_feats.item_count();
        let pf_slice = writable(&mut play_feats, pf_len, "play_feats")?;
        let pc_len = play_counts.item_count();
        let pc_slice = writable(&mut play_counts, pc_len, "play_counts")?;
        let dm_len = disc_masks.item_count();
        let dm_slice = writable(&mut disc_masks, dm_len, "disc_masks")?;
        let df_len = disc_feats.item_count();
        let df_slice = writable(&mut disc_feats, df_len, "disc_feats")?;
        let dc_len = disc_counts.item_count();
        let dc_slice = writable(&mut disc_counts, dc_len, "disc_counts")?;
        let inner = &self.inner;
        py.detach(|| {
            inner
                .write_obs(
                    status_slice,
                    g_slice,
                    grp_slice,
                    cat_slice,
                    pad_slice,
                    ps_slice,
                    atm_slice,
                    em_slice,
                    ca_slice,
                    cmin_slice,
                    cmax_slice,
                    call_slice,
                    cfor_slice,
                    pm_slice,
                    pf_slice,
                    pc_slice,
                    dm_slice,
                    df_slice,
                    dc_slice,
                )
                .map_err(value_error)
        })
    }

    pub(super) fn step_pointer(
        &mut self,
        py: Python<'_>,
        action_types: PyBuffer<u8>,
        entity_slots: PyBuffer<u8>,
        card_masks: PyBuffer<u32>,
        target_masks: PyBuffer<u32>,
    ) -> PyResult<usize> {
        let n = self.inner.world_count();
        // Validate spans and copy the small per-world action vectors before detaching so the
        // long multi-world solver loop never reads caller-owned buffer memory without the GIL.
        let at = readable(&action_types, n, "action_types")?.to_vec();
        let es = readable(&entity_slots, n, "entity_slots")?.to_vec();
        let cm = readable(&card_masks, n, "card_masks")?.to_vec();
        let tm = readable(&target_masks, n, "target_masks")?.to_vec();
        let inner = &mut self.inner;
        py.detach(|| inner.step_pointer(&at, &es, &cm, &tm))
            .map_err(value_error)
    }

    pub(super) fn abort_running(&mut self) {
        self.inner.abort_running();
    }
}

pub(super) fn parse_closed_loop_mode(mode: &str) -> PyResult<ClosedLoopMode> {
    ClosedLoopMode::parse(mode).ok_or_else(|| {
        value_error(format!(
            "unknown closed-loop mode: {mode} (expected 'combat', 'shop', 'pack', 'blind', 'combat_multi', 'combat_multi:1..8', 'macro_antes', or 'macro_antes:1..3')"
        ))
    })
}
