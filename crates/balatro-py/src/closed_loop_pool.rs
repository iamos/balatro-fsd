//! PyO3 zero-copy bindings for the fixed-capacity closed-loop rollout pool.

use super::*;

use std::mem::size_of;

use balatro_core::physics_summary::PHYSICS_SUMMARY_DIM;
use balatro_core::token_encoder::{ENTITY_SLOTS, NUM_CAT_FIELDS, TOKEN_SEQ_LEN, TokenVersion};
use balatro_infer::closed_loop_pool::{
    ActionRows, ClosedLoopPool, ClosedLoopTaskSpec, PoolConfig, SlotObsRowMut, StepReport,
};
use balatro_solver::{SUBSET_FEAT_DIM, SUBSET_MAX};
use numpy::{Element, PyReadonlyArray1, PyReadwriteArray1, PyReadwriteArray2, PyReadwriteArray3};
use pyo3::PyRefMut;

#[pyclass(name = "NativeClosedLoopTask", module = "balatro_fsd._native")]
pub(super) struct NativeClosedLoopTask {
    pub(super) inner: Option<ClosedLoopTaskSpec>,
}

#[pymethods]
impl NativeClosedLoopTask {
    #[getter]
    fn consumed(&self) -> bool {
        self.inner.is_none()
    }
}

#[pyclass(name = "NativePoolStepReport", module = "balatro_fsd._native")]
pub(super) struct NativePoolStepReport {
    #[pyo3(get)]
    pub(super) completed: Vec<(u64, u8, u16, u8, f32, f32, u8)>,
    #[pyo3(get)]
    pub(super) stale_actions: usize,
    #[pyo3(get)]
    pub(super) guard_overrides: usize,
    #[pyo3(get)]
    pub(super) initialized: usize,
    #[pyo3(get)]
    pub(super) active_slots: usize,
}

impl From<StepReport> for NativePoolStepReport {
    fn from(report: StepReport) -> Self {
        Self {
            completed: report
                .completed
                .into_iter()
                .map(|c| {
                    (
                        c.task_id,
                        c.candidate_idx,
                        c.rollout_k,
                        c.status,
                        c.score,
                        c.final_score_ratio,
                        u8::from(c.single_blind_cleared),
                    )
                })
                .collect(),
            stale_actions: report.stale_actions,
            guard_overrides: report.guard_overrides,
            initialized: report.initialized,
            active_slots: report.active_slots,
        }
    }
}

#[pyclass(name = "NativeClosedLoopPool", module = "balatro_fsd._native")]
pub(super) struct NativeClosedLoopPool {
    pub(super) inner: ClosedLoopPool,
}

fn check_shape<T: Element, D: numpy::ndarray::Dimension>(
    arr: &numpy::PyReadonlyArray<'_, T, D>,
    expected: &[usize],
    name: &str,
) -> PyResult<()> {
    let view = arr.as_array();
    let shape = view.shape();
    if shape != expected {
        return Err(value_error(format!(
            "{name}: expected shape {expected:?}, got {shape:?}"
        )));
    }
    Ok(())
}

fn span_of<T: Element, D: numpy::ndarray::Dimension>(
    arr: &numpy::PyReadonlyArray<'_, T, D>,
) -> (usize, usize) {
    let view = arr.as_array();
    (
        view.as_ptr() as usize,
        view.len().saturating_mul(size_of::<T>()),
    )
}

fn check_disjoint(spans: &[(&str, usize, usize)]) -> PyResult<()> {
    for (i, (name_a, start_a, len_a)) in spans.iter().enumerate() {
        if *len_a == 0 {
            continue;
        }
        let end_a = start_a.saturating_add(*len_a);
        for (name_b, start_b, len_b) in spans.iter().skip(i + 1) {
            if *len_b == 0 {
                continue;
            }
            let end_b = start_b.saturating_add(*len_b);
            if *start_a < end_b && *start_b < end_a {
                return Err(value_error(format!(
                    "pool buffers must not overlap: {name_a} and {name_b}"
                )));
            }
        }
    }
    Ok(())
}

fn version_dims(version: TokenVersion) -> (usize, usize, usize, usize) {
    (
        version.global_dim(),
        version.group_flat_dim(),
        ENTITY_SLOTS * NUM_CAT_FIELDS,
        TOKEN_SEQ_LEN,
    )
}

fn take_chunk<'a, T>(
    it: &mut std::slice::ChunksExactMut<'a, T>,
    name: &str,
    n: usize,
) -> PyResult<&'a mut [T]> {
    it.next()
        .ok_or_else(|| value_error(format!("{name}: not enough rows for capacity {n}")))
}

#[allow(clippy::too_many_arguments, clippy::chunks_exact_to_as_chunks)]
fn split_rows<'a>(
    n: usize,
    version: TokenVersion,
    slot_state: &'a mut [u8],
    slot_gen: &'a mut [u32],
    global: &'a mut [f32],
    group: &'a mut [f32],
    cat: &'a mut [i64],
    pad: &'a mut [u8],
    physics: &'a mut [f32],
    at_mask: &'a mut [u8],
    entity_mask: &'a mut [u8],
    card_active: &'a mut [i64],
    card_min: &'a mut [i64],
    card_max: &'a mut [i64],
    card_allowed: &'a mut [i64],
    card_forced: &'a mut [i64],
    play_masks: &'a mut [i64],
    play_feats: &'a mut [f32],
    play_counts: &'a mut [i64],
    disc_masks: &'a mut [i64],
    disc_feats: &'a mut [f32],
    disc_counts: &'a mut [i64],
) -> PyResult<Vec<SlotObsRowMut<'a>>> {
    let (g_dim, grp_dim, cat_stride, seq_len) = version_dims(version);
    let n_card = balatro_core::pointer::POINTER_NUM_CARD_ENTITIES;
    let n_at = balatro_core::pointer::NUM_POINTER_ACTION_TYPES;
    let entity_len = n_at * balatro_core::pointer::POINTER_ENTITY_SEQ_LEN;
    let feat_len = SUBSET_MAX * SUBSET_FEAT_DIM;
    let mut slot_state = slot_state.chunks_exact_mut(1);
    let mut slot_gen = slot_gen.chunks_exact_mut(1);
    let mut global = global.chunks_exact_mut(g_dim);
    let mut group = group.chunks_exact_mut(grp_dim);
    let mut cat = cat.chunks_exact_mut(cat_stride);
    let mut pad = pad.chunks_exact_mut(seq_len);
    let mut physics = physics.chunks_exact_mut(PHYSICS_SUMMARY_DIM);
    let mut at_mask = at_mask.chunks_exact_mut(n_at);
    let mut entity_mask = entity_mask.chunks_exact_mut(entity_len);
    let mut card_active = card_active.chunks_exact_mut(n_card);
    let mut card_min = card_min.chunks_exact_mut(n_card);
    let mut card_max = card_max.chunks_exact_mut(n_card);
    let mut card_allowed = card_allowed.chunks_exact_mut(n_card);
    let mut card_forced = card_forced.chunks_exact_mut(n_card);
    let mut play_masks = play_masks.chunks_exact_mut(SUBSET_MAX);
    let mut play_feats = play_feats.chunks_exact_mut(feat_len);
    let mut play_counts = play_counts.chunks_exact_mut(1);
    let mut disc_masks = disc_masks.chunks_exact_mut(SUBSET_MAX);
    let mut disc_feats = disc_feats.chunks_exact_mut(feat_len);
    let mut disc_counts = disc_counts.chunks_exact_mut(1);
    let mut rows = Vec::with_capacity(n);
    for _ in 0..n {
        rows.push(SlotObsRowMut {
            slot_state: take_chunk(&mut slot_state, "slot_state", n)?,
            slot_gen: take_chunk(&mut slot_gen, "slot_gen", n)?,
            global: take_chunk(&mut global, "global", n)?,
            group: take_chunk(&mut group, "group", n)?,
            cat: take_chunk(&mut cat, "cat", n)?,
            pad: take_chunk(&mut pad, "pad", n)?,
            physics: take_chunk(&mut physics, "physics", n)?,
            at_mask: take_chunk(&mut at_mask, "at_mask", n)?,
            entity_mask: take_chunk(&mut entity_mask, "entity_mask", n)?,
            card_active: take_chunk(&mut card_active, "card_active", n)?,
            card_min: take_chunk(&mut card_min, "card_min", n)?,
            card_max: take_chunk(&mut card_max, "card_max", n)?,
            card_allowed: take_chunk(&mut card_allowed, "card_allowed", n)?,
            card_forced: take_chunk(&mut card_forced, "card_forced", n)?,
            play_masks: take_chunk(&mut play_masks, "play_masks", n)?,
            play_feats: take_chunk(&mut play_feats, "play_feats", n)?,
            play_counts: take_chunk(&mut play_counts, "play_counts", n)?,
            disc_masks: take_chunk(&mut disc_masks, "disc_masks", n)?,
            disc_feats: take_chunk(&mut disc_feats, "disc_feats", n)?,
            disc_counts: take_chunk(&mut disc_counts, "disc_counts", n)?,
        });
    }
    Ok(rows)
}

impl NativeClosedLoopPool {
    #[allow(clippy::too_many_arguments)]
    fn obs_spans<'a>(
        n: usize,
        slot_state: &PyReadwriteArray1<'a, u8>,
        slot_gen: &PyReadwriteArray1<'a, u32>,
        global: &PyReadwriteArray2<'a, f32>,
        group: &PyReadwriteArray2<'a, f32>,
        cat: &PyReadwriteArray3<'a, i64>,
        pad: &PyReadwriteArray2<'a, u8>,
        physics: &PyReadwriteArray2<'a, f32>,
        at_mask: &PyReadwriteArray2<'a, u8>,
        entity_mask: &PyReadwriteArray3<'a, u8>,
        card_active: &PyReadwriteArray2<'a, i64>,
        card_min: &PyReadwriteArray2<'a, i64>,
        card_max: &PyReadwriteArray2<'a, i64>,
        card_allowed: &PyReadwriteArray2<'a, i64>,
        card_forced: &PyReadwriteArray2<'a, i64>,
        play_masks: &PyReadwriteArray2<'a, i64>,
        play_feats: &PyReadwriteArray3<'a, f32>,
        play_counts: &PyReadwriteArray1<'a, i64>,
        disc_masks: &PyReadwriteArray2<'a, i64>,
        disc_feats: &PyReadwriteArray3<'a, f32>,
        disc_counts: &PyReadwriteArray1<'a, i64>,
    ) -> PyResult<Vec<(&'static str, usize, usize)>> {
        let _ = n;
        Ok(vec![
            ("slot_state", span_of(slot_state).0, span_of(slot_state).1),
            ("slot_gen", span_of(slot_gen).0, span_of(slot_gen).1),
            ("global", span_of(global).0, span_of(global).1),
            ("group", span_of(group).0, span_of(group).1),
            ("cat", span_of(cat).0, span_of(cat).1),
            ("pad", span_of(pad).0, span_of(pad).1),
            ("physics", span_of(physics).0, span_of(physics).1),
            ("at_mask", span_of(at_mask).0, span_of(at_mask).1),
            (
                "entity_mask",
                span_of(entity_mask).0,
                span_of(entity_mask).1,
            ),
            (
                "card_active",
                span_of(card_active).0,
                span_of(card_active).1,
            ),
            ("card_min", span_of(card_min).0, span_of(card_min).1),
            ("card_max", span_of(card_max).0, span_of(card_max).1),
            (
                "card_allowed",
                span_of(card_allowed).0,
                span_of(card_allowed).1,
            ),
            (
                "card_forced",
                span_of(card_forced).0,
                span_of(card_forced).1,
            ),
            ("play_masks", span_of(play_masks).0, span_of(play_masks).1),
            ("play_feats", span_of(play_feats).0, span_of(play_feats).1),
            (
                "play_counts",
                span_of(play_counts).0,
                span_of(play_counts).1,
            ),
            ("disc_masks", span_of(disc_masks).0, span_of(disc_masks).1),
            ("disc_feats", span_of(disc_feats).0, span_of(disc_feats).1),
            (
                "disc_counts",
                span_of(disc_counts).0,
                span_of(disc_counts).1,
            ),
        ])
    }
}

#[pymethods]
impl NativeClosedLoopPool {
    #[new]
    #[pyo3(signature = (capacity, obs_version = "v9_all_deck".to_string(), rayon_threads = 1, seed_max_index = 1999))]
    fn new(
        capacity: usize,
        obs_version: String,
        rayon_threads: usize,
        seed_max_index: u32,
    ) -> PyResult<Self> {
        let version = TokenVersion::parse(&obs_version)
            .ok_or_else(|| value_error(format!("unknown obs_version: {obs_version}")))?;
        let inner = ClosedLoopPool::new(PoolConfig {
            capacity,
            obs_version: version,
            rayon_threads,
            seed_max_index,
        })
        .map_err(value_error)?;
        Ok(Self { inner })
    }

    #[getter]
    fn capacity(&self) -> usize {
        self.inner.capacity()
    }

    #[getter]
    fn pending_len(&self) -> usize {
        self.inner.pending_len()
    }

    fn active_slot_states(&self) -> Vec<u8> {
        self.inner.active_slot_states()
    }

    fn enqueue_task(&mut self, mut task: PyRefMut<'_, NativeClosedLoopTask>) -> PyResult<u64> {
        let spec = task
            .inner
            .take()
            .ok_or_else(|| value_error("closed-loop task was already consumed"))?;
        self.inner.enqueue_task(spec).map_err(value_error)
    }

    #[allow(clippy::too_many_arguments)]
    fn initial_fill<'py>(
        &mut self,
        py: Python<'py>,
        mut slot_state: PyReadwriteArray1<'py, u8>,
        mut slot_gen: PyReadwriteArray1<'py, u32>,
        mut global: PyReadwriteArray2<'py, f32>,
        mut group: PyReadwriteArray2<'py, f32>,
        mut cat: PyReadwriteArray3<'py, i64>,
        mut pad: PyReadwriteArray2<'py, u8>,
        mut physics: PyReadwriteArray2<'py, f32>,
        mut at_mask: PyReadwriteArray2<'py, u8>,
        mut entity_mask: PyReadwriteArray3<'py, u8>,
        mut card_active: PyReadwriteArray2<'py, i64>,
        mut card_min: PyReadwriteArray2<'py, i64>,
        mut card_max: PyReadwriteArray2<'py, i64>,
        mut card_allowed: PyReadwriteArray2<'py, i64>,
        mut card_forced: PyReadwriteArray2<'py, i64>,
        mut play_masks: PyReadwriteArray2<'py, i64>,
        mut play_feats: PyReadwriteArray3<'py, f32>,
        mut play_counts: PyReadwriteArray1<'py, i64>,
        mut disc_masks: PyReadwriteArray2<'py, i64>,
        mut disc_feats: PyReadwriteArray3<'py, f32>,
        mut disc_counts: PyReadwriteArray1<'py, i64>,
    ) -> PyResult<NativePoolStepReport> {
        let n = self.inner.capacity();
        let version = self.inner.obs_version();
        let (g_dim, grp_dim, cat_stride, seq_len) = version_dims(version);
        let n_card = balatro_core::pointer::POINTER_NUM_CARD_ENTITIES;
        let n_at = balatro_core::pointer::NUM_POINTER_ACTION_TYPES;
        let entity_len = n_at * balatro_core::pointer::POINTER_ENTITY_SEQ_LEN;
        check_shape(&slot_state, &[n], "slot_state")?;
        check_shape(&slot_gen, &[n], "slot_gen")?;
        check_shape(&global, &[n, g_dim], "global")?;
        check_shape(&group, &[n, grp_dim], "group")?;
        check_shape(&cat, &[n, ENTITY_SLOTS, NUM_CAT_FIELDS], "cat")?;
        check_shape(&pad, &[n, seq_len], "pad")?;
        check_shape(&physics, &[n, PHYSICS_SUMMARY_DIM], "physics")?;
        check_shape(&at_mask, &[n, n_at], "at_mask")?;
        check_shape(
            &entity_mask,
            &[n, n_at, balatro_core::pointer::POINTER_ENTITY_SEQ_LEN],
            "entity_mask",
        )?;
        check_shape(&card_active, &[n, n_card], "card_active")?;
        check_shape(&card_min, &[n, n_card], "card_min")?;
        check_shape(&card_max, &[n, n_card], "card_max")?;
        check_shape(&card_allowed, &[n, n_card], "card_allowed")?;
        check_shape(&card_forced, &[n, n_card], "card_forced")?;
        check_shape(&play_masks, &[n, SUBSET_MAX], "play_masks")?;
        check_shape(&play_feats, &[n, SUBSET_MAX, SUBSET_FEAT_DIM], "play_feats")?;
        check_shape(&play_counts, &[n], "play_counts")?;
        check_shape(&disc_masks, &[n, SUBSET_MAX], "disc_masks")?;
        check_shape(&disc_feats, &[n, SUBSET_MAX, SUBSET_FEAT_DIM], "disc_feats")?;
        check_shape(&disc_counts, &[n], "disc_counts")?;
        let spans = Self::obs_spans(
            n,
            &slot_state,
            &slot_gen,
            &global,
            &group,
            &cat,
            &pad,
            &physics,
            &at_mask,
            &entity_mask,
            &card_active,
            &card_min,
            &card_max,
            &card_allowed,
            &card_forced,
            &play_masks,
            &play_feats,
            &play_counts,
            &disc_masks,
            &disc_feats,
            &disc_counts,
        )?;
        check_disjoint(&spans)?;
        let _ = (cat_stride, entity_len);
        let mut rows = split_rows(
            n,
            version,
            slot_state.as_slice_mut().map_err(value_error)?,
            slot_gen.as_slice_mut().map_err(value_error)?,
            global.as_slice_mut().map_err(value_error)?,
            group.as_slice_mut().map_err(value_error)?,
            cat.as_slice_mut().map_err(value_error)?,
            pad.as_slice_mut().map_err(value_error)?,
            physics.as_slice_mut().map_err(value_error)?,
            at_mask.as_slice_mut().map_err(value_error)?,
            entity_mask.as_slice_mut().map_err(value_error)?,
            card_active.as_slice_mut().map_err(value_error)?,
            card_min.as_slice_mut().map_err(value_error)?,
            card_max.as_slice_mut().map_err(value_error)?,
            card_allowed.as_slice_mut().map_err(value_error)?,
            card_forced.as_slice_mut().map_err(value_error)?,
            play_masks.as_slice_mut().map_err(value_error)?,
            play_feats.as_slice_mut().map_err(value_error)?,
            play_counts.as_slice_mut().map_err(value_error)?,
            disc_masks.as_slice_mut().map_err(value_error)?,
            disc_feats.as_slice_mut().map_err(value_error)?,
            disc_counts.as_slice_mut().map_err(value_error)?,
        )?;
        let inner = &mut self.inner;
        let report = py
            .detach(|| {
                let mut report = StepReport::default();
                inner.initial_fill(&mut rows, &mut report)?;
                Ok::<StepReport, String>(report)
            })
            .map_err(value_error)?;
        Ok(report.into())
    }

    #[allow(clippy::too_many_arguments)]
    fn step_and_refill<'py>(
        &mut self,
        py: Python<'py>,
        mut slot_state: PyReadwriteArray1<'py, u8>,
        mut slot_gen: PyReadwriteArray1<'py, u32>,
        mut global: PyReadwriteArray2<'py, f32>,
        mut group: PyReadwriteArray2<'py, f32>,
        mut cat: PyReadwriteArray3<'py, i64>,
        mut pad: PyReadwriteArray2<'py, u8>,
        mut physics: PyReadwriteArray2<'py, f32>,
        mut at_mask: PyReadwriteArray2<'py, u8>,
        mut entity_mask: PyReadwriteArray3<'py, u8>,
        mut card_active: PyReadwriteArray2<'py, i64>,
        mut card_min: PyReadwriteArray2<'py, i64>,
        mut card_max: PyReadwriteArray2<'py, i64>,
        mut card_allowed: PyReadwriteArray2<'py, i64>,
        mut card_forced: PyReadwriteArray2<'py, i64>,
        mut play_masks: PyReadwriteArray2<'py, i64>,
        mut play_feats: PyReadwriteArray3<'py, f32>,
        mut play_counts: PyReadwriteArray1<'py, i64>,
        mut disc_masks: PyReadwriteArray2<'py, i64>,
        mut disc_feats: PyReadwriteArray3<'py, f32>,
        mut disc_counts: PyReadwriteArray1<'py, i64>,
        action_types: PyReadonlyArray1<'py, u8>,
        entity_slots: PyReadonlyArray1<'py, u8>,
        card_masks: PyReadonlyArray1<'py, u32>,
        target_masks: PyReadonlyArray1<'py, u32>,
        action_gen: PyReadonlyArray1<'py, u32>,
        p_win: PyReadonlyArray1<'py, f32>,
    ) -> PyResult<NativePoolStepReport> {
        let n = self.inner.capacity();
        let version = self.inner.obs_version();
        let (g_dim, grp_dim, _cat_stride, seq_len) = version_dims(version);
        let n_card = balatro_core::pointer::POINTER_NUM_CARD_ENTITIES;
        let n_at = balatro_core::pointer::NUM_POINTER_ACTION_TYPES;
        check_shape(&slot_state, &[n], "slot_state")?;
        check_shape(&slot_gen, &[n], "slot_gen")?;
        check_shape(&global, &[n, g_dim], "global")?;
        check_shape(&group, &[n, grp_dim], "group")?;
        check_shape(&cat, &[n, ENTITY_SLOTS, NUM_CAT_FIELDS], "cat")?;
        check_shape(&pad, &[n, seq_len], "pad")?;
        check_shape(&physics, &[n, PHYSICS_SUMMARY_DIM], "physics")?;
        check_shape(&at_mask, &[n, n_at], "at_mask")?;
        check_shape(
            &entity_mask,
            &[n, n_at, balatro_core::pointer::POINTER_ENTITY_SEQ_LEN],
            "entity_mask",
        )?;
        check_shape(&card_active, &[n, n_card], "card_active")?;
        check_shape(&card_min, &[n, n_card], "card_min")?;
        check_shape(&card_max, &[n, n_card], "card_max")?;
        check_shape(&card_allowed, &[n, n_card], "card_allowed")?;
        check_shape(&card_forced, &[n, n_card], "card_forced")?;
        check_shape(&play_masks, &[n, SUBSET_MAX], "play_masks")?;
        check_shape(&play_feats, &[n, SUBSET_MAX, SUBSET_FEAT_DIM], "play_feats")?;
        check_shape(&play_counts, &[n], "play_counts")?;
        check_shape(&disc_masks, &[n, SUBSET_MAX], "disc_masks")?;
        check_shape(&disc_feats, &[n, SUBSET_MAX, SUBSET_FEAT_DIM], "disc_feats")?;
        check_shape(&disc_counts, &[n], "disc_counts")?;
        check_shape(&action_types, &[n], "action_types")?;
        check_shape(&entity_slots, &[n], "entity_slots")?;
        check_shape(&card_masks, &[n], "card_masks")?;
        check_shape(&target_masks, &[n], "target_masks")?;
        check_shape(&action_gen, &[n], "action_gen")?;
        check_shape(&p_win, &[n], "p_win")?;
        let mut spans = Self::obs_spans(
            n,
            &slot_state,
            &slot_gen,
            &global,
            &group,
            &cat,
            &pad,
            &physics,
            &at_mask,
            &entity_mask,
            &card_active,
            &card_min,
            &card_max,
            &card_allowed,
            &card_forced,
            &play_masks,
            &play_feats,
            &play_counts,
            &disc_masks,
            &disc_feats,
            &disc_counts,
        )?;
        spans.extend([
            (
                "action_types",
                span_of(&action_types).0,
                span_of(&action_types).1,
            ),
            (
                "entity_slots",
                span_of(&entity_slots).0,
                span_of(&entity_slots).1,
            ),
            ("card_masks", span_of(&card_masks).0, span_of(&card_masks).1),
            (
                "target_masks",
                span_of(&target_masks).0,
                span_of(&target_masks).1,
            ),
            ("action_gen", span_of(&action_gen).0, span_of(&action_gen).1),
            ("p_win", span_of(&p_win).0, span_of(&p_win).1),
        ]);
        check_disjoint(&spans)?;
        let mut rows = split_rows(
            n,
            version,
            slot_state.as_slice_mut().map_err(value_error)?,
            slot_gen.as_slice_mut().map_err(value_error)?,
            global.as_slice_mut().map_err(value_error)?,
            group.as_slice_mut().map_err(value_error)?,
            cat.as_slice_mut().map_err(value_error)?,
            pad.as_slice_mut().map_err(value_error)?,
            physics.as_slice_mut().map_err(value_error)?,
            at_mask.as_slice_mut().map_err(value_error)?,
            entity_mask.as_slice_mut().map_err(value_error)?,
            card_active.as_slice_mut().map_err(value_error)?,
            card_min.as_slice_mut().map_err(value_error)?,
            card_max.as_slice_mut().map_err(value_error)?,
            card_allowed.as_slice_mut().map_err(value_error)?,
            card_forced.as_slice_mut().map_err(value_error)?,
            play_masks.as_slice_mut().map_err(value_error)?,
            play_feats.as_slice_mut().map_err(value_error)?,
            play_counts.as_slice_mut().map_err(value_error)?,
            disc_masks.as_slice_mut().map_err(value_error)?,
            disc_feats.as_slice_mut().map_err(value_error)?,
            disc_counts.as_slice_mut().map_err(value_error)?,
        )?;
        let actions = ActionRows {
            action_types: action_types.as_slice().map_err(value_error)?,
            entity_slots: entity_slots.as_slice().map_err(value_error)?,
            card_masks: card_masks.as_slice().map_err(value_error)?,
            target_masks: target_masks.as_slice().map_err(value_error)?,
            action_gen: action_gen.as_slice().map_err(value_error)?,
            p_win: p_win.as_slice().map_err(value_error)?,
        };
        let inner = &mut self.inner;
        let report = py
            .detach(|| {
                let mut report = StepReport::default();
                inner.step_and_refill(&mut rows, actions, &mut report)?;
                Ok::<StepReport, String>(report)
            })
            .map_err(value_error)?;
        Ok(report.into())
    }
}
