//! PyO3 bindings for the anytime chunked public-state-only PIMC core.

use super::*;

use balatro_infer::anytime_pimc::{
    AnytimePimcCancel, AnytimePimcResult as RustAnytimePimcResult,
    AnytimePimcSession as RustAnytimePimcSession,
};
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};
use serde_json::Value;

/// Thread-safe cooperative cancellation handle; may be cancelled from another Python thread
/// while `start_or_run_chunks` is executing with the GIL released.
#[pyclass(name = "PimcCancelHandle", module = "balatro_fsd._native")]
pub(super) struct PimcCancelHandle {
    pub(super) inner: AnytimePimcCancel,
}

#[pymethods]
impl PimcCancelHandle {
    #[new]
    fn new() -> Self {
        Self {
            inner: AnytimePimcCancel::new(),
        }
    }

    fn cancel(&self) {
        self.inner.cancel();
    }

    fn is_cancelled(&self) -> bool {
        self.inner.is_cancelled()
    }

    fn reset(&self) {
        self.inner.reset();
    }
}

#[pyclass(name = "AnytimePimcResult", module = "balatro_fsd._native")]
#[derive(Clone)]
pub(super) struct AnytimePimcResult {
    inner: RustAnytimePimcResult,
}

#[pymethods]
impl AnytimePimcResult {
    #[getter]
    fn best_action(&self) -> i64 {
        self.inner.best_action
    }

    #[getter]
    fn best_action_pointer(&self) -> (u8, u8, u32, u32) {
        self.inner.best_action_pointer
    }

    #[getter]
    fn best_action_type(&self) -> u8 {
        self.inner.best_action_pointer.0
    }

    #[getter]
    fn best_entity_slot(&self) -> u8 {
        self.inner.best_action_pointer.1
    }

    #[getter]
    fn best_card_mask(&self) -> u32 {
        self.inner.best_action_pointer.2
    }

    #[getter]
    fn best_target_mask(&self) -> u32 {
        self.inner.best_action_pointer.3
    }

    #[getter]
    fn scores(&self) -> Vec<f64> {
        self.inner.scores.clone()
    }

    #[getter]
    fn q_values(&self) -> Vec<f64> {
        self.inner.q_values.clone()
    }

    #[getter]
    fn rollout_counts(&self) -> Vec<usize> {
        self.inner.rollout_counts.clone()
    }

    #[getter]
    fn valid_rollout_counts(&self) -> Vec<usize> {
        self.inner.valid_rollout_counts.clone()
    }

    #[getter]
    fn chunks_done(&self) -> usize {
        self.inner.chunks_done
    }

    #[getter]
    fn rollouts_done(&self) -> usize {
        self.inner.rollouts_done
    }

    #[getter]
    fn elapsed_ms(&self) -> f64 {
        self.inner.elapsed_ms
    }

    #[getter]
    fn call_elapsed_ms(&self) -> f64 {
        self.inner.call_elapsed_ms
    }

    #[getter]
    fn world_init_ms(&self) -> f64 {
        self.inner.world_init_ms
    }

    #[getter]
    fn eval_ms(&self) -> f64 {
        self.inner.eval_ms
    }

    #[getter]
    fn early_stop_check_ms(&self) -> f64 {
        self.inner.early_stop_check_ms
    }

    #[getter]
    fn chunks_this_call(&self) -> usize {
        self.inner.chunks_this_call
    }

    #[getter]
    fn rollouts_this_call(&self) -> usize {
        self.inner.rollouts_this_call
    }

    #[getter]
    fn early_stopped(&self) -> bool {
        self.inner.early_stopped
    }

    #[getter]
    fn cancelled(&self) -> bool {
        self.inner.cancelled
    }

    #[getter]
    fn finished(&self) -> bool {
        self.inner.finished
    }

    #[getter]
    fn top1_top2_margin(&self) -> f64 {
        self.inner.top1_top2_margin
    }

    #[getter]
    fn early_stop_reason(&self) -> Option<String> {
        self.inner.early_stop_reason.clone()
    }

    #[getter]
    fn guard_overrides(&self) -> usize {
        self.inner.guard_overrides
    }

    #[getter]
    fn total_rollouts(&self) -> usize {
        self.inner.total_rollouts
    }

    #[getter]
    fn legal_candidates(&self) -> usize {
        self.inner.legal_candidates
    }

    #[getter]
    fn worlds_per_candidate(&self) -> usize {
        self.inner.worlds_per_candidate
    }
}

fn py_value_to_json(value: &Bound<'_, PyAny>) -> PyResult<Value> {
    if value.is_none() {
        return Ok(Value::Null);
    }
    if let Ok(b) = value.cast::<PyBool>() {
        return Ok(Value::Bool(b.extract::<bool>()?));
    }
    if let Ok(s) = value.cast::<PyString>() {
        return Ok(Value::String(s.extract::<String>()?));
    }
    if let Ok(i) = value.cast::<PyInt>() {
        return Ok(Value::Number(i.extract::<i64>()?.into()));
    }
    if let Ok(f) = value.cast::<PyFloat>() {
        let number = f.extract::<f64>()?;
        return Ok(serde_json::Number::from_f64(number)
            .map(Value::Number)
            .unwrap_or(Value::Null));
    }
    if let Ok(dict) = value.cast::<PyDict>() {
        let mut map = serde_json::Map::new();
        for (k, v) in dict.iter() {
            let key: String = k
                .extract()
                .map_err(|_| value_error("obs_payload / legal_mask dict keys must be strings"))?;
            map.insert(key, py_value_to_json(&v)?);
        }
        return Ok(Value::Object(map));
    }
    if let Ok(list) = value.cast::<PyList>() {
        let mut arr = Vec::with_capacity(list.len());
        for item in list.iter() {
            arr.push(py_value_to_json(&item)?);
        }
        return Ok(Value::Array(arr));
    }
    if let Ok(tuple) = value.cast::<PyTuple>() {
        let mut arr = Vec::with_capacity(tuple.len());
        for item in tuple.iter() {
            arr.push(py_value_to_json(&item)?);
        }
        return Ok(Value::Array(arr));
    }
    if value.hasattr("tolist")? {
        let list = value.call_method0("tolist")?;
        return py_value_to_json(&list);
    }
    if value.hasattr("item")? {
        let item = value.call_method0("item")?;
        return py_value_to_json(&item);
    }
    Err(value_error(format!(
        "unsupported input type for JSON conversion: {}",
        value.get_type().name()?
    )))
}

/// Persistent anytime PIMC session. Constructor accepts optional `obs_version`,
/// `seed_max_index`, and `rayon_threads` (`rayon_threads > 1` runs deterministic Rayon chunk
/// fan-out reduced in world-major order for bit-identical parity with single-threaded runs).
#[pyclass(name = "AnytimePimcSession", module = "balatro_fsd._native")]
pub(super) struct AnytimePimcSession {
    inner: RustAnytimePimcSession,
}

#[pymethods]
impl AnytimePimcSession {
    #[new]
    #[pyo3(signature = (obs_version = "v9_all_deck".to_string(), seed_max_index = 1999, rayon_threads = 1))]
    fn new(obs_version: String, seed_max_index: u32, rayon_threads: usize) -> PyResult<Self> {
        let version = TokenVersion::parse(&obs_version)
            .ok_or_else(|| value_error(format!("unknown obs_version: {obs_version}")))?;
        let inner = RustAnytimePimcSession::new(version, seed_max_index, rayon_threads)
            .map_err(value_error)?;
        Ok(Self { inner })
    }

    /// Pre-parse and install an active search without running rollouts.
    ///
    /// Returns `True` if an existing unfinished search with the same key was reused without
    /// re-parsing `PlayerView`, or `False` if a new search was prepared.
    #[pyo3(signature = (obs_payload, legal_mask = None))]
    fn prepare(
        &mut self,
        py: Python<'_>,
        obs_payload: &Bound<'_, PyAny>,
        legal_mask: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        let payload_json = py_value_to_json(obs_payload)?;
        let mask_json = match legal_mask {
            Some(mask) => Some(py_value_to_json(mask)?),
            None => None,
        };
        let inner = &mut self.inner;
        py.detach(move || inner.prepare_owned(payload_json, mask_json))
            .map_err(value_error)
    }

    /// Execute continuation chunks against the active prepared search without re-walking Python
    /// payloads, cloning snapshots, or re-parsing `PlayerView`.
    #[pyo3(signature = (
        chunk_size = 16,
        max_chunks = 1,
        early_stop_margin = f64::INFINITY,
        cancel_handle = None
    ))]
    fn run_prepared_chunks(
        &mut self,
        py: Python<'_>,
        chunk_size: usize,
        max_chunks: usize,
        early_stop_margin: f64,
        cancel_handle: Option<Py<PimcCancelHandle>>,
    ) -> PyResult<AnytimePimcResult> {
        let cancel = cancel_handle
            .as_ref()
            .map(|handle| handle.borrow(py).inner.clone());
        let inner = &mut self.inner;
        let result = py
            .detach(move || {
                inner.run_prepared_chunks(
                    chunk_size,
                    max_chunks,
                    early_stop_margin,
                    cancel.as_ref(),
                )
            })
            .map_err(value_error)?;
        Ok(AnytimePimcResult { inner: result })
    }

    #[pyo3(signature = (
        obs_payload,
        legal_mask = None,
        chunk_size = 16,
        max_chunks = 1,
        early_stop_margin = f64::INFINITY,
        cancel_handle = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn start_or_run_chunks(
        &mut self,
        py: Python<'_>,
        obs_payload: &Bound<'_, PyAny>,
        legal_mask: Option<&Bound<'_, PyAny>>,
        chunk_size: usize,
        max_chunks: usize,
        early_stop_margin: f64,
        cancel_handle: Option<Py<PimcCancelHandle>>,
    ) -> PyResult<AnytimePimcResult> {
        let payload_json = py_value_to_json(obs_payload)?;
        let mask_json = match legal_mask {
            Some(mask) => Some(py_value_to_json(mask)?),
            None => None,
        };
        let cancel = cancel_handle
            .as_ref()
            .map(|handle| handle.borrow(py).inner.clone());
        let inner = &mut self.inner;
        let result = py
            .detach(move || {
                inner.start_or_run_chunks_owned(
                    payload_json,
                    mask_json,
                    chunk_size,
                    max_chunks,
                    early_stop_margin,
                    cancel.as_ref(),
                )
            })
            .map_err(value_error)?;
        Ok(AnytimePimcResult { inner: result })
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    #[getter]
    fn has_active_search(&self) -> bool {
        self.inner.has_active_search()
    }
}
