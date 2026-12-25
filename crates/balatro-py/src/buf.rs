//! Zero-copy PyBuffer slice safety helpers and info dict builders.

use super::*;

pub(super) fn value_error(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

pub(super) fn span<T: Element>(buf: &PyBuffer<T>) -> std::ops::Range<usize> {
    let start = buf.buf_ptr() as usize;
    start..start + buf.len_bytes()
}

pub(super) fn disjoint(spans: &[std::ops::Range<usize>]) -> PyResult<()> {
    for (i, a) in spans.iter().enumerate() {
        if spans[i + 1..]
            .iter()
            .any(|b| a.start < b.end && b.start < a.end)
        {
            return Err(value_error("the output buffers must not overlap"));
        }
    }
    Ok(())
}

pub(super) fn writable<'a, T: Element>(
    buf: &'a mut PyBuffer<T>,
    len: usize,
    what: &str,
) -> PyResult<&'a mut [T]> {
    if buf.readonly() || !buf.is_c_contiguous() || buf.item_count() != len {
        return Err(value_error(format!(
            "{what}: expected a writable C-contiguous buffer of {len} items"
        )));
    }
    // SAFETY: `buf` is alive and writable C-contiguous with `len` initialized aligned `T` items,
    // verified disjoint across concurrent output buffers; GIL is detached during Rust pool writes.
    Ok(unsafe { std::slice::from_raw_parts_mut(buf.buf_ptr().cast::<T>(), len) })
}

pub(super) fn readable<'a, T: Element>(
    buf: &'a PyBuffer<T>,
    len: usize,
    what: &str,
) -> PyResult<&'a [T]> {
    if !buf.is_c_contiguous() || buf.item_count() != len {
        return Err(value_error(format!(
            "{what}: expected a C-contiguous buffer of {len} items"
        )));
    }
    // SAFETY: `buf` is alive and C-contiguous with `len` initialized aligned `T` items while GIL is held.
    Ok(unsafe { std::slice::from_raw_parts(buf.buf_ptr().cast::<T>(), len) })
}

pub(super) fn f32_slice_to_pybytes<'py>(
    py: Python<'py>,
    data: &[f32],
) -> PyResult<Bound<'py, PyByteArray>> {
    PyByteArray::new_with(py, std::mem::size_of_val(data), |buf| {
        for (dst, &val) in buf.as_chunks_mut::<4>().0.iter_mut().zip(data.iter()) {
            *dst = val.to_ne_bytes();
        }
        Ok(())
    })
}

pub(super) fn i64_slice_to_pybytes<'py>(
    py: Python<'py>,
    data: &[i64],
) -> PyResult<Bound<'py, PyByteArray>> {
    PyByteArray::new_with(py, std::mem::size_of_val(data), |buf| {
        for (dst, &val) in buf.as_chunks_mut::<8>().0.iter_mut().zip(data.iter()) {
            *dst = val.to_ne_bytes();
        }
        Ok(())
    })
}

pub(super) fn u8_slice_to_pybytes<'py>(
    py: Python<'py>,
    data: &[u8],
) -> PyResult<Bound<'py, PyByteArray>> {
    PyByteArray::new_with(py, data.len(), |buf| {
        buf.copy_from_slice(data);
        Ok(())
    })
}

pub(super) const TOKEN_CAT_STRIDE: usize = ENTITY_SLOTS * NUM_CAT_FIELDS;

pub(super) fn token_buffer_check(
    n: usize,
    version: TokenVersion,
    global_feats: &PyBuffer<f32>,
    group_feats: &PyBuffer<f32>,
    cat_ids: &PyBuffer<i64>,
    pad_mask: &PyBuffer<u8>,
) -> PyResult<()> {
    let g_dim = version.global_dim();
    let grp_dim = version.group_flat_dim();
    if global_feats.item_count() != n * g_dim
        || group_feats.item_count() != n * grp_dim
        || cat_ids.item_count() != n * TOKEN_CAT_STRIDE
        || pad_mask.item_count() != n * TOKEN_SEQ_LEN
    {
        return Err(value_error(format!(
            "token buffers must be sized for {n} envs: global {}, group {}, cat {}, pad {}",
            n * g_dim,
            n * grp_dim,
            n * TOKEN_CAT_STRIDE,
            n * TOKEN_SEQ_LEN
        )));
    }
    Ok(())
}

pub(super) fn priv_buffer_check(n: usize, privileged: &PyBuffer<f32>) -> PyResult<()> {
    if privileged.item_count() != n * PRIV_DIM {
        return Err(value_error(format!(
            "privileged buffer must be sized for {n} envs: {}",
            n * PRIV_DIM
        )));
    }
    Ok(())
}

pub(super) fn physics_summary_buffer_check(n: usize, summary: &PyBuffer<f32>) -> PyResult<()> {
    if summary.item_count() != n * PHYSICS_SUMMARY_DIM {
        return Err(value_error(format!(
            "physics_summary buffer must be sized for {n} envs: {}",
            n * PHYSICS_SUMMARY_DIM
        )));
    }
    Ok(())
}

pub(super) type StepInfos<'py> = (Vec<f32>, Vec<bool>, Vec<Bound<'py, PyDict>>);

pub(super) fn build_infos<'py>(
    py: Python<'py>,
    outcomes: Vec<StepOutcome>,
    full_infos: bool,
    include_fdr_fields: bool,
) -> PyResult<StepInfos<'py>> {
    let n = outcomes.len();
    let mut rewards = Vec::with_capacity(n);
    let mut dones = Vec::with_capacity(n);
    let mut infos = Vec::with_capacity(n);

    for out in outcomes {
        rewards.push(out.reward);
        let ended = out.done || out.truncated;
        dones.push(ended);

        let info = PyDict::new(py);
        if full_infos || ended || out.refused {
            info.set_item("ante", out.ante)?;
            info.set_item("dollars", out.dollars)?;
            info.set_item("blinds_beaten", out.blinds_beaten)?;
            info.set_item("won", out.won)?;
            info.set_item("refused", out.refused)?;
            info.set_item("steps", out.steps)?;
            if include_fdr_fields || ended || out.is_fdr_restart {
                info.set_item("is_fdr_restart", out.is_fdr_restart)?;
                info.set_item("fdr_source_ante", out.fdr_source_ante)?;
            }
            if let Some(ref err) = out.refused_error {
                info.set_item("refused_error", err)?;
            }
            if ended {
                info.set_item("TimeLimit.truncated", out.truncated && !out.done)?;
                info.set_item("stake", out.episode_stake)?;
                if let Some(ref run_seed) = out.episode_seed {
                    info.set_item("run_seed", run_seed)?;
                }
                if let Some(ref term) = out.terminal_obs {
                    let term_bytes = f32_slice_to_pybytes(py, term.as_slice())?;
                    info.set_item("terminal_observation", term_bytes)?;
                }
            }
        }
        infos.push(info);
    }

    Ok((rewards, dones, infos))
}

pub(super) fn build_infos_zero_copy<'py>(
    py: Python<'py>,
    outcomes: &[StepOutcome],
    rewards_out: &mut [f32],
    dones_out: &mut [u8],
    full_infos: bool,
    include_fdr_fields: bool,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let mut infos = Vec::with_capacity(if full_infos { outcomes.len() } else { 0 });

    for (i, out) in outcomes.iter().enumerate() {
        rewards_out[i] = out.reward;
        let ended = out.done || out.truncated;
        dones_out[i] = u8::from(ended);

        if full_infos || ended || out.refused {
            let info = PyDict::new(py);
            if !full_infos {
                info.set_item("_env_index", i)?;
            }
            info.set_item("ante", out.ante)?;
            info.set_item("dollars", out.dollars)?;
            info.set_item("blinds_beaten", out.blinds_beaten)?;
            info.set_item("won", out.won)?;
            info.set_item("refused", out.refused)?;
            info.set_item("steps", out.steps)?;
            if include_fdr_fields || ended || out.is_fdr_restart {
                info.set_item("is_fdr_restart", out.is_fdr_restart)?;
                info.set_item("fdr_source_ante", out.fdr_source_ante)?;
            }
            if let Some(ref err) = out.refused_error {
                info.set_item("refused_error", err)?;
            }
            if ended {
                info.set_item("TimeLimit.truncated", out.truncated && !out.done)?;
                info.set_item("stake", out.episode_stake)?;
                if let Some(ref run_seed) = out.episode_seed {
                    info.set_item("run_seed", run_seed)?;
                }
                if let Some(ref term) = out.terminal_obs {
                    let term_bytes = f32_slice_to_pybytes(py, term.as_slice())?;
                    info.set_item("terminal_observation", term_bytes)?;
                }
            }
            infos.push(info);
        }
    }

    Ok(infos)
}
