//! Compact row-major mappings imported without dense selector coefficients.
use coker_compiler::typed_dag::StaticMapping;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::constants::{ImportStats, SparseConstant};

pub(super) fn shape_width(shape: &[u32]) -> PyResult<usize> {
    if shape.contains(&0) {
        return Err(PyValueError::new_err("zero numeric extent"));
    }
    shape.iter().try_fold(1usize, |width, &extent| {
        width
            .checked_mul(extent as usize)
            .ok_or_else(|| PyValueError::new_err("numeric shape width overflow"))
    })
}

pub(super) fn select_mapping(
    indices: Vec<u32>,
    source_shape: &[u32],
    output_shape: &[u32],
    stats: &mut ImportStats,
) -> PyResult<StaticMapping> {
    let source_width = shape_width(source_shape)?;
    if shape_width(output_shape)? != indices.len() {
        return Err(PyValueError::new_err(
            "selection index count differs from output width",
        ));
    }
    if indices.iter().any(|&index| index as usize >= source_width) {
        return Err(PyValueError::new_err(
            "selection index is outside the source",
        ));
    }
    stats.selector_index_elements += indices.len();
    Ok(StaticMapping::Select { indices })
}

/// Recognize exact gather rows; general weighted sparse operators stay sparse.
pub(super) fn sparse_selector_mapping(
    sparse: &SparseConstant,
    source_shape: &[u32],
    output_shape: &[u32],
    stats: &mut ImportStats,
) -> PyResult<Option<StaticMapping>> {
    let rows = shape_width(output_shape)?;
    if rows.checked_add(1) != Some(sparse.row_offsets.len()) {
        return Ok(None);
    }
    if sparse.row_offsets.first() != Some(&0)
        || sparse.row_offsets.last() != Some(&sparse.values.len())
        || sparse.columns.len() != sparse.values.len()
        || sparse.row_offsets.windows(2).any(|pair| pair[0] > pair[1])
    {
        return Err(PyValueError::new_err("invalid sparse selector storage"));
    }
    let source_width = shape_width(source_shape)?;
    if sparse
        .columns
        .iter()
        .any(|&column| column as usize >= source_width)
    {
        return Err(PyValueError::new_err(
            "sparse selector column is outside the source",
        ));
    }
    if sparse
        .row_offsets
        .windows(2)
        .any(|pair| pair[1] - pair[0] != 1 || sparse.values[pair[0]] != 1.0)
    {
        return Ok(None);
    }
    let indices = sparse.row_offsets[..rows]
        .iter()
        .map(|&offset| sparse.columns[offset])
        .collect();
    select_mapping(indices, source_shape, output_shape, stats).map(Some)
}
