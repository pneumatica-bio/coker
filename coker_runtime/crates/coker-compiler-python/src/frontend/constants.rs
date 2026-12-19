//! Numeric ownership boundary. Counters describe imported buffers/storage, not
//! the compiler's allocator, Python allocations, or peak memory consumption.
use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt};

use super::mappings::shape_width;

#[derive(Default, Clone)]
pub(super) struct ImportStats {
    pub buffer_borrows: usize,
    pub buffer_normalizations: usize,
    pub dense_constant_elements: usize,
    pub sparse_nonzeros: usize,
    pub owned_constant_bytes: usize,
    pub selector_index_elements: usize,
}

pub(super) enum ConstantData {
    Dense(Vec<f64>),
    Sparse(SparseConstant),
}

/// Owned CSR. Duplicate entries and explicit zeros remain in source order;
/// consumers add duplicate contributions, rather than treating them as overwrites.
pub(super) struct SparseConstant {
    pub row_offsets: Vec<usize>,
    pub columns: Vec<u32>,
    pub values: Vec<f64>,
}

fn invalid(message: &'static str) -> PyErr {
    PyValueError::new_err(message)
}

/// NumPy exposes the buffer without a copy for existing numeric arrays. Only
/// unsupported layout/alignment/byte order or real numeric precision needs an
/// explicit normalization. In particular, foreign endian is checked before
/// PyO3's Element matcher, which is not a sufficient byte-order check.
fn numeric_array<'py>(
    py: Python<'py>,
    value: &Bound<'py, PyAny>,
    indices: bool,
    stats: &mut ImportStats,
) -> PyResult<(Bound<'py, PyAny>, String, usize, usize)> {
    let numpy = py.import("numpy")?;
    let mut array = numpy.getattr("asarray")?.call1((value,))?;
    let ndim = array.getattr("ndim")?.extract::<usize>()?;
    let dtype = array.getattr("dtype")?;
    let mut kind = dtype.getattr("kind")?.extract::<String>()?;
    let mut size = dtype.getattr("itemsize")?.extract::<usize>()?;
    if (indices && kind != "i" && kind != "u")
        || (!indices && !matches!(kind.as_str(), "f" | "i" | "u" | "b"))
    {
        return Err(invalid(
            "constant buffer must contain real numeric elements",
        ));
    }
    let native = dtype.getattr("isnative")?.extract::<bool>()?;
    let flags = array.getattr("flags")?;
    let contiguous = flags.get_item("C_CONTIGUOUS")?.extract::<bool>()?;
    let aligned = flags.get_item("ALIGNED")?.extract::<bool>()?;
    let supported = match kind.as_str() {
        "f" => matches!(size, 4 | 8),
        "i" | "u" => matches!(size, 1 | 2 | 4 | 8),
        _ => false,
    };
    if !native || !contiguous || !aligned || !supported {
        if indices && !supported {
            return Err(invalid("unsupported sparse index precision"));
        }
        let target_dtype = if supported {
            dtype.call_method1("newbyteorder", ("=",))?
        } else {
            numpy.getattr("dtype")?.call1(("float64",))?
        };
        // require, unlike ascontiguousarray alone, also fixes misalignment.
        array = numpy
            .getattr("require")?
            .call1((array, target_dtype, ("C", "A")))?;
        stats.buffer_normalizations += 1;
        let normalized_dtype = array.getattr("dtype")?;
        kind = normalized_dtype.getattr("kind")?.extract()?;
        size = normalized_dtype.getattr("itemsize")?.extract()?;
    }
    if ndim == 0 {
        // PyO3 requires a non-null buffer shape; NumPy may omit it for 0-D
        // arrays. This rank-one view preserves the normalized storage without
        // another copy or normalization, and does not change the graph shape.
        array = array.call_method1("reshape", ((1usize,),))?;
    }
    Ok((array, kind, size, ndim))
}

fn borrow_convert<T: Element, U>(
    py: Python<'_>,
    array: &Bound<'_, PyAny>,
    stats: &mut ImportStats,
    mut convert: impl FnMut(T) -> PyResult<U>,
) -> PyResult<Vec<U>> {
    let buffer = PyBuffer::<T>::get(array)?;
    let slice = buffer
        .as_slice(py)
        .ok_or_else(|| invalid("normalized numeric buffer is not aligned and contiguous"))?;
    stats.buffer_borrows += 1;
    // The exporter stays pinned and the GIL stays held throughout this single
    // conversion into owned Rust storage. No Python elements are enumerated.
    slice.iter().map(|cell| convert(cell.get())).collect()
}

fn numeric_values(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    vector_only: bool,
    stats: &mut ImportStats,
) -> PyResult<Vec<f64>> {
    let (array, kind, size, ndim) = numeric_array(py, value, false, stats)?;
    if vector_only && ndim != 1 {
        return Err(invalid("sparse numeric storage must be one-dimensional"));
    }
    macro_rules! read {
        ($ty:ty) => {
            borrow_convert::<$ty, f64>(py, &array, stats, |value| Ok(value as f64))
        };
    }
    match (kind.as_str(), size) {
        ("f", 4) => read!(f32),
        ("f", 8) => read!(f64),
        ("i", 1) => read!(i8),
        ("i", 2) => read!(i16),
        ("i", 4) => read!(i32),
        ("i", 8) => read!(i64),
        ("u", 1) => read!(u8),
        ("u", 2) => read!(u16),
        ("u", 4) => read!(u32),
        ("u", 8) => read!(u64),
        _ => Err(invalid("unsupported normalized numeric buffer")),
    }
}

fn index_values<U>(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    stats: &mut ImportStats,
    mut convert: impl FnMut(u64) -> PyResult<U>,
) -> PyResult<Vec<U>> {
    let (array, kind, size, ndim) = numeric_array(py, value, true, stats)?;
    if ndim != 1 {
        return Err(invalid("sparse index storage must be one-dimensional"));
    }
    macro_rules! signed {
        ($ty:ty) => {
            borrow_convert::<$ty, U>(py, &array, stats, |value| {
                let value = u64::try_from(value).map_err(|_| invalid("negative sparse index"))?;
                convert(value)
            })
        };
    }
    macro_rules! unsigned {
        ($ty:ty) => {
            borrow_convert::<$ty, U>(py, &array, stats, |value| convert(value as u64))
        };
    }
    match (kind.as_str(), size) {
        ("i", 1) => signed!(i8),
        ("i", 2) => signed!(i16),
        ("i", 4) => signed!(i32),
        ("i", 8) => signed!(i64),
        ("u", 1) => unsigned!(u8),
        ("u", 2) => unsigned!(u16),
        ("u", 4) => unsigned!(u32),
        ("u", 8) => unsigned!(u64),
        _ => Err(invalid("unsupported sparse index buffer")),
    }
}

fn sparse_indices(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    stats: &mut ImportStats,
) -> PyResult<Vec<u32>> {
    index_values(py, value, stats, |index| {
        u32::try_from(index).map_err(|_| invalid("sparse index exceeds compiler index width"))
    })
}

fn offsets(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    stats: &mut ImportStats,
) -> PyResult<Vec<usize>> {
    index_values(py, value, stats, |index| {
        usize::try_from(index).map_err(|_| invalid("sparse offset exceeds address width"))
    })
}

fn validate_offsets(offsets: &[usize], rows: usize, nonzeros: usize) -> PyResult<()> {
    if offsets.len()
        != rows
            .checked_add(1)
            .ok_or_else(|| invalid("sparse row count overflow"))?
        || offsets.first() != Some(&0)
        || offsets.last() != Some(&nonzeros)
        || offsets.windows(2).any(|pair| pair[0] > pair[1])
    {
        return Err(invalid("invalid compressed sparse offsets"));
    }
    Ok(())
}

/// Bucket coordinates into CSR in O(nnz + rows), retaining duplicate order.
fn coordinate_csr(
    rows: usize,
    row_indices: &[u32],
    columns: Vec<u32>,
    values: Vec<f64>,
) -> PyResult<SparseConstant> {
    if row_indices.len() != values.len() || columns.len() != values.len() {
        return Err(invalid("sparse coordinate/data lengths differ"));
    }
    let mut row_offsets = vec![0usize; rows + 1];
    for &row in row_indices {
        if row as usize >= rows {
            return Err(invalid("sparse row index is outside shape"));
        }
        row_offsets[row as usize + 1] += 1;
    }
    for row in 0..rows {
        row_offsets[row + 1] += row_offsets[row];
    }
    let mut next = row_offsets[..rows].to_vec();
    let mut ordered_columns = vec![0u32; values.len()];
    let mut ordered_values = vec![0.0; values.len()];
    for (entry, &row) in row_indices.iter().enumerate() {
        let target = next[row as usize];
        ordered_columns[target] = columns[entry];
        ordered_values[target] = values[entry];
        next[row as usize] += 1;
    }
    Ok(SparseConstant {
        row_offsets,
        columns: ordered_columns,
        values: ordered_values,
    })
}

fn read_sparse(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    shape: &[u32],
    stats: &mut ImportStats,
) -> PyResult<SparseConstant> {
    let actual_shape = value.getattr("shape")?.extract::<Vec<u32>>()?;
    shape_width(&actual_shape)?;
    if actual_shape != shape && !(shape.is_empty() && actual_shape.iter().all(|&x| x == 1)) {
        return Err(invalid("sparse constant shape differs from graph shape"));
    }
    let (rows, columns) = match *actual_shape.as_slice() {
        [columns] => (1usize, columns),
        [rows, columns] => (rows as usize, columns),
        _ => return Err(invalid("sparse constants require rank one or two")),
    };
    let values = numeric_values(py, &value.getattr("data")?, true, stats)?;
    let format = value.getattr("format")?.extract::<String>()?;
    let sparse = match format.as_str() {
        "csr" => {
            let row_offsets = offsets(py, &value.getattr("indptr")?, stats)?;
            let column_indices = sparse_indices(py, &value.getattr("indices")?, stats)?;
            validate_offsets(&row_offsets, rows, values.len())?;
            if column_indices.len() != values.len() {
                return Err(invalid("sparse column/data lengths differ"));
            }
            SparseConstant {
                row_offsets,
                columns: column_indices,
                values,
            }
        }
        "coo" => {
            let (row_indices, column_indices) = if actual_shape.len() == 1 {
                let coordinates = value.getattr("coords")?;
                (
                    vec![0; values.len()],
                    sparse_indices(py, &coordinates.get_item(0)?, stats)?,
                )
            } else {
                (
                    sparse_indices(py, &value.getattr("row")?, stats)?,
                    sparse_indices(py, &value.getattr("col")?, stats)?,
                )
            };
            coordinate_csr(rows, &row_indices, column_indices, values)?
        }
        "csc" => {
            if actual_shape.len() != 2 {
                return Err(invalid("CSC constants require rank two"));
            }
            let column_offsets = offsets(py, &value.getattr("indptr")?, stats)?;
            let row_indices = sparse_indices(py, &value.getattr("indices")?, stats)?;
            validate_offsets(&column_offsets, columns as usize, values.len())?;
            if row_indices.len() != values.len() {
                return Err(invalid("sparse row/data lengths differ"));
            }
            let mut column_indices = vec![0u32; values.len()];
            for column in 0..columns as usize {
                column_indices[column_offsets[column]..column_offsets[column + 1]]
                    .fill(column as u32);
            }
            coordinate_csr(rows, &row_indices, column_indices, values)?
        }
        _ => return Err(invalid("unsupported sparse storage; use COO, CSR or CSC")),
    };
    if sparse.columns.iter().any(|&column| column >= columns) {
        return Err(invalid("sparse column index is outside shape"));
    }
    stats.sparse_nonzeros += sparse.values.len();
    stats.owned_constant_bytes += sparse.row_offsets.len() * std::mem::size_of::<usize>()
        + sparse.columns.len() * std::mem::size_of::<u32>()
        + sparse.values.len() * std::mem::size_of::<f64>();
    Ok(sparse)
}

pub(super) fn read_constant(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    shape: &[u32],
    stats: &mut ImportStats,
) -> PyResult<ConstantData> {
    let expected = shape_width(shape)?;
    let dense = if value.is_instance_of::<PyFloat>() || value.is_instance_of::<PyInt>() {
        if expected != 1 {
            return Err(invalid("scalar constant differs from graph width"));
        }
        vec![value.extract::<f64>()?]
    } else {
        if py
            .import("scipy.sparse")?
            .getattr("issparse")?
            .call1((value,))?
            .extract::<bool>()?
        {
            return read_sparse(py, value, shape, stats).map(ConstantData::Sparse);
        }
        numeric_values(py, value, false, stats)?
    };
    if dense.len() != expected {
        return Err(invalid("constant buffer length differs from graph width"));
    }
    stats.dense_constant_elements += dense.len();
    stats.owned_constant_bytes += dense.len() * std::mem::size_of::<f64>();
    Ok(ConstantData::Dense(dense))
}

/// Copy literal bound data without treating integers as source-node indices.
pub(super) fn read_bound(
    py: Python<'_>,
    value: &Bound<'_, PyAny>,
    stats: &mut ImportStats,
) -> PyResult<Vec<f64>> {
    let data = if value.is_instance_of::<PyFloat>() || value.is_instance_of::<PyInt>() {
        vec![value.extract::<f64>()?]
    } else {
        numeric_values(py, value, false, stats)?
    };
    stats.dense_constant_elements += data.len();
    stats.owned_constant_bytes += data.len() * std::mem::size_of::<f64>();
    Ok(data)
}
