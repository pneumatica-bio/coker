mod api;
mod artifact;
mod dag;
mod frontend;
mod qp;

#[cfg(feature = "python-test-support")]
mod test_support;

use artifact::PyCompiledArtifact;
use dag::{PyFunctionLayerModelBuilder, PyTypedDag};
use qp::{PyCanonicalConstraint, PyCanonicalConstraintRow, PyMathematicalProgram, PyQpSettings};

#[cfg(feature = "python-test-support")]
use coker_bytecode::{bind_module, ArchivedLayer};
use coker_compiler as compiler_core;
use pyo3::{exceptions::PyValueError, prelude::*};
#[cfg(feature = "python-test-support")]
use test_support::aligned_copy;

fn artifact_error(error: impl core::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

/// Own external bytes without validating them.
#[pyfunction]
fn load_artifact(
    data: &Bound<'_, PyAny>,
) -> PyResult<coker_python_common::artifact::PyLoadedArtifact> {
    coker_python_common::artifact::PyLoadedArtifact::load(data)
}

/// Consume a loaded snapshot, validate it, and enable inspection/export/execution.
#[pyfunction]
fn validate_artifact(
    mut loaded: PyRefMut<'_, coker_python_common::artifact::PyLoadedArtifact>,
) -> PyResult<PyCompiledArtifact> {
    let artifact = loaded.take()?.validate().map_err(artifact_error)?;
    artifact::py_artifact(artifact, None)
}

#[cfg(feature = "python-test-support")]
fn archived_entry(bytes: &[u8]) -> PyResult<&coker_bytecode::ArchivedProgram> {
    // SAFETY: callers retain aligned copies of compiler-produced test artifacts.
    unsafe { bind_module(bytes) }
        .entry_program()
        .ok_or_else(|| artifact_error("canonical module is missing ordinary entry executable zero"))
}

#[cfg(feature = "python-test-support")]
#[pyfunction]
fn _test_assert_single_bilinear_diagonal(bytes: &[u8], coefficients: Vec<f32>) -> PyResult<()> {
    let bytes = aligned_copy(bytes);
    let entry = archived_entry(&bytes)?;
    let layers = entry.intermediate_layers();
    if layers.len() != 1 {
        return Err(artifact_error(
            "canonical entry must contain exactly one layer",
        ));
    }
    let ArchivedLayer::Bilinear(layer) = &layers[0] else {
        return Err(artifact_error("canonical entry layer must be bilinear"));
    };
    let terms = &layer.terms;
    let rows = coefficients.len();
    if !terms
        .row_offsets
        .iter()
        .map(|value| value.to_native())
        .eq(0..=rows as u32)
        || terms.left.len() != rows
        || terms.right.len() != rows
        || terms.coefficient.len() != rows
        || terms
            .left
            .as_slice()
            .iter()
            .enumerate()
            .any(|(index, value)| value.to_native() != index as u16)
        || terms
            .right
            .as_slice()
            .iter()
            .any(|value| value.to_native() != u16::MAX)
        || terms
            .coefficient
            .as_slice()
            .iter()
            .map(|value| value.to_native())
            .ne(coefficients)
    {
        return Err(artifact_error("unexpected diagonal bilinear CSR layout"));
    }
    Ok(())
}
#[cfg(feature = "python-test-support")]
#[pyfunction]
fn _test_canonical_bilinear_layer_count(bytes: &[u8]) -> PyResult<usize> {
    let bytes = aligned_copy(bytes);
    let entry = archived_entry(&bytes)?;
    Ok(entry
        .intermediate_layers()
        .iter()
        .filter(|layer| matches!(layer, ArchivedLayer::Bilinear(_)))
        .count())
}

#[cfg(feature = "python-test-support")]
#[pyfunction]
fn _test_assert_single_bilinear_affine_literals(
    bytes: &[u8],
    coefficients: Vec<f32>,
) -> PyResult<()> {
    let bytes = aligned_copy(bytes);
    let entry = archived_entry(&bytes)?;
    let layers = entry.intermediate_layers();
    if layers.len() != 1 {
        return Err(artifact_error(
            "canonical affine entry must contain exactly one layer",
        ));
    }
    let ArchivedLayer::Bilinear(layer) = &layers[0] else {
        return Err(artifact_error(
            "canonical affine entry layer must be bilinear",
        ));
    };
    let offsets = layer.terms.row_offsets.as_slice();
    if offsets.len() != coefficients.len() + 1 {
        return Err(artifact_error(
            "canonical affine output row count does not match coefficients",
        ));
    }
    for row in 0..coefficients.len() {
        let start = offsets[row].to_native() as usize;
        let end = offsets[row + 1].to_native() as usize;
        let literal = (start..end).find(|&index| {
            layer.terms.left[index].to_native() == u16::MAX
                && layer.terms.right[index].to_native() == u16::MAX
        });
        let Some(index) = literal else {
            return Err(artifact_error(format!(
                "canonical affine row {row} is missing an embedded literal term"
            )));
        };
        if layer.terms.coefficient[index].to_native() != coefficients[row] {
            return Err(artifact_error(format!(
                "canonical affine row {row} has an unexpected literal coefficient"
            )));
        }
    }
    Ok(())
}

#[cfg(feature = "python-test-support")]
#[pyfunction]
fn _test_assert_later_bilinear_reads_materialized_result(bytes: &[u8]) -> PyResult<()> {
    let bytes = aligned_copy(bytes);
    let entry = archived_entry(&bytes)?;
    let bilinear = entry
        .intermediate_layers()
        .iter()
        .filter_map(|layer| match layer {
            ArchivedLayer::Bilinear(layer) => Some(layer),
            _ => None,
        })
        .collect::<Vec<_>>();
    for pair in bilinear.windows(2) {
        let prior = pair[0];
        let later = pair[1];
        let prior_start = prior.out_offset.to_native();
        let prior_end = prior_start + u32::from(prior.out_length.to_native());
        let later_start = later.in_offset.to_native();
        let later_end = later_start + u32::from(later.in_length.to_native());
        if later_start <= prior_start && prior_end <= later_end {
            return Ok(());
        }
    }
    Err(artifact_error(
        "canonical entry has no later bilinear layer reading a prior materialized result",
    ))
}
#[cfg(feature = "python-test-support")]
#[pyfunction]
fn _test_assert_generic_layer_operands(
    bytes: &[u8],
    expected_literals: Vec<Vec<f32>>,
    expected_operands: Vec<Vec<(u16, u16)>>,
) -> PyResult<()> {
    let bytes = aligned_copy(bytes);
    let entry = archived_entry(&bytes)?;
    let generic_layers = entry
        .intermediate_layers()
        .iter()
        .filter_map(|layer| match layer {
            ArchivedLayer::Generic(layer) => Some(layer),
            _ => None,
        })
        .collect::<Vec<_>>();
    if generic_layers.len() != expected_literals.len()
        || generic_layers.len() != expected_operands.len()
    {
        return Err(artifact_error(format!(
            "expected {} generic layers, found {}",
            expected_literals.len(),
            generic_layers.len()
        )));
    }
    for (layer_index, layer) in generic_layers.iter().enumerate() {
        if layer
            .literals
            .iter()
            .map(|value| value.to_native())
            .ne(expected_literals[layer_index].iter().copied())
        {
            return Err(artifact_error(format!(
                "generic layer {layer_index} has unexpected literal table"
            )));
        }
        if layer
            .ops
            .iter()
            .map(|row| (row.first.to_native(), row.second.to_native()))
            .ne(expected_operands[layer_index].iter().copied())
        {
            return Err(artifact_error(format!(
                "generic layer {layer_index} has unexpected tagged operands"
            )));
        }
    }
    Ok(())
}

#[cfg(feature = "python-test-support")]
fn is_identity_bilinear(layer: &coker_bytecode::ArchivedBilinearLayer) -> bool {
    let width = layer.out_length.to_native() as usize;
    layer.in_length.to_native() as usize == width
        && layer.terms.row_offsets.len() == width + 1
        && (0..width).all(|row| {
            let start = layer.terms.row_offsets[row].to_native() as usize;
            let end = layer.terms.row_offsets[row + 1].to_native() as usize;
            end == start + 1
                && layer.terms.left[start].to_native() == row as u16
                && layer.terms.right[start].to_native() == u16::MAX
                && layer.terms.coefficient[start].to_native() == 1.0
        })
}

#[cfg(feature = "python-test-support")]
#[pyfunction]
fn _test_assert_mixed_layer_flow(bytes: &[u8], expected_kinds: Vec<String>) -> PyResult<()> {
    let bytes = aligned_copy(bytes);
    let entry = archived_entry(&bytes)?;
    let layers = entry.intermediate_layers();
    let mut actual_kinds = Vec::with_capacity(layers.len());
    for layer in layers {
        let kind = match layer {
            ArchivedLayer::Bilinear(layer) => {
                if is_identity_bilinear(layer) {
                    return Err(artifact_error(
                        "canonical entry contains a redundant identity bilinear layer",
                    ));
                }
                "bilinear"
            }
            ArchivedLayer::ResidualBilinear(_) => "residual_bilinear",
            ArchivedLayer::Gather(_) => "gather",
            ArchivedLayer::Generic(_) => "generic",
            ArchivedLayer::Case(_) => "case",
            ArchivedLayer::Evaluate(_) => "evaluate",
            ArchivedLayer::Qp(_) => "qp",
        };
        actual_kinds.push(kind);
    }
    if actual_kinds
        .iter()
        .copied()
        .ne(expected_kinds.iter().map(String::as_str))
    {
        return Err(artifact_error(format!(
            "expected mixed layer kinds {expected_kinds:?}, found {actual_kinds:?}"
        )));
    }
    Ok(())
}

#[cfg(feature = "python-test-support")]
#[pyfunction]
fn _test_assert_generic_layer_tags(
    bytes: &[u8],
    expected_literals: Vec<Vec<f32>>,
    require_left_literal: bool,
    require_right_literal: bool,
    require_unary_sentinel: bool,
) -> PyResult<()> {
    let bytes = aligned_copy(bytes);
    let entry = archived_entry(&bytes)?;
    let layers = entry
        .intermediate_layers()
        .iter()
        .filter_map(|layer| match layer {
            ArchivedLayer::Generic(layer) => Some(layer),
            _ => None,
        })
        .collect::<Vec<_>>();
    if layers.len() != expected_literals.len() {
        return Err(artifact_error(format!(
            "expected {} generic layers, found {}",
            expected_literals.len(),
            layers.len()
        )));
    }
    let is_literal = |value: u16| (0x8000..=0xfffe).contains(&value);
    let mut left_literal = false;
    let mut right_literal = false;
    let mut unary_sentinel = false;
    for (index, layer) in layers.iter().enumerate() {
        if layer
            .literals
            .iter()
            .map(|value| value.to_native())
            .ne(expected_literals[index].iter().copied())
        {
            return Err(artifact_error(format!(
                "generic layer {index} has unexpected literal table"
            )));
        }
        for row in layer.ops.as_slice() {
            let first = row.first.to_native();
            let second = row.second.to_native();
            left_literal |= is_literal(first);
            right_literal |= is_literal(second);
            unary_sentinel |= second == u16::MAX;
        }
    }
    if require_left_literal && !left_literal {
        return Err(artifact_error(
            "generic rows contain no left literal operand",
        ));
    }
    if require_right_literal && !right_literal {
        return Err(artifact_error(
            "generic rows contain no right literal operand",
        ));
    }
    if require_unary_sentinel && !unary_sentinel {
        return Err(artifact_error(
            "generic rows contain no unary-right sentinel",
        ));
    }
    Ok(())
}

#[pymodule(name = "coker_compiler")]
fn coker_compiler_module(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyFunctionLayerModelBuilder>()?;
    module.add_class::<PyTypedDag>()?;
    module.add_class::<PyCompiledArtifact>()?;
    module.add_class::<coker_python_common::artifact::PyLoadedArtifact>()?;
    module.add_function(wrap_pyfunction!(validate_artifact, module)?)?;
    module.add_function(wrap_pyfunction!(load_artifact, module)?)?;
    module.add_function(wrap_pyfunction!(api::compile_module_composition, module)?)?;
    module.add_class::<PyMathematicalProgram>()?;
    module.add_class::<PyCanonicalConstraint>()?;
    module.add_class::<PyQpSettings>()?;
    module.add_class::<PyCanonicalConstraintRow>()?;
    module.add_function(wrap_pyfunction!(api::compile_module, module)?)?;
    module.add_function(wrap_pyfunction!(api::import_function, module)?)?;
    module.add_function(wrap_pyfunction!(api::import_module, module)?)?;
    module.add_function(wrap_pyfunction!(api::import_qp, module)?)?;
    module.add_function(wrap_pyfunction!(api::compile_function, module)?)?;
    #[cfg(feature = "python-test-support")]
    test_support::register(module)?;
    #[cfg(feature = "python-test-support")]
    module.add_function(wrap_pyfunction!(
        _test_assert_single_bilinear_diagonal,
        module
    )?)?;
    #[cfg(feature = "python-test-support")]
    module.add_function(wrap_pyfunction!(
        _test_canonical_bilinear_layer_count,
        module
    )?)?;
    #[cfg(feature = "python-test-support")]
    module.add_function(wrap_pyfunction!(
        _test_assert_single_bilinear_affine_literals,
        module
    )?)?;
    #[cfg(feature = "python-test-support")]
    module.add_function(wrap_pyfunction!(
        _test_assert_later_bilinear_reads_materialized_result,
        module
    )?)?;
    #[cfg(feature = "python-test-support")]
    module.add_function(wrap_pyfunction!(
        _test_assert_generic_layer_operands,
        module
    )?)?;
    #[cfg(feature = "python-test-support")]
    module.add_function(wrap_pyfunction!(_test_assert_mixed_layer_flow, module)?)?;
    #[cfg(feature = "python-test-support")]
    module.add_function(wrap_pyfunction!(_test_assert_generic_layer_tags, module)?)?;
    Ok(())
}
