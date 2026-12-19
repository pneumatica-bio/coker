//! Compiled artifact ownership, runtime execution and shared runtime exceptions.
use crate::compiler_core;
use coker_bytecode::CompiledArtifact;
use coker_python_common::{
    buffers::{self as host_buffers, BufferFailure},
    errors as host_errors, inspection,
};
use coker_runtime::{BindError, ExecuteError, InstanceState, QpDiagnostic, QpFailure};
use pyo3::types::{PyBytes, PyDict, PyList};
use pyo3::{
    buffer::PyBuffer,
    exceptions::{PyImportError, PyOSError},
    prelude::*,
};
use std::path::PathBuf;

fn boundary_error(
    kind: &str,
    message: impl Into<String>,
    expected: Option<usize>,
    actual: Option<usize>,
) -> PyErr {
    let message = message.into();
    Python::with_gil(|py| {
        let result = (|| -> PyResult<PyErr> {
            // Resolve the runtime's actual exception class, not an independent
            // Rust create_exception type in this extension's shared library.
            let exception = py
                .import("coker_runtime")?
                .dict()
                .get_item("ExecuteError")?
                .ok_or_else(|| PyImportError::new_err("coker_runtime.ExecuteError is missing"))?
                .call1((message,))?;
            host_errors::set_fields(&exception, kind, expected, actual)?;
            Ok(PyErr::from_value(exception))
        })();
        result.unwrap_or_else(|error| error)
    })
}

fn bind_error(error: BindError) -> PyErr {
    let (kind, expected, actual) = host_errors::bind_fields(&error);
    Python::with_gil(|py| {
        let result = (|| -> PyResult<PyErr> {
            let exception = py
                .import("coker_runtime")?
                .dict()
                .get_item("BindError")?
                .ok_or_else(|| PyImportError::new_err("coker_runtime.BindError is missing"))?
                .call1((error.to_string(),))?;
            host_errors::set_fields(&exception, kind, expected, actual)?;
            Ok(PyErr::from_value(exception))
        })();
        result.unwrap_or_else(|error| error)
    })
}

fn execute_error(error: ExecuteError) -> PyErr {
    let (kind, expected, actual) = host_errors::execute_fields(&error);
    let exception = boundary_error(kind, error.to_string(), expected, actual);
    Python::with_gil(|py| {
        host_errors::set_execute_identity(exception.value(py).as_any(), &error)
            .map(|_| exception)
            .unwrap_or_else(|error| error)
    })
}

fn validate_buffer(
    buffer: &PyBuffer<f32>,
    name: &str,
    writable: bool,
    expected: usize,
) -> PyResult<()> {
    host_buffers::check(buffer, Some(expected), writable).map_err(|failure| {
        let (suffix, message, expected, actual) = match failure {
            BufferFailure::Rank => ("rank", "buffer must be one-dimensional", None, None),
            BufferFailure::Contiguous => ("contiguous", "buffer must be C-contiguous", None, None),
            BufferFailure::Readonly => ("readonly", "output buffer must be writable", None, None),
            BufferFailure::InvalidExtent | BufferFailure::NullNonempty => {
                ("extent", "buffer has an invalid byte extent", None, None)
            }
            BufferFailure::Misaligned => {
                ("alignment", "buffer must be float32 aligned", None, None)
            }
            BufferFailure::Length { expected, actual } => (
                "length",
                "buffer length mismatch",
                Some(expected),
                Some(actual),
            ),
        };
        boundary_error(&format!("{name}_{suffix}"), message, expected, actual)
    })
}

fn diagnostic_object<'py>(
    py: Python<'py>,
    runtime: &Bound<'py, PyModule>,
    diagnostic: &QpDiagnostic,
    qps: Option<&Bound<'py, PyList>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let types = runtime.dict();
    let outcome = types
        .get_item("QpSolveOutcome")?
        .ok_or_else(|| PyImportError::new_err("coker_runtime.QpSolveOutcome is missing"))?
        .call1((diagnostic.status.as_str(),))?;
    let kwargs = PyDict::new(py);
    if let Some(certificate) = diagnostic.certificate {
        kwargs.set_item(
            "certificate",
            types
                .get_item("FarkasCertificateDiagnostics")?
                .ok_or_else(|| {
                    PyImportError::new_err("coker_runtime.FarkasCertificateDiagnostics is missing")
                })?
                .call1((
                    certificate.multiplier_l1_norm,
                    certificate.stationarity_residual,
                    certificate.stationarity_margin,
                    certificate.contradiction,
                    certificate.contradiction_margin,
                    certificate.minimum_inequality_multiplier,
                    certificate.nonnegative_margin,
                    certificate.valid,
                ))?,
        )?;
    }
    kwargs.set_item("output_valid", diagnostic.output_valid)?;
    kwargs.set_item("executable_id", diagnostic.executable_id)?;
    kwargs.set_item("layer_index", diagnostic.layer_index)?;
    if let Some(qps) = qps {
        kwargs.set_item("qps", qps)?;
    }
    let info = types
        .get_item("QpExecutionInfo")?
        .ok_or_else(|| PyImportError::new_err("coker_runtime.QpExecutionInfo is missing"))?
        .call(
            (
                &outcome,
                diagnostic.iterations,
                diagnostic.primal_residual,
                diagnostic.dual_residual,
            ),
            Some(&kwargs),
        )?;
    Ok((info, outcome))
}

fn qp_outcome_error(failure: &QpFailure, diagnostics: &[QpDiagnostic]) -> PyErr {
    Python::with_gil(|py| {
        let result = (|| -> PyResult<PyErr> {
            let runtime = py.import("coker_runtime")?;
            let qps = PyList::empty(py);
            for diagnostic in diagnostics {
                qps.append(diagnostic_object(py, &runtime, diagnostic, None)?.0)?;
            }
            let aggregate = failure.first_failure;
            let (info, outcome) = diagnostic_object(py, &runtime, &aggregate, Some(&qps))?;
            let error = boundary_error(
                "qp_outcome",
                format!(
                    "QP {}:{} terminated with {}",
                    aggregate.executable_id, aggregate.layer_index, aggregate.status
                ),
                None,
                None,
            );
            let exception = error.value(py);
            exception.setattr("info", &info)?;
            exception.setattr("qps", qps)?;
            exception.setattr("output_valid", false)?;
            exception.setattr("qp_count", failure.qp_count)?;
            exception.setattr("failed_qps", failure.failed_qps)?;
            exception.setattr("outcome", outcome)?;
            exception.setattr("executable_id", aggregate.executable_id)?;
            exception.setattr("layer_index", aggregate.layer_index)?;
            Ok(error)
        })();
        result.unwrap_or_else(|error| error)
    })
}

/// Compiler artifact and fixed workspace allocations outlive every transient
/// module borrow. Python's mutable class borrow serializes all stateful calls.
#[pyclass(name = "CompiledArtifact")]
pub(super) struct PyCompiledArtifact {
    artifact: CompiledArtifact,
    diagnostics: Option<compiler_core::diagnostics::CompilerDiagnostics>,
    workspace: Box<[u8]>,
    workspace_offset: usize,
    workspace_bytes: usize,
    state: InstanceState,
    qp_diagnostics: Vec<QpDiagnostic>,
}

#[pymethods]
impl PyCompiledArtifact {
    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, self.artifact.as_bytes())
    }

    /// Export a verified runtime SDK and portable immutable C controller.
    #[pyo3(signature = (path, runtime_sdk, name = "controller"))]
    fn export_deployment<'py>(
        &self,
        py: Python<'py>,
        path: PathBuf,
        runtime_sdk: PathBuf,
        name: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let manifest =
            coker_deployment::export_deployment(&self.artifact, &runtime_sdk, &path, name)
                .map_err(|error| match error {
                    coker_deployment::DeploymentError::Io(source) => {
                        PyOSError::new_err(source.to_string())
                    }
                    other => crate::artifact_error(other),
                })?;
        py.import("json")?
            .call_method1(
                "loads",
                (manifest.to_json().map_err(crate::artifact_error)?,),
            )?
            .downcast_into::<PyDict>()
            .map_err(Into::into)
    }

    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let info = inspection::render(py, self.artifact.validated())?;
        let Some(source) = self.diagnostics else {
            return Ok(info);
        };
        let diagnostics = PyDict::new(py);
        diagnostics.set_item("dag_nodes", source.dag_nodes)?;
        diagnostics.set_item("b_phases", source.b_phases)?;
        diagnostics.set_item("residual_phases", source.residual_phases)?;
        diagnostics.set_item("gather_phases", source.gather_phases)?;
        diagnostics.set_item("n_phases", source.n_phases)?;
        diagnostics.set_item("call_phases", source.call_phases)?;
        diagnostics.set_item("case_phases", source.case_phases)?;
        diagnostics.set_item("b_terms", source.b_terms)?;
        diagnostics.set_item("n_rows", source.n_rows)?;
        diagnostics.set_item("gathers", source.gathers)?;
        diagnostics.set_item("workspace_span", source.workspace_span)?;
        diagnostics.set_item("evaluator_output_region", source.evaluator_output_region)?;
        diagnostics.set_item("archive_bytes", source.archive_bytes)?;
        diagnostics.set_item("analysis_ns", source.analysis_ns)?;
        diagnostics.set_item("symbolic_validation_ns", source.symbolic_validation_ns)?;
        diagnostics.set_item("coefficient_traversal_ns", source.coefficient_traversal_ns)?;
        diagnostics.set_item("scalar_synthesis_ns", source.scalar_synthesis_ns)?;
        diagnostics.set_item("ordinary_emission_ns", source.ordinary_emission_ns)?;
        diagnostics.set_item("qp_pattern_planning_ns", source.qp_pattern_planning_ns)?;
        diagnostics.set_item("qp_workspace_planning_ns", source.qp_workspace_planning_ns)?;
        diagnostics.set_item("archive_finalization_ns", source.archive_finalization_ns)?;
        diagnostics.set_item("workspace_plan_ns", source.workspace_plan_ns)?;
        diagnostics.set_item("emission_ns", source.emission_ns)?;
        diagnostics.set_item("finalization_ns", source.finalization_ns)?;
        diagnostics.set_item("static_mapping_ns", source.static_mapping_ns)?;
        diagnostics.set_item(
            "static_mapping_index_allocations",
            source.static_mapping_index_allocations,
        )?;
        diagnostics.set_item("qp_variables", source.qp_variables)?;
        diagnostics.set_item("qp_constraints", source.qp_constraints)?;
        diagnostics.set_item("qp_p_nnz", source.qp_p_nnz)?;
        diagnostics.set_item("qp_e_nnz", source.qp_e_nnz)?;
        diagnostics.set_item("qp_g_nnz", source.qp_g_nnz)?;
        diagnostics.set_item(
            "qp_coefficient_evaluator_nodes",
            source.qp_coefficient_evaluator_nodes,
        )?;
        diagnostics.set_item("qp_layers", source.qp_layers)?;
        diagnostics.set_item("qp_kkt_nnz", source.qp_kkt_nnz)?;
        diagnostics.set_item("qp_arena_bytes", source.qp_arena_bytes)?;
        diagnostics.set_item("qp_workspace_alignment", source.qp_workspace_alignment)?;
        diagnostics.set_item("qp_state_bytes", source.qp_state_bytes)?;
        diagnostics.set_item("qp_workspace_bytes", source.qp_workspace_bytes)?;
        diagnostics.set_item("extraction_source_nodes", source.extraction_source_nodes)?;
        diagnostics.set_item(
            "extraction_synthesized_nodes",
            source.extraction_synthesized_nodes,
        )?;
        diagnostics.set_item(
            "extraction_category_elements",
            source.extraction_category_elements.to_vec(),
        )?;
        diagnostics.set_item(
            "extraction_literal_constant_elements",
            source.extraction_literal_constant_elements,
        )?;
        diagnostics.set_item(
            "extraction_parameter_elements",
            source.extraction_parameter_elements,
        )?;
        diagnostics.set_item(
            "extraction_scalar_operations",
            source.extraction_scalar_operations,
        )?;
        diagnostics.set_item(
            "extraction_scalar_operation_categories",
            source.extraction_scalar_operation_categories.to_vec(),
        )?;
        diagnostics.set_item(
            "extraction_scalar_cache_hits",
            source.extraction_scalar_cache_hits,
        )?;
        diagnostics.set_item(
            "extraction_discarded_zero_terms",
            source.extraction_discarded_zero_terms,
        )?;
        info.set_item("diagnostics", diagnostics)?;
        Ok(info)
    }

    fn execute(&mut self, inputs: Vec<Vec<f32>>) -> PyResult<Vec<f32>> {
        let inspection = self.artifact.validated().inspection();
        let expected = inspection.inputs().count();
        if inputs.len() != expected {
            return Err(boundary_error(
                "input_count",
                "input count mismatch",
                Some(expected),
                Some(inputs.len()),
            ));
        }
        let mut flat = Vec::with_capacity(inspection.input_length());
        for (input, spec) in inputs.iter().zip(inspection.inputs()) {
            if input.len() != spec.length {
                return Err(boundary_error(
                    "input_length",
                    "input length mismatch",
                    Some(spec.length),
                    Some(input.len()),
                ));
            }
            flat.extend_from_slice(input);
        }
        let mut output = vec![0.0; inspection.output_length()];
        self.execute_flat(&flat, &mut output)?;
        Ok(output)
    }

    fn execute_into(
        &mut self,
        inputs: Vec<Bound<'_, PyAny>>,
        output: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let inputs = inputs
            .iter()
            .map(|value| {
                PyBuffer::<f32>::get(value)
                    .map_err(|error| boundary_error("input_dtype", error.to_string(), None, None))
            })
            .collect::<PyResult<Vec<_>>>()?;
        let mut output = PyBuffer::<f32>::get(output)
            .map_err(|error| boundary_error("output_dtype", error.to_string(), None, None))?;
        let inspection = self.artifact.validated().inspection();
        let expected = inspection.inputs().count();
        if inputs.len() != expected {
            return Err(boundary_error(
                "input_count",
                "input count mismatch",
                Some(expected),
                Some(inputs.len()),
            ));
        }
        validate_buffer(&output, "output", true, inspection.output_length())?;
        for (buffer, spec) in inputs.iter().zip(inspection.inputs()) {
            validate_buffer(buffer, "input", false, spec.length)?;
            if host_buffers::overlap(host_buffers::range(buffer), host_buffers::range(&output)) {
                return Err(boundary_error(
                    "buffer_overlap",
                    "input and output buffers overlap",
                    None,
                    None,
                ));
            }
        }
        // All exporter buffers are pinned by PyBuffer, and the complete shape,
        // extent, alignment and overlap admission precedes Rust references.
        let mut flat = Vec::with_capacity(inspection.input_length());
        for buffer in &inputs {
            flat.extend_from_slice(host_buffers::readable(buffer));
        }
        self.execute_flat(&flat, host_buffers::writable(&mut output))
    }

    fn reset(&mut self) -> PyResult<()> {
        let workspace = &mut self.workspace
            [self.workspace_offset..self.workspace_offset + self.workspace_bytes];
        // SAFETY: both allocations are privately owned, never replaced/resized,
        // and remain live for the entire instance; &mut self serializes access.
        unsafe { self.state.reborrow(self.artifact.validated(), workspace) }
            .map_err(bind_error)?
            .reset()
            .map_err(bind_error)
    }
}

impl PyCompiledArtifact {
    fn execute_flat(&mut self, input: &[f32], output: &mut [f32]) -> PyResult<()> {
        let inspection = self.artifact.validated().inspection();
        if output.len() != inspection.output_length() {
            return Err(boundary_error(
                "output_length",
                "output length mismatch",
                Some(inspection.output_length()),
                Some(output.len()),
            ));
        }
        let workspace = &mut self.workspace
            [self.workspace_offset..self.workspace_offset + self.workspace_bytes];
        // SAFETY: these same live immutable artifact and fixed workspace owners
        // are retained by this class from bind through drop. No raw pointer is
        // dereferenced based only on an identity comparison.
        let mut module = unsafe { self.state.reborrow(self.artifact.validated(), workspace) }
            .map_err(bind_error)?;
        match module.execute_strict_diagnosed(input, output, &mut self.qp_diagnostics) {
            Ok(_) => Ok(()),
            Err(ExecuteError::QpOutcome { failure }) => Err(qp_outcome_error(
                &failure,
                &self.qp_diagnostics[..failure.qp_count],
            )),
            Err(error) => Err(execute_error(error)),
        }
    }
}

pub(super) fn py_artifact(
    artifact: CompiledArtifact,
    diagnostics: Option<compiler_core::diagnostics::CompilerDiagnostics>,
) -> PyResult<PyCompiledArtifact> {
    let inspection = artifact.validated().inspection();
    let requirements = inspection.workspace_requirements();
    let workspace_bytes = requirements.byte_len as usize;
    let alignment = requirements.alignment as usize;
    let mut workspace = vec![0u8; workspace_bytes + alignment - 1].into_boxed_slice();
    let workspace_offset = workspace.as_ptr().align_offset(alignment);
    let state = InstanceState::bind(
        artifact.validated(),
        &mut workspace[workspace_offset..workspace_offset + workspace_bytes],
    )
    .map_err(bind_error)?;
    let qp_diagnostics = vec![QpDiagnostic::default(); inspection.qp_execution_capacity()];
    Ok(PyCompiledArtifact {
        artifact,
        diagnostics,
        workspace,
        workspace_offset,
        workspace_bytes,
        state,
        qp_diagnostics,
    })
}
