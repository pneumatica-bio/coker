use super::{
    buffers::{self, Workspace},
    errors::{bind_error, error, execute_error},
};
use coker_bytecode::{BytecodeProfile, CompiledArtifact};
use coker_python_common::inspection;
use coker_qp::{FarkasCertificateReport, QpSolveStatus};
use coker_runtime_lib::{ExecuteError, ExecutionProfile, InstanceState, Module, QpDiagnostic};
use numpy::PyArray1;
use pyo3::{
    buffer::PyBuffer,
    prelude::*,
    types::{PyBytes, PyDict, PyList, PyTuple},
};
use std::{sync::Arc, time::Instant};

#[pyclass(frozen, name = "QpSolveOutcome")]
#[derive(Clone, Copy)]
pub(crate) struct PyQpSolveOutcome {
    status: QpSolveStatus,
}
impl PyQpSolveOutcome {
    pub(crate) fn from_status(status: QpSolveStatus) -> Self {
        Self { status }
    }
}
#[pymethods]
impl PyQpSolveOutcome {
    #[new]
    fn new(name: &str) -> PyResult<Self> {
        let status = match name {
            "solved" => QpSolveStatus::Solved,
            "primal_infeasible" => QpSolveStatus::PrimalInfeasible,
            "iteration_limit" => QpSolveStatus::IterationLimit,
            "numerical_failure" => QpSolveStatus::NumericalFailure,
            "invalid_input" => QpSolveStatus::InvalidInput,
            _ => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "unknown QP outcome",
                ))
            }
        };
        Ok(Self { status })
    }
    #[getter]
    fn name(&self) -> &'static str {
        match self.status {
            QpSolveStatus::Solved => "solved",
            QpSolveStatus::PrimalInfeasible => "primal_infeasible",
            QpSolveStatus::IterationLimit => "iteration_limit",
            QpSolveStatus::NumericalFailure => "numerical_failure",
            QpSolveStatus::InvalidInput => "invalid_input",
        }
    }
    #[getter]
    fn value(&self) -> u8 {
        match self.status {
            QpSolveStatus::Solved => 0,
            QpSolveStatus::PrimalInfeasible => 1,
            QpSolveStatus::IterationLimit => 2,
            QpSolveStatus::NumericalFailure => 3,
            QpSolveStatus::InvalidInput => 4,
        }
    }
}

#[pyclass(frozen, name = "FarkasCertificateDiagnostics", get_all)]
#[derive(Clone, Copy)]
pub(crate) struct PyFarkasCertificateDiagnostics {
    multiplier_l1_norm: f64,
    stationarity_residual: f64,
    stationarity_margin: f64,
    contradiction: f64,
    contradiction_margin: f64,
    minimum_inequality_multiplier: f64,
    nonnegative_margin: f64,
    valid: bool,
}
impl From<FarkasCertificateReport> for PyFarkasCertificateDiagnostics {
    fn from(r: FarkasCertificateReport) -> Self {
        Self {
            multiplier_l1_norm: r.multiplier_l1_norm,
            stationarity_residual: r.stationarity_residual,
            stationarity_margin: r.stationarity_margin,
            contradiction: r.contradiction,
            contradiction_margin: r.contradiction_margin,
            minimum_inequality_multiplier: r.minimum_inequality_multiplier,
            nonnegative_margin: r.nonnegative_margin,
            valid: r.valid,
        }
    }
}
#[pymethods]
impl PyFarkasCertificateDiagnostics {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        multiplier_l1_norm: f64,
        stationarity_residual: f64,
        stationarity_margin: f64,
        contradiction: f64,
        contradiction_margin: f64,
        minimum_inequality_multiplier: f64,
        nonnegative_margin: f64,
        valid: bool,
    ) -> Self {
        Self {
            multiplier_l1_norm,
            stationarity_residual,
            stationarity_margin,
            contradiction,
            contradiction_margin,
            minimum_inequality_multiplier,
            nonnegative_margin,
            valid,
        }
    }
}

/// Aggregate execution metadata, or an individual ordered QP occurrence.
#[pyclass(frozen, name = "QpExecutionInfo", get_all)]
pub(crate) struct PyQpExecutionInfo {
    outcome: Py<PyQpSolveOutcome>,
    iterations: i32,
    primal_residual: f32,
    dual_residual: f32,
    certificate: Option<Py<PyFarkasCertificateDiagnostics>>,
    output_valid: bool,
    qps: Vec<Py<PyQpExecutionInfo>>,
    executable_id: Option<u16>,
    layer_index: Option<usize>,
}
#[pymethods]
impl PyQpExecutionInfo {
    #[new]
    #[pyo3(signature = (outcome, iterations, primal_residual, dual_residual, certificate=None, output_valid=true, qps=None, executable_id=None, layer_index=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        outcome: Py<PyQpSolveOutcome>,
        iterations: i32,
        primal_residual: f32,
        dual_residual: f32,
        certificate: Option<Py<PyFarkasCertificateDiagnostics>>,
        output_valid: bool,
        qps: Option<Vec<Py<PyQpExecutionInfo>>>,
        executable_id: Option<u16>,
        layer_index: Option<usize>,
    ) -> Self {
        Self {
            outcome,
            iterations,
            primal_residual,
            dual_residual,
            certificate,
            output_valid,
            qps: qps.unwrap_or_default(),
            executable_id,
            layer_index,
        }
    }
}
impl PyQpExecutionInfo {
    fn diagnostic(py: Python<'_>, d: QpDiagnostic) -> PyResult<Py<Self>> {
        Py::new(
            py,
            Self {
                outcome: Py::new(py, PyQpSolveOutcome::from_status(d.status))?,
                iterations: d.iterations,
                primal_residual: d.primal_residual,
                dual_residual: d.dual_residual,
                certificate: d
                    .certificate
                    .map(|c| Py::new(py, PyFarkasCertificateDiagnostics::from(c)))
                    .transpose()?,
                output_valid: d.output_valid,
                qps: Vec::new(),
                executable_id: Some(d.executable_id),
                layer_index: Some(d.layer_index),
            },
        )
    }
    fn profile(
        py: Python<'_>,
        p: ExecutionProfile,
        diagnostics: &[QpDiagnostic],
    ) -> PyResult<Py<Self>> {
        Py::new(
            py,
            Self {
                outcome: Py::new(py, PyQpSolveOutcome::from_status(p.qp_status))?,
                iterations: p.qp_iterations,
                primal_residual: p.qp_primal_residual,
                dual_residual: p.qp_dual_residual,
                certificate: p
                    .qp_certificate
                    .map(|c| Py::new(py, PyFarkasCertificateDiagnostics::from(c)))
                    .transpose()?,
                output_valid: p.output_valid,
                qps: diagnostics
                    .iter()
                    .take(p.qp_count)
                    .map(|&d| Self::diagnostic(py, d))
                    .collect::<PyResult<_>>()?,
                executable_id: None,
                layer_index: None,
            },
        )
    }
}

pub(crate) fn qp_outcome_error(
    py: Python<'_>,
    report: ExecutionProfile,
    diagnostics: &[QpDiagnostic],
) -> PyResult<PyErr> {
    let info = PyQpExecutionInfo::profile(py, report, diagnostics)?;
    let err = error(
        py,
        2,
        "qp_outcome",
        "QP execution did not produce valid outputs",
        None,
        None,
    );
    let object = err.value(py);
    let data = info.borrow(py);
    object.setattr("outcome", data.outcome.clone_ref(py))?;
    object.setattr(
        "qps",
        data.qps.iter().map(|q| q.clone_ref(py)).collect::<Vec<_>>(),
    )?;
    object.setattr("output_valid", report.output_valid)?;
    object.setattr("qp_count", report.qp_count)?;
    object.setattr("failed_qps", report.failed_qps)?;
    if let Some(diagnostic) = diagnostics
        .iter()
        .take(report.qp_count)
        .find(|diagnostic| !diagnostic.output_valid)
    {
        object.setattr("executable_id", diagnostic.executable_id)?;
        object.setattr("layer_index", diagnostic.layer_index)?;
    }
    drop(data);
    object.setattr("info", info)?;
    Ok(err)
}

/// Owns immutable validated archive storage and a single fixed workspace.
/// No lifetime-bearing Module is stored: the explicit ownership bridge borrows
/// artifact, workspace and persistent typed state only for each serialized call.
#[pyclass(name = "RuntimeModule")]
pub struct PyRuntimeModule {
    artifact: Arc<CompiledArtifact>,
    workspace: Workspace,
    state: InstanceState,
    input_lengths: Vec<usize>,
    input: Vec<f32>,
    input_tangent: Vec<f32>,
    output: Vec<f32>,
    output_tangent: Vec<f32>,
    input_adjoint: Vec<f32>,
    diagnostics: Vec<QpDiagnostic>,
}

fn reborrow<'a>(
    py: Python<'_>,
    artifact: &'a CompiledArtifact,
    workspace: &'a mut Workspace,
    state: &'a mut InstanceState,
) -> PyResult<Module<'a, 'a>> {
    // SAFETY: RuntimeModule owns both allocations throughout the instance's
    // lifetime. CompiledArtifact is immutable; Workspace owns a fixed vector or
    // a lifetime-pinned exporter. Neither is replaced/resized. All public methods
    // hold an exclusive PyRuntimeModule borrow with the GIL retained; no callbacks
    // occur while a Module or workspace reference exists. Admission rejects every
    // caller view overlapping workspace before references are formed. External
    // numeric mutations require the documented explicit reset before resuming.
    unsafe { state.reborrow(artifact.validated(), workspace.bytes()) }
        .map_err(|e| bind_error(py, e))
}

impl PyRuntimeModule {
    fn check_buffer(
        &self,
        py: Python<'_>,
        b: &PyBuffer<f32>,
        name: &str,
        expected: usize,
        writable: bool,
    ) -> PyResult<()> {
        buffers::check(py, b, name, 2, Some(expected), writable)?;
        if buffers::overlap(buffers::range(b), self.workspace.range()) {
            return Err(error(
                py,
                2,
                "buffer_overlap",
                "caller buffer overlaps bound workspace",
                None,
                None,
            ));
        }
        Ok(())
    }
    fn packed(
        &self,
        py: Python<'_>,
        value: &Bound<'_, PyAny>,
        name: &str,
        expected: usize,
    ) -> PyResult<PyBuffer<f32>> {
        let b = buffers::acquire(py, value, name, 2)?;
        self.check_buffer(py, &b, name, expected, false)?;
        Ok(b)
    }
    fn pack(&mut self, py: Python<'_>, value: &Bound<'_, PyAny>, tangent: bool) -> PyResult<()> {
        let name = if tangent { "input_tangent" } else { "input" };
        let target = if tangent {
            self.input_tangent.len()
        } else {
            self.input.len()
        };
        if value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>() {
            let values = value.extract::<Vec<Bound<'_, PyAny>>>().map_err(|_| {
                error(
                    py,
                    2,
                    "input_count",
                    "expected a sequence of buffers",
                    None,
                    None,
                )
            })?;
            self.pack_arrays(py, &values, tangent)
        } else {
            let b = self.packed(py, value, name, target)?;
            if tangent {
                self.input_tangent.copy_from_slice(buffers::readable(&b));
            } else {
                self.input.copy_from_slice(buffers::readable(&b));
            }
            Ok(())
        }
    }
    fn pack_arrays(
        &mut self,
        py: Python<'_>,
        values: &[Bound<'_, PyAny>],
        tangent: bool,
    ) -> PyResult<()> {
        if values.len() != self.input_lengths.len() {
            return Err(error(
                py,
                2,
                "input_count",
                "input count mismatch",
                Some(self.input_lengths.len()),
                Some(values.len()),
            ));
        }
        let name = if tangent { "input_tangent" } else { "input" };
        // Admit every buffer before copying any values or borrowing workspace.
        let buffers = values
            .iter()
            .zip(&self.input_lengths)
            .map(|(v, &n)| self.packed(py, v, name, n))
            .collect::<PyResult<Vec<_>>>()?;
        let target = if tangent {
            &mut self.input_tangent
        } else {
            &mut self.input
        };
        let mut cursor = 0;
        for b in &buffers {
            let v = buffers::readable(b);
            target[cursor..cursor + v.len()].copy_from_slice(v);
            cursor += v.len();
        }
        Ok(())
    }
    fn run(
        &mut self,
        py: Python<'_>,
        profile: bool,
        input: Option<&[f32]>,
    ) -> PyResult<ExecutionProfile> {
        let mut module = reborrow(py, &self.artifact, &mut self.workspace, &mut self.state)?;
        let input = input.unwrap_or(&self.input);
        let result = if profile {
            let started = Instant::now();
            module.execute_profiled_diagnosed(
                input,
                &mut self.output,
                &mut self.diagnostics,
                &mut || started.elapsed().as_nanos() as u64,
            )
        } else {
            module.execute_diagnosed(input, &mut self.output, &mut self.diagnostics)
        };
        result.map_err(|e| execute_error(py, e))
    }
    fn strict(&self, py: Python<'_>, p: ExecutionProfile) -> PyResult<()> {
        if p.output_valid {
            return Ok(());
        }
        Err(qp_outcome_error(py, p, &self.diagnostics)?)
    }
    fn admission<T>(&mut self, result: PyResult<T>) -> PyResult<T> {
        if result.is_err() {
            self.state.invalidate_results();
        }
        result
    }
    fn require_autodiff(&self, py: Python<'_>) -> PyResult<()> {
        if self.artifact.validated().profile() == BytecodeProfile::Standard {
            Err(execute_error(
                py,
                coker_runtime_lib::ExecuteError::StandardArtifact,
            ))
        } else {
            Ok(())
        }
    }
}

#[pymethods]
impl PyRuntimeModule {
    #[new]
    #[pyo3(signature = (artifact, workspace=None))]
    fn new(
        py: Python<'_>,
        artifact: PyRef<'_, crate::artifact::PyValidatedArtifact>,
        workspace: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let artifact = Arc::clone(&artifact.artifact);
        let view = artifact.validated().inspection();
        let requirements = view.workspace_requirements();
        let mut workspace = Workspace::new(
            py,
            workspace,
            requirements.byte_len as usize,
            requirements.alignment as usize,
        )?;
        let input_lengths = view.inputs().map(|s| s.length).collect();
        let input_len = view.input_length();
        let output_len = view.output_length();
        let diagnostics_len = view.qp_execution_capacity();
        let state = InstanceState::bind(artifact.validated(), workspace.bytes())
            .map_err(|e| bind_error(py, e))?;
        Ok(Self {
            artifact,
            workspace,
            state,
            input_lengths,
            input: vec![0.; input_len],
            input_tangent: vec![0.; input_len],
            output: vec![0.; output_len],
            output_tangent: vec![0.; output_len],
            input_adjoint: vec![0.; input_len],
            diagnostics: vec![QpDiagnostic::default(); diagnostics_len],
        })
    }
    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, self.artifact.as_bytes())
    }
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        inspection::render(py, self.artifact.validated())
    }
    fn input_lengths(&self) -> Vec<usize> {
        self.input_lengths.clone()
    }
    fn output_length(&self) -> usize {
        self.output.len()
    }
    fn workspace_byte_length(&self) -> usize {
        self.artifact.validated().workspace_requirements().byte_len as usize
    }
    fn workspace_alignment(&self) -> usize {
        self.artifact.validated().workspace_requirements().alignment as usize
    }
    #[getter]
    fn output_valid(&self) -> bool {
        self.state.output_valid()
    }
    fn reset(&mut self, py: Python<'_>) -> PyResult<()> {
        reborrow(py, &self.artifact, &mut self.workspace, &mut self.state)?
            .reset()
            .map_err(|e| bind_error(py, e))
    }

    /// Executes directly into admitted caller output, publishing only solved results.
    fn execute_into(
        &mut self,
        py: Python<'_>,
        input: &Bound<'_, PyAny>,
        output: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let admission = (|| {
            let input = self.packed(py, input, "input", self.input.len())?;
            let output = buffers::acquire::<f32>(py, output, "output", 2)?;
            self.check_buffer(py, &output, "output", self.output.len(), true)?;
            if buffers::overlap(buffers::range(&input), buffers::range(&output)) {
                return Err(error(
                    py,
                    2,
                    "buffer_overlap",
                    "input and output buffers overlap",
                    None,
                    None,
                ));
            }
            Ok((input, output))
        })();
        let (input, mut output) = self.admission(admission)?;
        let result = reborrow(py, &self.artifact, &mut self.workspace, &mut self.state)?
            .execute_strict_diagnosed(
                buffers::readable(&input),
                buffers::writable(&mut output),
                &mut self.diagnostics,
            );
        match result {
            Ok(_) => Ok(()),
            Err(ExecuteError::QpOutcome { failure }) => {
                self.strict(py, failure.to_execution_profile())
            }
            Err(error) => Err(execute_error(py, error)),
        }
    }
    fn execute_packed<'py>(
        &mut self,
        py: Python<'py>,
        input: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let admission = self.packed(py, input, "input", self.input.len());
        let b = self.admission(admission)?;
        let p = self.run(py, false, Some(buffers::readable(&b)))?;
        self.strict(py, p)?;
        Ok(PyArray1::from_vec(py, self.output.clone()))
    }
    fn execute_arrays(
        &mut self,
        py: Python<'_>,
        inputs: Vec<Bound<'_, PyAny>>,
    ) -> PyResult<Vec<f32>> {
        let admission = self.pack_arrays(py, &inputs, false);
        self.admission(admission)?;
        let p = self.run(py, false, None)?;
        self.strict(py, p)?;
        Ok(self.output.clone())
    }
    fn execute(&mut self, py: Python<'_>, inputs: Vec<Vec<f32>>) -> PyResult<Vec<f32>> {
        let admission = (|| {
            if inputs.len() != self.input_lengths.len() {
                return Err(error(
                    py,
                    2,
                    "input_count",
                    "input count mismatch",
                    Some(self.input_lengths.len()),
                    Some(inputs.len()),
                ));
            }
            for (values, &expected) in inputs.iter().zip(&self.input_lengths) {
                if values.len() != expected {
                    return Err(error(
                        py,
                        2,
                        "input_length",
                        "input length mismatch",
                        Some(expected),
                        Some(values.len()),
                    ));
                }
            }
            Ok(())
        })();
        self.admission(admission)?;
        let mut cursor = 0;
        for v in inputs {
            self.input[cursor..cursor + v.len()].copy_from_slice(&v);
            cursor += v.len();
        }
        let p = self.run(py, false, None)?;
        self.strict(py, p)?;
        Ok(self.output.clone())
    }
    fn execute_packed_with_info<'py>(
        &mut self,
        py: Python<'py>,
        input: &Bound<'_, PyAny>,
    ) -> PyResult<(Bound<'py, PyArray1<f32>>, Py<PyQpExecutionInfo>)> {
        let admission = self.packed(py, input, "input", self.input.len());
        let b = self.admission(admission)?;
        let p = self.run(py, false, Some(buffers::readable(&b)))?;
        Ok((
            PyArray1::from_vec(py, self.output.clone()),
            PyQpExecutionInfo::profile(py, p, &self.diagnostics)?,
        ))
    }
    fn execute_arrays_with_info<'py>(
        &mut self,
        py: Python<'py>,
        inputs: Vec<Bound<'_, PyAny>>,
    ) -> PyResult<(Bound<'py, PyArray1<f32>>, Py<PyQpExecutionInfo>)> {
        let admission = self.pack_arrays(py, &inputs, false);
        self.admission(admission)?;
        let p = self.run(py, false, None)?;
        Ok((
            PyArray1::from_vec(py, self.output.clone()),
            PyQpExecutionInfo::profile(py, p, &self.diagnostics)?,
        ))
    }
    fn profile_packed<'py>(
        &mut self,
        py: Python<'py>,
        input: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let admission = self.packed(py, input, "input", self.input.len());
        let b = self.admission(admission)?;
        let p = self.run(py, true, Some(buffers::readable(&b)))?;
        let result = PyDict::new(py);
        result.set_item("ordinary_layers", p.ordinary_layers)?;
        result.set_item("qp_numeric_update", p.qp_numeric_update)?;
        result.set_item("qp_solve", p.qp_solve)?;
        result.set_item("output_materialization", p.output_materialization)?;
        result.set_item("qp_iterations", p.qp_iterations)?;
        result.set_item("qp_primal_residual", p.qp_primal_residual)?;
        result.set_item("qp_dual_residual", p.qp_dual_residual)?;
        result.set_item(
            "layers",
            vec![
                p.layers.bilinear,
                p.layers.residual_bilinear,
                p.layers.gather,
                p.layers.generic,
                p.layers.case_layer,
                p.layers.evaluate,
                p.layers.qp,
            ],
        )?;
        let info = PyQpExecutionInfo::profile(py, p, &self.diagnostics)?;
        let data = info.borrow(py);
        result.set_item("qp_outcome", data.outcome.clone_ref(py))?;
        result.set_item(
            "qp_certificate",
            data.certificate.as_ref().map(|c| c.clone_ref(py)),
        )?;
        result.set_item(
            "qps",
            data.qps.iter().map(|q| q.clone_ref(py)).collect::<Vec<_>>(),
        )?;
        result.set_item("output_valid", p.output_valid)?;
        drop(data);
        result.set_item("info", info)?;
        Ok(result)
    }
    fn jvp(
        &mut self,
        py: Python<'_>,
        input: &Bound<'_, PyAny>,
        input_tangent: &Bound<'_, PyAny>,
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        self.require_autodiff(py)?;
        let admission = self
            .pack(py, input, false)
            .and_then(|_| self.pack(py, input_tangent, true));
        self.admission(admission)?;
        reborrow(py, &self.artifact, &mut self.workspace, &mut self.state)?
            .jvp(
                &self.input,
                &self.input_tangent,
                &mut self.output,
                &mut self.output_tangent,
            )
            .map_err(|e| execute_error(py, e))?;
        Ok((self.output.clone(), self.output_tangent.clone()))
    }
    fn retain_primal(&mut self, py: Python<'_>, input: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
        self.require_autodiff(py)?;
        let admission = self.pack(py, input, false);
        self.admission(admission)?;
        reborrow(py, &self.artifact, &mut self.workspace, &mut self.state)?
            .retain_primal(&self.input, &mut self.output)
            .map_err(|e| execute_error(py, e))?;
        Ok(self.output.clone())
    }
    fn jvp_cached_primal(
        &mut self,
        py: Python<'_>,
        input_tangent: &Bound<'_, PyAny>,
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        self.require_autodiff(py)?;
        let admission = self.pack(py, input_tangent, true);
        self.admission(admission)?;
        reborrow(py, &self.artifact, &mut self.workspace, &mut self.state)?
            .jvp_cached_primal(
                &self.input_tangent,
                &mut self.output,
                &mut self.output_tangent,
            )
            .map_err(|e| execute_error(py, e))?;
        Ok((self.output.clone(), self.output_tangent.clone()))
    }
    fn vjp_cached_primal(
        &mut self,
        py: Python<'_>,
        output_adjoint: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<f32>> {
        self.require_autodiff(py)?;
        let admission = self.packed(py, output_adjoint, "output_adjoint", self.output.len());
        let b = self.admission(admission)?;
        reborrow(py, &self.artifact, &mut self.workspace, &mut self.state)?
            .vjp_cached_primal(buffers::readable(&b), &mut self.input_adjoint)
            .map_err(|e| execute_error(py, e))?;
        Ok(self.input_adjoint.clone())
    }
    fn vjp(
        &mut self,
        py: Python<'_>,
        input: &Bound<'_, PyAny>,
        output_adjoint: &Bound<'_, PyAny>,
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        self.require_autodiff(py)?;
        let admission = (|| {
            self.pack(py, input, false)?;
            self.packed(py, output_adjoint, "output_adjoint", self.output.len())
        })();
        let b = self.admission(admission)?;
        reborrow(py, &self.artifact, &mut self.workspace, &mut self.state)?
            .vjp(
                &self.input,
                &mut self.output,
                buffers::readable(&b),
                &mut self.input_adjoint,
            )
            .map_err(|e| execute_error(py, e))?;
        Ok((self.output.clone(), self.input_adjoint.clone()))
    }
    #[cfg(feature = "python-test-support")]
    fn _test_qp_state(
        &mut self,
        py: Python<'_>,
        executable_id: u16,
        layer_index: usize,
    ) -> PyResult<(Vec<f32>, Vec<f32>)> {
        reborrow(py, &self.artifact, &mut self.workspace, &mut self.state)?
            .test_support_qp_warm_state(executable_id, layer_index)
            .map_err(|e| execute_error(py, e))
    }
    #[cfg(feature = "python-test-support")]
    #[allow(clippy::type_complexity)]
    fn _test_observe_qp_entry(
        &mut self,
        py: Python<'_>,
        executable_id: u16,
        layer_index: usize,
        input: &Bound<'_, PyAny>,
    ) -> PyResult<(Vec<f32>, Py<PyQpExecutionInfo>, (Vec<f32>, Vec<f32>, bool))> {
        let layer_address = self
            .artifact
            .validated()
            .inspection()
            .qps()
            .find(|q| q.executable_id == executable_id && q.layer_index == layer_index)
            .map(|q| q.layer as *const _ as usize)
            .ok_or_else(|| {
                error(
                    py,
                    2,
                    "qp_identity",
                    "selected QP does not exist",
                    None,
                    None,
                )
            })?;
        let admission = self.packed(py, input, "input", self.input.len());
        let buffer = self.admission(admission)?;
        let (execution, capture) =
            coker_runtime_lib::test_support::with_embedded_qp_entry(layer_address, || {
                self.run(py, false, Some(buffers::readable(&buffer)))
            });
        let profile = execution?;
        let entry =
            capture.map_err(|e| error(py, 2, "qp_entry_unavailable", e.to_string(), None, None))?;
        Ok((
            self.output.clone(),
            PyQpExecutionInfo::profile(py, profile, &self.diagnostics)?,
            (entry.primal, entry.dual, entry.warm_initialized),
        ))
    }
}
