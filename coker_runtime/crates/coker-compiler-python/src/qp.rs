//! Validated solver settings, canonical constraint metadata and reusable QP owners.
use crate::api::selected_profile;
use crate::artifact::{py_artifact, PyCompiledArtifact};
use crate::dag::PyTypedDag;
use crate::{artifact_error, compiler_core, frontend};
use coker_bytecode::EmbeddedQpSettings;
use compiler_core::typed_dag::TypedDag;
use pyo3::types::{PyBool, PyDict, PyString};
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
};

fn real_setting(
    value: &Bound<'_, PyAny>,
    name: &str,
    real_type: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    if value.is_instance_of::<PyBool>() || !value.is_instance(real_type)? {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a real number, not bool"
        )));
    }
    value.extract()
}
fn bool_setting(value: &Bound<'_, PyAny>, name: &str) -> PyResult<bool> {
    if !value.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!("{name} must be bool")));
    }
    value.extract()
}
fn iteration_setting(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<u32> {
    if value.is_instance_of::<PyBool>()
        || !value.is_instance(&py.import("numbers")?.getattr("Integral")?)?
    {
        return Err(PyTypeError::new_err(
            "max_iterations must be an integer, not bool",
        ));
    }
    py.import("operator")?
        .getattr("index")?
        .call1((value,))?
        .extract()
}

/// Validated controls for the embedded PMM/LDL QP solver.
///
/// Keyword-only controls are `termination_tolerance`, `max_iterations`,
/// `pmm_enabled`, `pmm_delta`, `pmm_rho`, `pmm_delta_min`, `pmm_rho_min`,
/// `ldl_pivot_tolerance`, and `warm_start`. Omitted controls use the deterministic
/// Rust defaults; explicitly supplied values must have the corresponding real,
/// integer, or bool type (`None` is not accepted). Values are validated before
/// the object is returned, so it can be passed to [`MathematicalProgram.compile`].
#[pyclass(name = "QpSettings", frozen)]
pub(super) struct PyQpSettings {
    pub(super) settings: EmbeddedQpSettings,
}

#[pymethods]
impl PyQpSettings {
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn new(py: Python<'_>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut settings = EmbeddedQpSettings::default();
        if let Some(kwargs) = kwargs {
            let real_type = py.import("numbers")?.getattr("Real")?;
            for (name, value) in kwargs {
                let name = name.downcast::<PyString>()?.to_str()?;
                let real_target = match name {
                    "termination_tolerance" => &mut settings.termination_tolerance,
                    "pmm_delta" => &mut settings.pmm_delta,
                    "pmm_rho" => &mut settings.pmm_rho,
                    "pmm_delta_min" => &mut settings.pmm_delta_min,
                    "pmm_rho_min" => &mut settings.pmm_rho_min,
                    "ldl_pivot_tolerance" => &mut settings.ldl_pivot_tolerance,
                    "max_iterations" => {
                        settings.max_iterations = iteration_setting(py, &value)?;
                        continue;
                    }
                    "pmm_enabled" => {
                        settings.pmm_enabled = bool_setting(&value, name)?;
                        continue;
                    }
                    "warm_start" => {
                        settings.warm_start = bool_setting(&value, name)?;
                        continue;
                    }
                    _ => {
                        return Err(PyTypeError::new_err(format!(
                            "QpSettings got an unexpected keyword argument '{name}'"
                        )));
                    }
                };
                *real_target = real_setting(&value, name, &real_type)?;
            }
        }
        settings.validate().map_err(artifact_error)?;
        Ok(Self { settings })
    }

    #[getter]
    fn termination_tolerance(&self) -> f64 {
        self.settings.termination_tolerance
    }

    #[getter]
    fn max_iterations(&self) -> u32 {
        self.settings.max_iterations
    }

    #[getter]
    fn pmm_enabled(&self) -> bool {
        self.settings.pmm_enabled
    }

    #[getter]
    fn pmm_delta(&self) -> f64 {
        self.settings.pmm_delta
    }

    #[getter]
    fn pmm_rho(&self) -> f64 {
        self.settings.pmm_rho
    }

    #[getter]
    fn pmm_delta_min(&self) -> f64 {
        self.settings.pmm_delta_min
    }

    #[getter]
    fn pmm_rho_min(&self) -> f64 {
        self.settings.pmm_rho_min
    }

    #[getter]
    fn ldl_pivot_tolerance(&self) -> f64 {
        self.settings.ldl_pivot_tolerance
    }

    #[getter]
    fn warm_start(&self) -> bool {
        self.settings.warm_start
    }
}

/// One canonical one-sided row derived from a source constraint.
///
/// `physical_row` identifies the original source row. `sign` records whether
/// the row was emitted as `g(x) <= h` (`1`) or `-g(x) <= -h` (`-1`).
#[pyclass(name = "CanonicalConstraintRow", frozen)]
#[derive(Clone)]
pub(super) struct PyCanonicalConstraintRow {
    label: String,
    constraint_index: u32,
    physical_row: u32,
    side: String,
    sign: i8,
}

#[pymethods]
impl PyCanonicalConstraintRow {
    #[getter]
    fn label(&self) -> &str {
        &self.label
    }
    #[getter]
    fn constraint_index(&self) -> u32 {
        self.constraint_index
    }
    #[getter]
    fn physical_row(&self) -> u32 {
        self.physical_row
    }
    #[getter]
    fn side(&self) -> &str {
        &self.side
    }
    #[getter]
    fn sign(&self) -> i8 {
        self.sign
    }
}

/// Exact source-side declaration for one physical constraint row.
///
/// `kind` is one of `"equality"`, `"lower"`, `"upper"`, or `"two-sided"`.
#[pyclass(name = "CanonicalConstraint", frozen)]
pub(super) struct PyCanonicalConstraint {
    label: String,
    constraint_index: u32,
    physical_row: u32,
    kind: String,
    rows: Vec<PyCanonicalConstraintRow>,
}

#[pymethods]
impl PyCanonicalConstraint {
    #[new]
    #[pyo3(signature = (label, constraint_index, physical_row, kind, lower_label=None, upper_label=None))]
    fn new(
        label: String,
        constraint_index: u32,
        physical_row: u32,
        kind: &str,
        lower_label: Option<String>,
        upper_label: Option<String>,
    ) -> PyResult<Self> {
        let make = |label: String, side: &str, sign| PyCanonicalConstraintRow {
            label,
            constraint_index,
            physical_row,
            side: side.into(),
            sign,
        };
        let rows = match kind {
            "equality" => vec![
                make(
                    lower_label.unwrap_or_else(|| format!("{label}__lower")),
                    "lower",
                    -1,
                ),
                make(
                    upper_label.unwrap_or_else(|| format!("{label}__upper")),
                    "upper",
                    1,
                ),
            ],
            "lower" => vec![make(
                lower_label.unwrap_or_else(|| label.clone()),
                "lower",
                -1,
            )],
            "upper" => vec![make(
                upper_label.unwrap_or_else(|| label.clone()),
                "upper",
                1,
            )],
            "two-sided" => {
                let lower = lower_label.ok_or_else(|| {
                    PyValueError::new_err("two-sided constraints require lower_label")
                })?;
                let upper = upper_label.ok_or_else(|| {
                    PyValueError::new_err("two-sided constraints require upper_label")
                })?;
                vec![make(lower, "lower", -1), make(upper, "upper", 1)]
            }
            _ => {
                return Err(PyValueError::new_err(
                    "kind must be equality, lower, upper, or two-sided",
                ))
            }
        };
        Ok(Self {
            label,
            constraint_index,
            physical_row,
            kind: kind.into(),
            rows,
        })
    }

    #[getter]
    fn label(&self) -> &str {
        &self.label
    }
    #[getter]
    fn constraint_index(&self) -> u32 {
        self.constraint_index
    }
    #[getter]
    fn physical_row(&self) -> u32 {
        self.physical_row
    }
    #[getter]
    fn kind(&self) -> &str {
        &self.kind
    }
    /// Returns normalized rows in deterministic lower-then-upper order.
    fn rows(&self) -> Vec<PyCanonicalConstraintRow> {
        self.rows.clone()
    }
}

fn canonical_projection(
    constraints: &[PyRef<'_, PyCanonicalConstraint>],
) -> Vec<compiler_core::ConstraintOutputMetadata> {
    let mut metadata = Vec::new();
    for constraint in constraints {
        for row in &constraint.rows {
            metadata.push(compiler_core::ConstraintOutputMetadata {
                label: row.label.clone(),
                constraint_index: row.constraint_index,
                row: row.physical_row,
                side: if constraint.kind == "equality" {
                    compiler_core::ConstraintSide::Equality
                } else {
                    compiler_core::ConstraintSide::Upper
                },
            });
        }
    }
    metadata
}

/// One metadata-bearing ordinary module lowered as a direct symbolic QP.
#[pyclass(name = "MathematicalProgram")]
pub(super) struct PyMathematicalProgram {
    pub(super) program: compiler_core::PrivateQpProgram,
    pub(super) ordinary_callees: Vec<TypedDag>,
    pub(super) composition_callee_targets: Option<Vec<u32>>,
    pub(super) import_info: Option<frontend::ImportInfo>,
    pub(super) source_info: Option<frontend::qp::QpSourceInfo>,
}

#[pymethods]
impl PyMathematicalProgram {
    #[allow(clippy::too_many_arguments)]
    #[new]
    #[pyo3(signature = (dag, decision_inputs, parameter_inputs, cost_output, constraint_labels, constraint_indices, constraint_rows, constraint_roles, direct_output_nodes=None, canonical_constraints=None, *, settings=None, _take_ownership=false))]
    fn new(
        mut dag: PyRefMut<'_, PyTypedDag>,
        decision_inputs: Vec<u32>,
        parameter_inputs: Vec<u32>,
        cost_output: String,
        constraint_labels: Vec<String>,
        constraint_indices: Vec<u32>,
        constraint_rows: Vec<u32>,
        constraint_roles: Vec<String>,
        direct_output_nodes: Option<Vec<u32>>,
        canonical_constraints: Option<Vec<PyRef<'_, PyCanonicalConstraint>>>,
        settings: Option<PyRef<'_, PyQpSettings>>,
        _take_ownership: bool,
    ) -> PyResult<Self> {
        let constraint_metadata = if let Some(canonical) = canonical_constraints {
            canonical_projection(&canonical)
        } else {
            let metadata_len = constraint_labels.len();
            if constraint_indices.len() != metadata_len
                || constraint_rows.len() != metadata_len
                || constraint_roles.len() != metadata_len
            {
                return Err(PyValueError::new_err(
                    "constraint metadata vectors must have identical lengths",
                ));
            }
            constraint_labels
                .into_iter()
                .zip(constraint_indices)
                .zip(constraint_rows)
                .zip(constraint_roles)
                .map(|(((label, constraint_index), row), role)| {
                    // Preserve the canonical role directly at the compiler
                    // boundary; equality rows must not be treated as bounds.
                    let side = match role.as_str() {
                        "equality" => compiler_core::ConstraintSide::Equality,
                        "upper" => compiler_core::ConstraintSide::Upper,
                        invalid => {
                            return Err(PyValueError::new_err(format!(
                                "constraint role must be 'equality' or 'upper', got {invalid:?}"
                            )));
                        }
                    };
                    Ok(compiler_core::ConstraintOutputMetadata {
                        label,
                        constraint_index,
                        row,
                        side,
                    })
                })
                .collect::<PyResult<Vec<_>>>()?
        };
        let import_info = if _take_ownership {
            dag.import_info.take()
        } else {
            dag.import_info.clone()
        };
        let owned = if _take_ownership {
            dag.dag
                .take()
                .ok_or_else(|| artifact_error("TypedDag ownership was transferred"))?
        } else {
            dag.dag_ref()?.clone()
        };
        let direct_output_nodes = match direct_output_nodes {
            Some(nodes) => nodes,
            None => {
                let cost = owned
                    .outputs
                    .iter()
                    .find(|output| output.label == cost_output)
                    .ok_or_else(|| {
                        artifact_error("MathematicalProgram cost output is absent from its DAG")
                    })?;
                std::iter::once(cost.node)
                    .chain(decision_inputs.iter().copied())
                    .collect()
            }
        };
        Ok(Self {
            program: compiler_core::PrivateQpProgram {
                dag: owned,
                declaration: compiler_core::MathematicalProgramDeclaration {
                    decision_inputs,
                    parameter_inputs,
                    cost_output,
                    constraint_metadata,
                },
                direct_output_nodes,
                settings: settings.map(|settings| settings.settings.clone()),
            },
            ordinary_callees: Vec::new(),
            composition_callee_targets: None,
            import_info,
            source_info: None,
        })
    }
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let info = self
            .import_info
            .as_ref()
            .map_or_else(|| Ok(PyDict::new(py)), |info| info.render(py))?;
        if let Some(source) = &self.source_info {
            source.render(py, info)
        } else {
            info.set_item("source_info", py.None())?;
            info.set_item("decision_inputs", &self.program.declaration.decision_inputs)?;
            info.set_item(
                "parameter_inputs",
                &self.program.declaration.parameter_inputs,
            )?;
            info.set_item("direct_output_nodes", &self.program.direct_output_nodes)?;
            Ok(info)
        }
    }
    #[pyo3(signature = (profile="standard", settings=None))]
    fn compile(
        &self,
        py: Python<'_>,
        profile: &str,
        settings: Option<PyRef<'_, PyQpSettings>>,
    ) -> PyResult<PyCompiledArtifact> {
        let profile = selected_profile(Some(profile))?;
        let settings = settings.map(|settings| settings.settings.clone());
        let (artifact, diagnostics) = py
            .allow_threads(|| {
                if let Some(settings) = settings {
                    compiler_core::compile_qp_program_with_settings_profiled(
                        &self.program,
                        &self.ordinary_callees,
                        settings,
                        profile,
                    )
                } else {
                    compiler_core::compile_qp_program_profiled(
                        &self.program,
                        &self.ordinary_callees,
                        EmbeddedQpSettings::default(),
                        profile,
                    )
                }
            })
            .map_err(artifact_error)?;
        py_artifact(artifact, Some(diagnostics))
    }
}
