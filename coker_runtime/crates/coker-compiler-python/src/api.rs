//! Python import and compilation entry points for independently owned native IR.
use crate::artifact::{py_artifact, PyCompiledArtifact};
use crate::dag::PyTypedDag;
use crate::qp::{PyMathematicalProgram, PyQpSettings};
use crate::{artifact_error, compiler_core, frontend};
use coker_bytecode::{BytecodeProfile, EmbeddedQpSettings};
use pyo3::{prelude::*, types::PyDict};

/// Snapshot a Coker QP directly into independently owned native source IR.
#[pyfunction(signature = (cost, constraints, parameters, outputs, *, settings=None))]
pub(super) fn import_qp<'py>(
    py: Python<'py>,
    cost: &Bound<'py, PyAny>,
    constraints: &Bound<'py, PyAny>,
    parameters: &Bound<'py, PyAny>,
    outputs: &Bound<'py, PyAny>,
    settings: Option<PyRef<'_, PyQpSettings>>,
) -> PyResult<PyMathematicalProgram> {
    let settings = settings
        .map(|settings| settings.settings.clone())
        .unwrap_or_default();
    frontend::qp::import(py, cost, constraints, parameters, outputs, settings)
}

/// Imports a single ordinary graph into independently owned Rust data.
#[pyfunction(signature = (function, *, output_labels=None, bound_functions=None))]
pub(super) fn import_function<'py>(
    py: Python<'py>,
    function: &Bound<'py, PyAny>,
    output_labels: Option<Vec<String>>,
    bound_functions: Option<&Bound<'py, PyDict>>,
) -> PyResult<PyTypedDag> {
    let mut module = frontend::import(py, function, output_labels, bound_functions)?;
    if module.dags.len() != 1 || !module.private.is_empty() {
        return Err(artifact_error(
            "nested ordinary or private calls require import_module",
        ));
    }
    Ok(PyTypedDag::imported(module.dags.remove(0)))
}

/// Imports reachable ordinary and private programs in root-first ABI order.
///
/// Function-valued arguments are resolved statically, including nested BIND
/// captures. Compatible callable bindings share ordinary targets; numeric
/// captures become hidden callee inputs without changing the root numeric ABI.
/// `bound_functions` supplies root bindings only, by input name or source index.
#[pyfunction(signature = (function, *, output_labels=None, bound_functions=None))]
pub(super) fn import_module<'py>(
    py: Python<'py>,
    function: &Bound<'py, PyAny>,
    output_labels: Option<Vec<String>>,
    bound_functions: Option<&Bound<'py, PyDict>>,
) -> PyResult<(
    Bound<'py, pyo3::types::PyTuple>,
    Bound<'py, pyo3::types::PyTuple>,
)> {
    let module = frontend::import(py, function, output_labels, bound_functions)?;
    // Returned programs own a local ordinary closure for standalone reuse; the
    // saved target map lets this same module reuse its existing ordinary DAGs.
    let programs = module
        .private
        .into_iter()
        .map(|mut program| {
            let (ordinary_callees, targets) =
                frontend::isolate_qp_callees(&mut program, &module.dags)?;
            Py::new(
                py,
                PyMathematicalProgram {
                    program,
                    ordinary_callees,
                    composition_callee_targets: Some(targets),
                    import_info: None,
                    source_info: None,
                },
            )
        })
        .collect::<PyResult<Vec<_>>>()?;
    let dags = module
        .dags
        .into_iter()
        .map(|dag| Py::new(py, PyTypedDag::imported(dag)))
        .collect::<PyResult<Vec<_>>>()?;
    Ok((
        pyo3::types::PyTuple::new(py, dags)?,
        pyo3::types::PyTuple::new(py, programs)?,
    ))
}

pub(super) fn selected_profile(profile: Option<&str>) -> PyResult<BytecodeProfile> {
    match profile.unwrap_or("standard") {
        "standard" => Ok(BytecodeProfile::Standard),
        "autodiff" => Ok(BytecodeProfile::Autodiff),
        value => Err(artifact_error(format!(
            "unsupported bytecode profile {value:?}; expected \"standard\" or \"autodiff\""
        ))),
    }
}

fn compile_composition(
    py: Python<'_>,
    composition: compiler_core::ModuleComposition,
    warm_start: Option<bool>,
    max_iter: Option<u32>,
    profile: Option<&str>,
) -> PyResult<PyCompiledArtifact> {
    let profile = selected_profile(profile)?;
    let mut settings = EmbeddedQpSettings::default();
    if let Some(value) = warm_start {
        settings.warm_start = value;
    }
    if let Some(value) = max_iter {
        settings.max_iterations = value;
    }
    let (artifact, diagnostics) = py
        .allow_threads(move || {
            compiler_core::compile_module_composition_profiled(&composition, settings, profile)
        })
        .map_err(artifact_error)?;
    py_artifact(artifact, Some(diagnostics))
}

/// Imports once, then compiles without Python objects, callbacks or DAG copies.
#[pyfunction(signature = (function, *, output_labels=None, bound_functions=None, warm_start=None, max_iter=None, profile=None))]
pub(super) fn compile_function<'py>(
    py: Python<'py>,
    function: &Bound<'py, PyAny>,
    output_labels: Option<Vec<String>>,
    bound_functions: Option<&Bound<'py, PyDict>>,
    warm_start: Option<bool>,
    max_iter: Option<u32>,
    profile: Option<&str>,
) -> PyResult<PyCompiledArtifact> {
    let module = frontend::import(py, function, output_labels, bound_functions)?;
    compile_composition(py, module.into_composition(), warm_start, max_iter, profile)
}

/// Compiles reusable manual/imported DAGs, retaining their Python owners.
#[pyfunction]
pub(super) fn compile_module(
    py: Python<'_>,
    dags: Vec<PyRef<'_, PyTypedDag>>,
) -> PyResult<PyCompiledArtifact> {
    compile_module_composition(py, dags, Vec::new(), None, None, None)
}

/// Compiles reusable owned IR with real diagnostics for the selected profile.
#[pyfunction(signature = (dags, qp_programs, warm_start=None, max_iter=None, profile=None))]
pub(super) fn compile_module_composition(
    py: Python<'_>,
    dags: Vec<PyRef<'_, PyTypedDag>>,
    qp_programs: Vec<PyRef<'_, PyMathematicalProgram>>,
    warm_start: Option<bool>,
    max_iter: Option<u32>,
    profile: Option<&str>,
) -> PyResult<PyCompiledArtifact> {
    let mut ordinary_programs = dags
        .iter()
        .map(|dag| dag.dag_ref().cloned())
        .collect::<PyResult<Vec<_>>>()?;
    let original_count = ordinary_programs.len();
    let mut programs = Vec::with_capacity(qp_programs.len());
    for qp in &qp_programs {
        let mut program = qp.program.clone();
        if let Some(targets) = &qp.composition_callee_targets {
            for (operation, target) in program
                .dag
                .operations
                .iter()
                .zip(&mut program.dag.function_references)
            {
                if matches!(operation, compiler_core::typed_dag::OperationTag::Evaluate) {
                    *target = *targets.get(*target as usize).ok_or_else(|| {
                        artifact_error("QP callee target is outside its owned namespace")
                    })?;
                }
            }
        } else if !qp.ordinary_callees.is_empty() {
            let base = ordinary_programs.len();
            frontend::rebase_ordinary_references(&mut program.dag, base)?;
            for callee in &qp.ordinary_callees {
                let mut callee = callee.clone();
                frontend::rebase_ordinary_references(&mut callee, base)?;
                ordinary_programs.push(callee);
            }
        }
        programs.push(program);
    }
    let added = u32::try_from(ordinary_programs.len() - original_count)
        .map_err(|_| artifact_error("program count exceeds u32"))?;
    for dag in &mut ordinary_programs[..original_count] {
        for (operation, target) in dag.operations.iter().zip(&mut dag.function_references) {
            if matches!(operation, compiler_core::typed_dag::OperationTag::Evaluate)
                && *target as usize >= original_count
            {
                *target = target
                    .checked_add(added)
                    .ok_or_else(|| artifact_error("program reference exceeds u32"))?;
            }
        }
    }
    compile_composition(
        py,
        compiler_core::ModuleComposition {
            ordinary_programs,
            qp_programs: programs,
        },
        warm_start,
        max_iter,
        profile,
    )
}
