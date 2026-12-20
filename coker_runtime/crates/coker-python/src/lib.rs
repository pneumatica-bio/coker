#![cfg(feature = "std")]

mod artifact;
mod buffers;
mod canonical;
mod errors;

use canonical::{
    PyFarkasCertificateDiagnostics, PyQpExecutionInfo, PyQpSolveOutcome, PyRuntimeModule,
};
use pyo3::prelude::*;

/// Python bindings for the canonical bytecode module runtime.
#[pymodule]
fn coker_runtime(module: &Bound<'_, PyModule>) -> PyResult<()> {
    artifact::register(module)?;
    module.add_class::<PyRuntimeModule>()?;
    module.add_class::<PyQpSolveOutcome>()?;
    module.add_class::<PyFarkasCertificateDiagnostics>()?;
    module.add_class::<PyQpExecutionInfo>()?;
    module.add("LoadError", module.py().get_type::<errors::LoadError>())?;
    module.add("BindError", module.py().get_type::<errors::BindError>())?;
    module.add(
        "ExecuteError",
        module.py().get_type::<errors::ExecuteError>(),
    )?;
    Ok(())
}
