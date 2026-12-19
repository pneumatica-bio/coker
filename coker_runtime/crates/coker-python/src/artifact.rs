//! External loading and validation are separate from workspace binding.
use crate::{buffers, errors::load_error};
use coker_bytecode::{CompiledArtifact, LoadedArtifact};
use coker_python_common::{artifact::PyLoadedArtifact, inspection};
use pyo3::{
    prelude::*,
    types::{PyBytes, PyDict},
};
use std::sync::Arc;

/// Immutable validity proof retained by every runtime bound from this token.
#[pyclass(frozen, name = "ValidatedArtifact")]
pub(crate) struct PyValidatedArtifact {
    pub(crate) artifact: Arc<CompiledArtifact>,
}

#[pymethods]
impl PyValidatedArtifact {
    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, self.artifact.as_bytes())
    }

    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        inspection::render(py, self.artifact.validated())
    }
}

#[pyfunction]
fn load_artifact(py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<PyLoadedArtifact> {
    let source = buffers::acquire::<u8>(py, data, "artifact", 0)?;
    buffers::check(py, &source, "artifact", 0, None, false)?;
    Ok(PyLoadedArtifact::from_snapshot(LoadedArtifact::from_bytes(
        buffers::readable(&source),
    )))
}

#[pyfunction]
fn validate_artifact(
    py: Python<'_>,
    mut loaded: PyRefMut<'_, PyLoadedArtifact>,
) -> PyResult<PyValidatedArtifact> {
    let artifact = loaded
        .take()?
        .validate()
        .map_err(|error| load_error(py, error))?;
    Ok(PyValidatedArtifact {
        artifact: Arc::new(artifact),
    })
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyLoadedArtifact>()?;
    module.add_class::<PyValidatedArtifact>()?;
    module.add_function(wrap_pyfunction!(load_artifact, module)?)?;
    module.add_function(wrap_pyfunction!(validate_artifact, module)?)?;
    Ok(())
}
