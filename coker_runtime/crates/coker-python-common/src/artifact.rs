//! Snapshot ownership shared as source, not as cross-extension Python identity.
use coker_bytecode::LoadedArtifact;
use pyo3::{
    buffer::PyBuffer,
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::PyBytes,
};

/// Each extension registers its own local class and consumes its own instances.
#[pyclass(name = "LoadedArtifact")]
pub struct PyLoadedArtifact {
    artifact: Option<LoadedArtifact>,
}

impl PyLoadedArtifact {
    pub fn from_snapshot(artifact: LoadedArtifact) -> Self {
        Self {
            artifact: Some(artifact),
        }
    }
    pub fn load(data: &Bound<'_, PyAny>) -> PyResult<Self> {
        let source = PyBuffer::<u8>::get(data)?;
        crate::buffers::check(&source, None, false).map_err(|failure| {
            PyTypeError::new_err(format!("invalid artifact buffer: {failure:?}"))
        })?;
        Ok(Self::from_snapshot(LoadedArtifact::from_bytes(
            crate::buffers::readable(&source),
        )))
    }

    /// Moves the snapshot to the validator, without copying its allocation.
    pub fn take(&mut self) -> PyResult<LoadedArtifact> {
        self.artifact.take().ok_or_else(|| {
            PyValueError::new_err("loaded artifact has already been consumed by validation")
        })
    }
}

#[pymethods]
impl PyLoadedArtifact {
    fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let artifact = self.artifact.as_ref().ok_or_else(|| {
            PyValueError::new_err("loaded artifact has already been consumed by validation")
        })?;
        Ok(PyBytes::new(py, artifact.as_bytes()))
    }
}
