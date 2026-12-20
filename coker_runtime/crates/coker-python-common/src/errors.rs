use coker_runtime::{BindError, ExecuteError};
use pyo3::prelude::*;

pub fn bind_fields(error: &BindError) -> (&'static str, Option<usize>, Option<usize>) {
    match error {
        BindError::WorkspaceTooSmall { expected, actual } => {
            ("workspace_too_small", Some(*expected), Some(*actual))
        }
        BindError::WorkspaceMisaligned { required } => {
            ("workspace_misaligned", Some(*required), None)
        }
        BindError::QpInitialization => ("qp_initialization", None, None),
        BindError::UnsupportedProfile => ("unsupported_profile", None, None),
        BindError::InstanceIdentity => ("instance_identity", None, None),
    }
}

pub fn execute_fields(error: &ExecuteError) -> (&'static str, Option<usize>, Option<usize>) {
    match error {
        ExecuteError::InputLength { expected, actual } => {
            ("input_length", Some(*expected), Some(*actual))
        }
        ExecuteError::OutputLength { expected, actual } => {
            ("output_length", Some(*expected), Some(*actual))
        }
        ExecuteError::TangentLength { expected, actual } => {
            ("tangent_length", Some(*expected), Some(*actual))
        }
        ExecuteError::DiagnosticsLength { expected, actual } => {
            ("diagnostics_length", Some(*expected), Some(*actual))
        }
        ExecuteError::StandardArtifact => ("standard_artifact", None, None),
        ExecuteError::AutodiffWorkspaceUnavailable => {
            ("autodiff_workspace_unavailable", None, None)
        }
        ExecuteError::AutodiffDomain => ("autodiff_domain", None, None),
        ExecuteError::WorkspaceExhausted => ("workspace_exhausted", None, None),
        ExecuteError::Qp => ("qp", None, None),
        ExecuteError::QpOutcome { .. } => ("qp_outcome", None, None),
        ExecuteError::QpOperation { .. } => ("qp_operation", None, None),
        ExecuteError::RetainedPrimalUnavailable => ("retained_primal_unavailable", None, None),
    }
}

pub fn set_fields(
    exception: &Bound<'_, PyAny>,
    kind: &str,
    expected: Option<usize>,
    actual: Option<usize>,
) -> PyResult<()> {
    exception.setattr("kind", kind)?;
    exception.setattr("expected", expected)?;
    exception.setattr("actual", actual)
}

pub fn set_execute_identity(exception: &Bound<'_, PyAny>, error: &ExecuteError) -> PyResult<()> {
    if let ExecuteError::QpOperation {
        executable_id,
        layer_index,
        ..
    } = error
    {
        exception.setattr("executable_id", executable_id)?;
        exception.setattr("layer_index", layer_index)?;
        exception.setattr("output_valid", false)?;
    }
    Ok(())
}
