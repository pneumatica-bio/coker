use coker_bytecode::{ArtifactLoadError, ArtifactValidationKind};
use coker_python_common::errors as host_errors;
use coker_runtime_lib::{BindError as NativeBindError, ExecuteError as NativeExecuteError};
use pyo3::{create_exception, exceptions::PyValueError, prelude::*};

create_exception!(coker_runtime, LoadError, PyValueError);
create_exception!(coker_runtime, BindError, PyValueError);
create_exception!(coker_runtime, ExecuteError, PyValueError);

pub(crate) fn error(
    py: Python<'_>,
    class: u8,
    kind: &str,
    message: impl Into<String>,
    expected: Option<usize>,
    actual: Option<usize>,
) -> PyErr {
    let message = message.into();
    let err = match class {
        0 => LoadError::new_err(message),
        1 => BindError::new_err(message),
        _ => ExecuteError::new_err(message),
    };
    host_errors::set_fields(err.value(py).as_any(), kind, expected, actual)
        .expect("exception boundary fields");
    err
}

pub(crate) fn load_error(py: Python<'_>, value: ArtifactLoadError) -> PyErr {
    let (kind, expected, actual) = match &value {
        ArtifactLoadError::TruncatedHeader { expected, actual } => {
            ("truncated_header", Some(*expected), Some(*actual))
        }
        ArtifactLoadError::UnsupportedFormat { .. } => ("unsupported_format", None, None),
        ArtifactLoadError::UnsupportedVersion {
            expected, found, ..
        } => (
            "unsupported_version",
            Some(*expected as usize),
            Some(*found as usize),
        ),
        ArtifactLoadError::Header { source, .. } => {
            use coker_bytecode::BytecodeHeaderError;
            let (expected, actual) = match source {
                BytecodeHeaderError::PayloadAlignmentTooSmall { minimum, actual } => {
                    (Some(*minimum), Some(*actual))
                }
                BytecodeHeaderError::PayloadTooShort { expected, actual }
                | BytecodeHeaderError::PayloadMisaligned { expected, actual } => {
                    (Some(*expected), Some(*actual))
                }
                BytecodeHeaderError::InvalidPayloadAlignment { actual }
                | BytecodeHeaderError::UnsupportedVersion { found: actual } => {
                    (None, Some(*actual as usize))
                }
                BytecodeHeaderError::TooShort | BytecodeHeaderError::MagicMismatch => (None, None),
            };
            ("header", expected, actual)
        }
        ArtifactLoadError::ArchiveStructure { .. } => ("archive_structure", None, None),
        ArtifactLoadError::Semantics { kind, .. } => (
            match kind {
                ArtifactValidationKind::Ordinary => "ordinary",
                ArtifactValidationKind::QpPlan => "qp_plan",
                ArtifactValidationKind::AutodiffLayout => "autodiff_layout",
            },
            None,
            None,
        ),
        ArtifactLoadError::QpExecutionCapacity {
            source: coker_bytecode::QpExecutionCapacityError::ResourceLimit { required, maximum },
        } => ("qp_plan", Some(*maximum as usize), Some(*required as usize)),
        ArtifactLoadError::QpExecutionCapacity { .. } => ("qp_plan", None, None),
        ArtifactLoadError::QpExecutionCapacityMismatch { encoded, computed } => {
            ("qp_plan", Some(*computed as usize), Some(*encoded as usize))
        }
        ArtifactLoadError::Io(_) => ("io", None, None),
    };
    let err = error(py, 0, kind, value.to_string(), expected, actual);
    if let ArtifactLoadError::Semantics {
        executable_id,
        layer_index,
        ..
    } = value
    {
        err.value(py)
            .setattr("executable_id", executable_id)
            .expect("exception executable identity");
        err.value(py)
            .setattr("layer_index", layer_index)
            .expect("exception layer identity");
    }
    err
}

pub(crate) fn bind_error(py: Python<'_>, value: NativeBindError) -> PyErr {
    let (kind, expected, actual) = host_errors::bind_fields(&value);
    error(py, 1, kind, value.to_string(), expected, actual)
}

pub(crate) fn execute_error(py: Python<'_>, value: NativeExecuteError) -> PyErr {
    if let NativeExecuteError::QpOutcome { failure } = &value {
        return super::canonical::qp_outcome_error(
            py,
            failure.to_execution_profile(),
            core::slice::from_ref(&failure.first_failure),
        )
        .unwrap_or_else(|error| error);
    }
    let (kind, expected, actual) = host_errors::execute_fields(&value);
    let err = error(py, 2, kind, value.to_string(), expected, actual);
    host_errors::set_execute_identity(err.value(py).as_any(), &value)
        .expect("exception execution identity");
    err
}
