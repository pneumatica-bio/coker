#![no_std]

#[cfg(any(test, feature = "test-support"))]
#[macro_use]
extern crate std;
use coker_qp::QpSolveStatus;

#[cfg(test)]
mod allocation_test_support;
#[cfg(test)]
#[global_allocator]
static TEST_ALLOCATOR: allocation_test_support::TrackingAllocator =
    allocation_test_support::TrackingAllocator;
mod math;
mod module;
mod qp;
#[cfg(test)]
mod tests;
pub use module::{
    BindError, ExecuteError, ExecutionProfile, InstanceState, LayerHistogram, Module,
    ModuleBuilder, QpDiagnostic, QpFailure,
};

/// Size and alignment of the fixed embedded direct-QP state header.
///
/// This excludes the variable-length tail of retained inequality row scales.
/// Compiler workspace planning reserves the complete region using
/// [`coker_bytecode::QpStateStorage::required_byte_len`]; the runtime owns its
/// initialization and execution.
pub fn direct_qp_state_layout() -> (usize, usize) {
    qp::direct_state_layout()
}

#[cfg(feature = "test-support")]
pub mod test_support {
    use std::cell::RefCell;
    use std::vec::Vec;

    /// Actual selected QP state after initialization, before its first predictor.
    #[derive(Debug, PartialEq)]
    pub struct EmbeddedQpEntrySnapshot {
        pub primal: Vec<f32>,
        /// Canonical equality multipliers followed by inequality multipliers.
        pub dual: Vec<f32>,
        pub warm_initialized: bool,
    }

    #[derive(Debug, PartialEq, Eq, thiserror::Error)]
    pub enum EmbeddedQpEntryCaptureError {
        #[error("selected embedded QP layer at address {layer_address:#x} was not executed")]
        SelectedLayerNotExecuted { layer_address: usize },
    }

    struct EntryCapture {
        layer_address: usize,
        snapshot: Option<EmbeddedQpEntrySnapshot>,
    }

    thread_local! {
        static ENTRY_CAPTURE: RefCell<Option<EntryCapture>> = const { RefCell::new(None) };
    }

    struct EntryCaptureGuard(Option<EntryCapture>);

    impl Drop for EntryCaptureGuard {
        fn drop(&mut self) {
            ENTRY_CAPTURE.with(|slot| *slot.borrow_mut() = self.0.take());
        }
    }

    /// Captures the first actual entry of one immutable archived QP layer.
    ///
    /// Obtain `layer_address` from the validated `ArchivedQpLayer` before calling
    /// this helper. It is compared as an identity only and is never dereferenced.
    /// The artifact must remain at that address throughout `execute`.
    /// The wrapped result is returned even if no selected solver entry occurs;
    /// early admission/numeric failures therefore produce an explicit capture
    /// error, not a fabricated snapshot. Only an armed matching capture allocates.
    /// Nested scopes suspend and restore their outer capture, including on panic.
    pub fn with_embedded_qp_entry<T>(
        layer_address: usize,
        execute: impl FnOnce() -> T,
    ) -> (
        T,
        Result<EmbeddedQpEntrySnapshot, EmbeddedQpEntryCaptureError>,
    ) {
        let guard = EntryCaptureGuard(ENTRY_CAPTURE.with(|slot| {
            slot.replace(Some(EntryCapture {
                layer_address,
                snapshot: None,
            }))
        }));
        let result = execute();
        let snapshot = ENTRY_CAPTURE
            .with(|slot| {
                slot.borrow_mut()
                    .as_mut()
                    .and_then(|capture| capture.snapshot.take())
            })
            .ok_or(EmbeddedQpEntryCaptureError::SelectedLayerNotExecuted { layer_address });
        drop(guard);
        (result, snapshot)
    }

    pub(crate) fn observe_embedded_qp_entry(
        layer_address: usize,
        primal: &[f32],
        equality_dual: &[f32],
        inequality_dual: &[f32],
        warm_initialized: bool,
    ) {
        ENTRY_CAPTURE.with(|slot| {
            let mut slot = slot.borrow_mut();
            let Some(capture) = slot.as_mut() else {
                return;
            };
            if capture.layer_address != layer_address || capture.snapshot.is_some() {
                return;
            }
            let mut dual = Vec::with_capacity(equality_dual.len() + inequality_dual.len());
            dual.extend_from_slice(equality_dual);
            dual.extend_from_slice(inequality_dual);
            capture.snapshot = Some(EmbeddedQpEntrySnapshot {
                primal: primal.to_vec(),
                dual,
                warm_initialized,
            });
        });
    }

    /// Observes the actual embedded-QP initialization boundary before its
    /// first predictor. Duals are equality multipliers followed by active
    /// inequality multipliers, not the solver's auxiliary combined-dual tail.
    ///
    /// Expected vectors are copied before `execute`; comparisons inside core
    /// execution allocate nothing. Returned booleans are
    /// `(primal_matches, canonical_dual_matches, actual_retained_warm_start)`.
    pub fn with_expected_embedded_warm_start<T>(
        primal: &[f32],
        dual: &[f32],
        execute: impl FnOnce() -> T,
    ) -> (T, (bool, bool, bool)) {
        crate::qp::with_expected_warm_start(primal, dual, execute)
    }
}
use thiserror::Error;

#[derive(Debug, Error)]
pub enum RuntimeError {
    #[error("bytecode error: {0}")]
    Bytecode(#[from] coker_bytecode::BytecodeError),
    #[error("input count mismatch: expected {expected}, got {actual}")]
    InputCountMismatch { expected: usize, actual: usize },
    #[error("input {index} size mismatch: expected {expected}, got {actual}")]
    InputSizeMismatch {
        index: usize,
        expected: usize,
        actual: usize,
    },
    #[error("output buffer size mismatch: expected {expected}, got {actual}")]
    OutputBufferSizeMismatch { expected: usize, actual: usize },
    #[error("workspace buffer too small: expected at least {expected}, got {actual}")]
    WorkspaceTooSmall { expected: usize, actual: usize },
    #[error("program validation failed: {0}")]
    Validation(&'static str),
    #[error("program validation failed: {context} {problem}")]
    ValidationContext {
        context: &'static str,
        problem: &'static str,
    },
    #[error("program validation failed: {field} {problem}")]
    ValidationField {
        field: &'static str,
        problem: &'static str,
    },
    #[error("program validation failed: missing function_id {function_id}")]
    MissingFunction { function_id: u16 },
    #[error("program validation failed: missing QP function_id {function_id}")]
    MissingQpFunction { function_id: u16 },
    #[error("QP solver {operation} failed with status {status}")]
    QpSolverStatus {
        operation: &'static str,
        status: QpSolveStatus,
    },
    #[error("QP solver error: {0}")]
    QpSolver(&'static str),
    #[error(
        "embedded QP buffers overlap, have an invalid range, or do not match the solver layout"
    )]
    EmbeddedQpBuffersInvalid,
    #[error("embedded QP workspace overlaps or does not match the validated archive")]
    EmbeddedQpWorkspaceInvalid,
    #[error("embedded QP evaluator produced non-finite coefficients or invalid bounds")]
    EmbeddedQpNumericInvalid,
    #[error(
        "embedded QP CSC descriptor mismatch: P nzmax {p_nzmax}, terminal {p_terminal}, submitted {p_submitted}; A nzmax {a_nzmax}, terminal {a_terminal}, submitted {a_submitted}"
    )]
    EmbeddedQpCscDescriptor {
        p_nzmax: i32,
        p_terminal: i32,
        p_submitted: usize,
        a_nzmax: i32,
        a_terminal: i32,
        a_submitted: usize,
    },
    #[error(
        "embedded QP update_data_mat failed with status {status}: P nzmax {p_nzmax}, terminal {p_terminal}, submitted {p_submitted}; A nzmax {a_nzmax}, terminal {a_terminal}, submitted {a_submitted}"
    )]
    EmbeddedQpCscUpdate {
        status: i32,
        p_nzmax: i32,
        p_terminal: i32,
        p_submitted: usize,
        a_nzmax: i32,
        a_terminal: i32,
        a_submitted: usize,
    },
    #[error("embedded QP ABI {operation} failed with status {status}")]
    EmbeddedQpAbi {
        operation: &'static str,
        status: i32,
    },
}
