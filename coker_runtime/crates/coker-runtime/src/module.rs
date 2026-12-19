use core::{mem::size_of, slice};

#[cfg(not(feature = "autodiff"))]
use coker_bytecode::BytecodeProfile;
#[cfg(feature = "autodiff")]
use coker_bytecode::{bind_autodiff_module, ArchivedAutodiffLayout};
use coker_bytecode::{
    bind_module, ArchivedBytecodeModule, ArchivedLayer, ArchivedProgram, ValidatedArtifact,
};
use coker_qp::{FarkasCertificateReport, QpSolveStatus};
use thiserror::Error;

#[cfg(feature = "autodiff")]
mod autodiff;
mod execute;

struct ProfileState<'a> {
    clock: &'a mut dyn FnMut() -> u64,
    report: ExecutionProfile,
}

impl ProfileState<'_> {
    fn start(&mut self) -> u64 {
        (self.clock)()
    }

    fn add_output(&mut self, start: u64) {
        self.report.output_materialization += (self.clock)().saturating_sub(start);
    }
}

#[derive(Clone, Copy)]
struct QpStorage {
    base: *mut u8,
    diagnostics: *mut QpDiagnostic,
    capacity: usize,
    report: *mut ExecutionProfile,
    record_layers: bool,
    allow_unsolved: bool,
}

impl QpStorage {
    #[cfg(feature = "autodiff")]
    fn strict(base: *mut u8, report: &mut ExecutionProfile) -> Self {
        Self {
            base,
            diagnostics: core::ptr::null_mut(),
            capacity: 0,
            report,
            record_layers: false,
            allow_unsolved: false,
        }
    }

    fn record_layer(self, layer: &ArchivedLayer) {
        if self.record_layers {
            // SAFETY: the caller owns this report for the complete traversal.
            unsafe {
                (*self.report).layers.record(layer);
            }
        }
    }

    fn outcome(self, diagnostic: QpDiagnostic) -> ExecuteError {
        // SAFETY: the execution caller owns this report throughout traversal.
        let report = unsafe { &*self.report };
        ExecuteError::QpOutcome {
            failure: QpFailure {
                first_failure: diagnostic,
                qp_count: report.qp_count,
                failed_qps: report.failed_qps,
            },
        }
    }

    fn record(self, diagnostic: QpDiagnostic) -> Result<(), ExecuteError> {
        // SAFETY: the execution caller owns report and diagnostics throughout traversal.
        let report = unsafe { &mut *self.report };
        if !self.diagnostics.is_null() {
            if report.qp_count >= self.capacity {
                return Err(ExecuteError::DiagnosticsLength {
                    expected: report.qp_count.saturating_add(1),
                    actual: self.capacity,
                });
            }
            unsafe {
                self.diagnostics.add(report.qp_count).write(diagnostic);
            }
        }
        report.qp_count += 1;
        let failed = diagnostic.status != QpSolveStatus::Solved;
        if failed {
            report.failed_qps += 1;
        }
        if report.failed_qps == 0 || (failed && report.failed_qps == 1) {
            report.qp_status = diagnostic.status;
            report.qp_iterations = diagnostic.iterations;
            report.qp_primal_residual = diagnostic.primal_residual;
            report.qp_dual_residual = diagnostic.dual_residual;
            report.qp_certificate = diagnostic.certificate;
        }
        report.output_valid = report.failed_qps == 0;
        Ok(())
    }
}

/// One executed QP occurrence, in execution order (including repeated calls).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct QpDiagnostic {
    pub executable_id: u16,
    pub layer_index: usize,
    pub status: QpSolveStatus,
    pub iterations: i32,
    pub primal_residual: f32,
    pub dual_residual: f32,
    pub certificate: Option<FarkasCertificateReport>,
    /// Only a solved QP produces a usable solution.
    pub output_valid: bool,
}

/// Compact, owned summary of a strict QP failure, with no allocation or timing state.
///
/// Complete ordered occurrences remain in the caller's diagnostic buffer for
/// [`Module::execute_strict_diagnosed`]. Ordinary execution stops at the first
/// failure, so its counts include only QPs actually executed before returning.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QpFailure {
    pub first_failure: QpDiagnostic,
    pub qp_count: usize,
    pub failed_qps: usize,
}

impl QpFailure {
    /// Builds the selected failure's aggregate host report without executing again.
    ///
    /// Timing buckets and the layer histogram are not retained in a strict error
    /// and are zero. Use diagnosed/profiled execution for the full traversal report.
    pub fn to_execution_profile(self) -> ExecutionProfile {
        let diagnostic = self.first_failure;
        ExecutionProfile {
            qp_status: diagnostic.status,
            qp_iterations: diagnostic.iterations,
            qp_primal_residual: diagnostic.primal_residual,
            qp_dual_residual: diagnostic.dual_residual,
            qp_certificate: diagnostic.certificate,
            qp_count: self.qp_count,
            failed_qps: self.failed_qps,
            output_valid: diagnostic.output_valid,
            ..ExecutionProfile::default()
        }
    }
}

/// Errors reported while binding immutable bytecode to caller-owned workspace.
#[derive(Debug, Error)]
pub enum BindError {
    /// The supplied workspace does not meet the bytecode module's size requirement.
    #[error("workspace buffer too small: expected at least {expected} bytes, got {actual}")]
    WorkspaceTooSmall { expected: usize, actual: usize },
    /// The embedded QP state could not be initialized in caller workspace.
    #[error("QP state initialization failed")]
    QpInitialization,
    /// The supplied workspace base address does not meet the module alignment requirement.
    #[error("workspace buffer is not aligned to {required} bytes")]
    WorkspaceMisaligned { required: usize },
    #[error("this runtime was built without support for the autodiff profile")]
    UnsupportedProfile,
    #[error("persistent state must be rebound to the same immutable artifact and workspace")]
    InstanceIdentity,
}

/// Errors reported while executing a bound module.
#[derive(Debug, Error)]
pub enum ExecuteError {
    /// The public input slice does not match the entry program's logical input width.
    #[error("input length mismatch: expected {expected}, got {actual}")]
    InputLength { expected: usize, actual: usize },
    /// The public output slice does not match the entry program's logical output width.
    #[error("output length mismatch: expected {expected}, got {actual}")]
    OutputLength { expected: usize, actual: usize },
    /// A tangent input or output has the wrong width.
    #[cfg(feature = "autodiff")]
    #[error("tangent length mismatch: expected {expected}, got {actual}")]
    TangentLength { expected: usize, actual: usize },
    /// JVP was requested for a compact artifact without autodiff metadata.
    #[cfg(feature = "autodiff")]
    #[error("bytecode artifact does not contain autodiff metadata")]
    StandardArtifact,
    #[error("bytecode profile autodiff region is invalid")]
    AutodiffWorkspaceUnavailable,
    /// A nonlinear operation is outside its differentiable domain.
    #[cfg(feature = "autodiff")]
    #[error("autodiff operation is undefined at the supplied value")]
    AutodiffDomain,
    /// A trusted bytecode module exceeded its declared internal workspace.
    #[error("trusted bytecode module exceeded its workspace")]
    WorkspaceExhausted,
    /// A QP solver operation failed.
    #[error("QP solver failure")]
    Qp,
    #[error(
        "QP {}:{} terminated with {}",
        .failure.first_failure.executable_id,
        .failure.first_failure.layer_index,
        .failure.first_failure.status
    )]
    QpOutcome {
        /// First failure and actual occurrence counts; ordered records stay caller-owned.
        failure: QpFailure,
    },
    #[error("QP {executable_id}:{layer_index} execution failed: {source}")]
    QpOperation {
        executable_id: u16,
        layer_index: usize,
        source: crate::RuntimeError,
    },
    #[error("diagnostics buffer too small: expected at least {expected}, got {actual}")]
    DiagnosticsLength { expected: usize, actual: usize },
    #[cfg(feature = "autodiff")]
    #[error("no valid retained primal is available")]
    RetainedPrimalUnavailable,
}
pub struct ModuleBuilder<'bytes, 'workspace> {
    bytes: &'bytes [u8],
    workspace: Option<&'workspace mut [u8]>,
    #[cfg(feature = "autodiff")]
    autodiff: bool,
}

impl<'bytes, 'workspace> ModuleBuilder<'bytes, 'workspace> {
    /// Starts binding an immutable serialized compact bytecode module.
    pub fn from_bytes(bytes: &'bytes [u8]) -> Self {
        Self {
            bytes,
            workspace: None,
            #[cfg(feature = "autodiff")]
            autodiff: false,
        }
    }

    /// Starts binding an eval-plus-autodiff archive.
    #[cfg(feature = "autodiff")]
    pub fn from_autodiff_bytes(bytes: &'bytes [u8]) -> Self {
        Self {
            bytes,
            workspace: None,
            autodiff: true,
        }
    }

    /// Supplies the opaque backing storage used by the bound module.
    pub fn bind_workspace(mut self, workspace: &'workspace mut [u8]) -> Self {
        self.workspace = Some(workspace);
        self
    }

    /// Maps trusted bytecode and verifies the caller-facing workspace contract.
    ///
    /// # Safety
    ///
    /// The bytecode passed to `from_bytes` or `from_autodiff_bytes` must have
    /// been produced by the matching version of the compiler, remain immutable
    /// for the returned module's lifetime, and preserve archive alignment.
    pub unsafe fn build(self) -> Result<Module<'bytes, 'workspace>, BindError> {
        #[cfg(feature = "autodiff")]
        let autodiff_layout = if self.autodiff {
            // SAFETY: required by `build`'s safety contract.
            let archive = unsafe { bind_autodiff_module(self.bytes) };
            (&archive.module, Some(&archive.layout))
        } else {
            // SAFETY: required by `build`'s safety contract.
            (unsafe { bind_module(self.bytes) }, None)
        };
        #[cfg(feature = "autodiff")]
        let (archive, autodiff_layout) = autodiff_layout;
        #[cfg(not(feature = "autodiff"))]
        // SAFETY: required by `build`'s safety contract.
        let archive = unsafe { bind_module(self.bytes) };
        let workspace = self.workspace.ok_or(BindError::WorkspaceTooSmall {
            expected: archive.workspace.byte_len.to_native() as usize,
            actual: 0,
        })?;
        let ordinary_required = archive.workspace.byte_len.to_native() as usize;
        #[cfg(feature = "autodiff")]
        let required = autodiff_layout
            .as_ref()
            .map_or(ordinary_required, |layout| {
                layout.byte_len.to_native() as usize
            });
        #[cfg(not(feature = "autodiff"))]
        let required = ordinary_required;
        #[cfg(feature = "autodiff")]
        let alignment = autodiff_layout
            .map_or(archive.workspace.alignment.to_native() as usize, |layout| {
                layout.alignment.to_native() as usize
            });
        #[cfg(not(feature = "autodiff"))]
        let alignment = archive.workspace.alignment.to_native() as usize;
        if workspace.len() < required {
            return Err(BindError::WorkspaceTooSmall {
                expected: required,
                actual: workspace.len(),
            });
        }
        if alignment == 0
            || !alignment.is_power_of_two()
            || !(workspace.as_ptr() as usize).is_multiple_of(alignment)
        {
            return Err(BindError::WorkspaceMisaligned {
                required: alignment,
            });
        }
        initialize_workspace(archive, workspace)?;
        // SAFETY: build requires matching, immutable, completely valid bytecode.
        let artifact = unsafe { ValidatedArtifact::from_trusted_bytes(self.bytes) };
        let state = InstanceState::new(artifact, workspace.as_ptr() as usize, workspace.len());
        let scalar_bytes = state.scalar_bytes;
        Ok(Module {
            archive,
            workspace,
            scalar_bytes,
            #[cfg(feature = "autodiff")]
            autodiff_layout,
            state: InstanceStateRef::Owned(state),
        })
    }
}

/// A reusable, allocation-free executor over one mapped bytecode module.
pub struct Module<'bytes, 'workspace> {
    archive: &'bytes ArchivedBytecodeModule,
    workspace: &'workspace mut [u8],
    scalar_bytes: usize,
    #[cfg(feature = "autodiff")]
    autodiff_layout: Option<&'bytes ArchivedAutodiffLayout>,
    state: InstanceStateRef<'workspace>,
}

enum InstanceStateRef<'a> {
    Owned(InstanceState),
    Borrowed(&'a mut InstanceState),
}

impl core::ops::Deref for InstanceStateRef<'_> {
    type Target = InstanceState;
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Owned(state) => state,
            Self::Borrowed(state) => state,
        }
    }
}

impl core::ops::DerefMut for InstanceStateRef<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        match self {
            Self::Owned(state) => state,
            Self::Borrowed(state) => state,
        }
    }
}

/// Typed persistent metadata, separate from externally mutable byte workspace.
///
/// Keep this alongside owned immutable artifact storage and a fixed aligned
/// workspace. Each call borrows all three briefly with [`Self::reborrow`].
/// No borrowed solver objects or pointers are read from untrusted workspace.
pub struct InstanceState {
    artifact: usize,
    workspace: usize,
    workspace_len: usize,
    scalar_bytes: usize,
    diagnostics_capacity: usize,
    output_valid: bool,
    #[cfg(feature = "autodiff")]
    pub(super) retained_primal_valid: bool,
    #[cfg(feature = "autodiff")]
    pub(super) retained_tape_len: usize,
}

impl InstanceState {
    fn new(artifact: ValidatedArtifact<'_>, workspace: usize, workspace_len: usize) -> Self {
        let archive = artifact.module();
        Self {
            artifact: archive as *const _ as usize,
            workspace,
            workspace_len,
            output_valid: false,
            scalar_bytes: scalar_workspace_bytes(archive),
            diagnostics_capacity: artifact.qp_execution_capacity(),
            #[cfg(feature = "autodiff")]
            retained_primal_valid: false,
            #[cfg(feature = "autodiff")]
            retained_tape_len: 0,
        }
    }

    /// Initializes a cold instance without retaining self-referential borrows.
    pub fn bind(artifact: ValidatedArtifact<'_>, workspace: &mut [u8]) -> Result<Self, BindError> {
        let module = Module::from_validated(artifact, workspace)?;
        match module.state {
            InstanceStateRef::Owned(state) => Ok(state),
            InstanceStateRef::Borrowed(_) => unreachable!(),
        }
    }

    /// Borrows a persistent instance for one or more allocation-free operations.
    ///
    /// This is an internal ownership bridge for hosts that own artifact and
    /// workspace separately. Ordinary Rust callers should use `Module::from_validated`.
    ///
    /// # Safety
    ///
    /// The artifact and workspace must remain the same live allocations since
    /// `bind`, with no replacement, relocation or artifact mutation. Serialize
    /// every operation on this state and workspace. If numerical workspace bytes
    /// were externally changed, reset before resuming; bytes contain no Rust enums.
    pub unsafe fn reborrow<'bytes, 'workspace>(
        &'workspace mut self,
        artifact: ValidatedArtifact<'bytes>,
        workspace: &'workspace mut [u8],
    ) -> Result<Module<'bytes, 'workspace>, BindError> {
        validate_workspace(artifact, workspace)?;
        if self.artifact != artifact.module() as *const _ as usize
            || self.workspace != workspace.as_ptr() as usize
            || self.workspace_len != workspace.len()
        {
            return Err(BindError::InstanceIdentity);
        }
        Ok(Module {
            archive: artifact.module(),
            scalar_bytes: self.scalar_bytes,
            workspace,
            state: InstanceStateRef::Borrowed(self),
            #[cfg(feature = "autodiff")]
            autodiff_layout: artifact.autodiff_layout(),
        })
    }

    pub fn output_valid(&self) -> bool {
        self.output_valid
    }

    /// Invalidates public results after host admission fails, without touching
    /// the workspace or retained QP warm state.
    pub fn invalidate_results(&mut self) {
        self.output_valid = false;
        #[cfg(feature = "autodiff")]
        {
            self.retained_primal_valid = false;
            self.retained_tape_len = 0;
        }
    }
}

fn validate_workspace(artifact: ValidatedArtifact<'_>, workspace: &[u8]) -> Result<(), BindError> {
    #[cfg(not(feature = "autodiff"))]
    if artifact.profile() == BytecodeProfile::Autodiff {
        return Err(BindError::UnsupportedProfile);
    }
    let requirements = artifact.workspace_requirements();
    let required = requirements.byte_len as usize;
    let alignment = requirements.alignment as usize;
    if workspace.len() < required {
        return Err(BindError::WorkspaceTooSmall {
            expected: required,
            actual: workspace.len(),
        });
    }
    if alignment == 0
        || !alignment.is_power_of_two()
        || !(workspace.as_ptr() as usize).is_multiple_of(alignment)
    {
        return Err(BindError::WorkspaceMisaligned {
            required: alignment,
        });
    }
    Ok(())
}

fn initialize_workspace(
    archive: &ArchivedBytecodeModule,
    workspace: &mut [u8],
) -> Result<(), BindError> {
    workspace.fill(0);
    for executable in archive.executables.iter() {
        let coker_bytecode::ArchivedExecutable::Program(program) = executable;
        for layer in program.intermediate_layers.iter() {
            let coker_bytecode::ArchivedLayer::Qp(layer) = layer else {
                continue;
            };
            let state_offset = layer.state_region.byte_offset.to_native() as usize;
            let arena_offset = layer.solver_region.byte_offset.to_native() as usize;
            let arena_len = layer.solver_region.byte_len.to_native() as usize;
            let qp_end = [
                state_offset.checked_add(layer.state_region.byte_len.to_native() as usize),
                arena_offset.checked_add(arena_len),
                layer
                    .output_region
                    .byte_offset
                    .to_native()
                    .checked_add(layer.output_region.byte_len.to_native())
                    .map(|v| v as usize),
            ]
            .into_iter()
            .flatten()
            .max()
            .unwrap_or(usize::MAX);
            if qp_end > workspace.len() {
                return Err(BindError::WorkspaceTooSmall {
                    expected: qp_end,
                    actual: workspace.len(),
                });
            }
            unsafe {
                crate::qp::initialize_direct_layer_state(
                    layer,
                    workspace.as_mut_ptr().add(state_offset).cast(),
                    workspace.as_mut_ptr().add(arena_offset),
                    arena_len,
                )
                .map_err(|_| BindError::QpInitialization)?;
            }
        }
    }
    Ok(())
}

/// Deterministic counts of the layer kinds visited by a profiled execution.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LayerHistogram {
    pub bilinear: u32,
    pub residual_bilinear: u32,
    pub gather: u32,
    pub generic: u32,
    pub case_layer: u32,
    pub evaluate: u32,
    pub qp: u32,
}

impl LayerHistogram {
    fn record(&mut self, layer: &ArchivedLayer) {
        match layer {
            ArchivedLayer::Bilinear(_) => self.bilinear += 1,
            ArchivedLayer::ResidualBilinear(_) => self.residual_bilinear += 1,
            ArchivedLayer::Gather(_) => self.gather += 1,
            ArchivedLayer::Generic(_) => self.generic += 1,
            ArchivedLayer::Case(_) => self.case_layer += 1,
            ArchivedLayer::Evaluate(_) => self.evaluate += 1,
            ArchivedLayer::Qp(_) => self.qp += 1,
        }
    }

    /// Returns the total number of layers visited, including called programs.
    pub const fn total(&self) -> u32 {
        self.bilinear
            + self.residual_bilinear
            + self.gather
            + self.generic
            + self.case_layer
            + self.evaluate
            + self.qp
    }
}

/// Phase timing and layer counts collected by [`Module::execute_profiled`].
///
/// Timing values use the units of the supplied clock. The runtime does not
/// select or read a clock itself; this keeps the ordinary [`Module::execute`]
/// path free of timing overhead.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ExecutionProfile {
    pub ordinary_layers: u64,
    pub qp_numeric_update: u64,
    pub qp_solve: u64,
    pub output_materialization: u64,
    /// First non-solved QP status, or the last solved QP when all solved.
    pub qp_status: QpSolveStatus,
    /// Iterations of the QP selected by `qp_status`.
    pub qp_iterations: i32,
    /// Primal residual of the QP selected by `qp_status`.
    pub qp_primal_residual: f32,
    /// Dual residual of the QP selected by `qp_status`.
    pub qp_dual_residual: f32,
    /// Farkas-certificate diagnostics emitted after an exhausted QP solve.
    ///
    /// This is `Some` when the solver ran its post-iteration certificate
    /// check, including a rejected certificate. It is `None` for all other
    /// terminal statuses.
    pub qp_certificate: Option<FarkasCertificateReport>,
    pub layers: LayerHistogram,
    pub qp_count: usize,
    pub failed_qps: usize,
    /// False until all executed QPs have solved and outputs were materialized.
    pub output_valid: bool,
}

fn entry_io_lengths(entry: &ArchivedProgram) -> (usize, usize) {
    let input = entry
        .input_specs()
        .iter()
        .map(|s| s.length.to_native() as usize)
        .sum();
    let output = entry
        .output_specs()
        .iter()
        .map(|s| s.length.to_native() as usize)
        .sum();
    (input, output)
}

fn scalar_workspace_bytes(archive: &ArchivedBytecodeModule) -> usize {
    let mut bytes = archive.workspace.byte_len.to_native() as usize;
    for executable in archive.executables.iter() {
        let coker_bytecode::ArchivedExecutable::Program(program) = executable;
        for layer in program.intermediate_layers.iter() {
            if let ArchivedLayer::Qp(layer) = layer {
                bytes = bytes
                    .min(layer.state_region.byte_offset.to_native() as usize)
                    .min(layer.solver_region.byte_offset.to_native() as usize);
            }
        }
    }
    bytes
}

impl<'bytes, 'workspace> Module<'bytes, 'workspace> {
    /// Safely initializes a cold borrowed instance from validated immutable bytecode.
    pub fn from_validated(
        artifact: ValidatedArtifact<'bytes>,
        workspace: &'workspace mut [u8],
    ) -> Result<Self, BindError> {
        validate_workspace(artifact, workspace)?;
        let archive = artifact.module();
        let state = InstanceState::new(artifact, workspace.as_ptr() as usize, workspace.len());
        initialize_workspace(archive, workspace)?;
        Ok(Self {
            archive,
            workspace,
            scalar_bytes: state.scalar_bytes,
            state: InstanceStateRef::Owned(state),
            #[cfg(feature = "autodiff")]
            autodiff_layout: artifact.autodiff_layout(),
        })
    }
}

impl Module<'_, '_> {
    /// Executes the analytic forward-mode Jacobian-vector product.
    ///
    /// The autodiff archive supplies tangent storage through its layout; no
    /// allocation occurs during this operation.
    #[cfg(feature = "autodiff")]
    pub fn jvp(
        &mut self,
        input: &[f32],
        input_tangent: &[f32],
        output: &mut [f32],
        output_tangent: &mut [f32],
    ) -> Result<(), ExecuteError> {
        let entry = self
            .archive
            .entry_program()
            .ok_or(ExecuteError::WorkspaceExhausted)?;
        let (input_len, output_len) = entry_io_lengths(entry);
        if input.len() != input_len {
            return Err(ExecuteError::InputLength {
                expected: input_len,
                actual: input.len(),
            });
        }
        if output.len() != output_len {
            return Err(ExecuteError::OutputLength {
                expected: output_len,
                actual: output.len(),
            });
        }
        if input_tangent.len() != input_len {
            return Err(ExecuteError::TangentLength {
                expected: input_len,
                actual: input_tangent.len(),
            });
        }
        if output_tangent.len() != output_len {
            return Err(ExecuteError::TangentLength {
                expected: output_len,
                actual: output_tangent.len(),
            });
        }
        self.retain_primal(input, output)?;
        let result = self.jvp_cached_primal(input_tangent, output, output_tangent);
        self.state.retained_primal_valid = false;
        self.state.retained_tape_len = 0;
        result
    }
    /// Executes public entry executable zero with one flat input and output slice.
    pub fn execute(&mut self, input: &[f32], output: &mut [f32]) -> Result<(), ExecuteError> {
        self.execute_inner(input, output, None, None, false)
            .map(|_| ())
    }

    /// Executes once and records phase timing using the caller-provided clock.
    ///
    /// The clock is called only by this opt-in API. Each call should return a
    /// monotonically increasing tick value in any unit convenient to the
    /// caller (for example, nanoseconds from [`std::time::Instant`]).
    pub fn execute_profiled(
        &mut self,
        input: &[f32],
        output: &mut [f32],
        clock: &mut impl FnMut() -> u64,
    ) -> Result<ExecutionProfile, ExecuteError> {
        let mut profile = ProfileState {
            clock,
            report: ExecutionProfile::default(),
        };
        self.execute_inner(input, output, Some(&mut profile), None, false)
    }

    /// Returns aggregate outcomes; non-solved output values are diagnostic only.
    pub fn execute_with_diagnostics(
        &mut self,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<ExecutionProfile, ExecuteError> {
        self.execute_inner(input, output, None, None, true)
    }

    /// Number of QP occurrences visited by an entry execution, including calls.
    pub fn diagnostics_capacity(&self) -> usize {
        self.state.diagnostics_capacity
    }

    /// Executes into caller output and ordered per-QP diagnostic storage.
    ///
    /// `report.output_valid` is true only when every QP solved. Non-solved
    /// iterates are intentionally exposed by this diagnosed API, never by execute.
    /// Buffers are checked before changing instance state; unused records are cleared.
    pub fn execute_diagnosed(
        &mut self,
        input: &[f32],
        output: &mut [f32],
        diagnostics: &mut [QpDiagnostic],
    ) -> Result<ExecutionProfile, ExecuteError> {
        self.execute_inner(input, output, None, Some(diagnostics), true)
    }

    /// Executes with complete ordered diagnostics, publishing only solved output.
    ///
    /// Every QP occurrence is recorded even if an earlier QP did not solve.
    /// A non-solved outcome returns [`ExecuteError::QpOutcome`] with the first
    /// failure and complete occurrence counts before writing any caller output.
    /// Admission errors also leave output untouched. Unused records are cleared.
    pub fn execute_strict_diagnosed(
        &mut self,
        input: &[f32],
        output: &mut [f32],
        diagnostics: &mut [QpDiagnostic],
    ) -> Result<ExecutionProfile, ExecuteError> {
        self.execute_inner(input, output, None, Some(diagnostics), false)
    }

    /// Profiles diagnosed execution into caller-owned per-QP storage.
    pub fn execute_profiled_diagnosed(
        &mut self,
        input: &[f32],
        output: &mut [f32],
        diagnostics: &mut [QpDiagnostic],
        clock: &mut impl FnMut() -> u64,
    ) -> Result<ExecutionProfile, ExecuteError> {
        let mut profile = ProfileState {
            clock,
            report: ExecutionProfile::default(),
        };
        self.execute_inner(input, output, Some(&mut profile), Some(diagnostics), true)
    }

    /// Restores fresh binding state, clearing numeric outputs and derivative caches.
    pub fn reset(&mut self) -> Result<(), BindError> {
        self.state.output_valid = false;
        #[cfg(feature = "autodiff")]
        {
            self.state.retained_primal_valid = false;
            self.state.retained_tape_len = 0;
        }
        initialize_workspace(self.archive, self.workspace)
    }

    pub fn output_valid(&self) -> bool {
        self.state.output_valid
    }

    /// Copies semantic warm-start vectors for behavior tests, not production IO.
    /// These test-only allocations occur outside the native execute path.
    /// Duals are canonical equality `y[..p]` followed by inequality `z[..mi]`,
    /// exactly the vectors consumed by the solver's entry observer.
    #[cfg(feature = "test-support")]
    pub fn test_support_qp_warm_state(
        &self,
        executable_id: u16,
        layer_index: usize,
    ) -> Result<(std::vec::Vec<f32>, std::vec::Vec<f32>), ExecuteError> {
        let program = self
            .archive
            .program(executable_id)
            .ok_or(ExecuteError::WorkspaceExhausted)?;
        let Some(ArchivedLayer::Qp(layer)) = program.intermediate_layers().get(layer_index) else {
            return Err(ExecuteError::WorkspaceExhausted);
        };
        let base = layer.solver_region.byte_offset.to_native() as usize;
        let region = |offset: u32, byte_len: u32| -> Result<&[f32], ExecuteError> {
            let start = base
                .checked_add(offset as usize)
                .ok_or(ExecuteError::WorkspaceExhausted)?;
            let end = start
                .checked_add(byte_len as usize)
                .ok_or(ExecuteError::WorkspaceExhausted)?;
            if end > self.workspace.len() {
                return Err(ExecuteError::WorkspaceExhausted);
            }
            let values = unsafe {
                slice::from_raw_parts(
                    self.workspace.as_ptr().add(start).cast::<f32>(),
                    byte_len as usize / size_of::<f32>(),
                )
            };
            Ok(values)
        };
        let plan = &layer.solver_plan;
        let primal = region(plan.x_offset.to_native(), plan.x_len.to_native())?.to_vec();
        let equality = region(
            plan.y_offset.to_native(),
            plan.equality_count.to_native() * size_of::<f32>() as u32,
        )?;
        let inequality = region(
            plan.z_offset.to_native(),
            plan.inequality_count.to_native() * size_of::<f32>() as u32,
        )?;
        let mut dual = std::vec::Vec::with_capacity(equality.len() + inequality.len());
        dual.extend_from_slice(equality);
        dual.extend_from_slice(inequality);
        Ok((primal, dual))
    }

    fn execute_inner(
        &mut self,
        input: &[f32],
        output: &mut [f32],
        mut profile: Option<&mut ProfileState<'_>>,
        diagnostics: Option<&mut [QpDiagnostic]>,
        allow_unsolved: bool,
    ) -> Result<ExecutionProfile, ExecuteError> {
        let entry = self
            .archive
            .entry_program()
            .ok_or(ExecuteError::WorkspaceExhausted)?;
        let (expected_input, expected_output) = entry_io_lengths(entry);
        if input.len() != expected_input {
            return Err(ExecuteError::InputLength {
                expected: expected_input,
                actual: input.len(),
            });
        }
        if output.len() != expected_output {
            return Err(ExecuteError::OutputLength {
                expected: expected_output,
                actual: output.len(),
            });
        }
        if let Some(records) = diagnostics.as_ref() {
            let expected = self.diagnostics_capacity();
            if records.len() < expected {
                return Err(ExecuteError::DiagnosticsLength {
                    expected,
                    actual: records.len(),
                });
            }
        }
        self.state.output_valid = false;
        #[cfg(feature = "autodiff")]
        {
            self.state.retained_primal_valid = false;
            self.state.retained_tape_len = 0;
        }
        let mut report = ExecutionProfile {
            output_valid: true,
            ..ExecutionProfile::default()
        };
        let diagnosed = diagnostics.is_some();
        let (diagnostics_ptr, capacity) =
            diagnostics.map_or((core::ptr::null_mut(), 0), |records| {
                records.fill(QpDiagnostic::default());
                (records.as_mut_ptr(), records.len())
            });
        let base = self.workspace.as_mut_ptr();
        let scalar_bytes = self.scalar_bytes / size_of::<f32>() * size_of::<f32>();
        let workspace = unsafe {
            slice::from_raw_parts_mut(base.cast::<f32>(), scalar_bytes / size_of::<f32>())
        };
        let root_len = entry.local_scalar_slots.to_native() as usize;
        {
            let root = workspace
                .get_mut(..root_len)
                .ok_or(ExecuteError::WorkspaceExhausted)?;
            let mut cursor = 0;
            for spec in entry.input_specs() {
                let start = spec.workspace_offset.to_native() as usize;
                let len = spec.length.to_native() as usize;
                root.get_mut(start..start + len)
                    .ok_or(ExecuteError::WorkspaceExhausted)?
                    .copy_from_slice(&input[cursor..cursor + len]);
                cursor += len;
            }
        }
        execute::execute_program(
            self.archive,
            0,
            workspace,
            0,
            QpStorage {
                base,
                diagnostics: diagnostics_ptr,
                capacity,
                report: &mut report,
                record_layers: allow_unsolved || profile.is_some() || diagnosed,
                // Diagnosed calls traverse all QPs; strict publication is checked
                // only after the complete aggregate and ordered records exist.
                allow_unsolved: allow_unsolved || diagnosed,
            },
            &mut profile,
            core::ptr::null_mut(),
            0,
            &mut 0,
        )?;
        if let Some(state) = profile.as_deref() {
            report.ordinary_layers = state.report.ordinary_layers;
            report.qp_numeric_update = state.report.qp_numeric_update;
            report.qp_solve = state.report.qp_solve;
        }
        if !allow_unsolved && !report.output_valid {
            // SAFETY: failed diagnosed traversal has filled qp_count records in
            // caller-owned storage, which remains borrowed until this return.
            let records = unsafe { slice::from_raw_parts(diagnostics_ptr, report.qp_count) };
            let first_failure = records
                .iter()
                .find(|record| !record.output_valid)
                .ok_or(ExecuteError::WorkspaceExhausted)?;
            return Err(ExecuteError::QpOutcome {
                failure: QpFailure {
                    first_failure: *first_failure,
                    qp_count: report.qp_count,
                    failed_qps: report.failed_qps,
                },
            });
        }
        let root = workspace
            .get(..root_len)
            .ok_or(ExecuteError::WorkspaceExhausted)?;
        let started = profile.as_deref_mut().map(ProfileState::start);
        let mut cursor = 0;
        for spec in entry.output_specs() {
            let start = spec.workspace_offset.to_native() as usize;
            let len = spec.length.to_native() as usize;
            output[cursor..cursor + len].copy_from_slice(
                root.get(start..start + len)
                    .ok_or(ExecuteError::WorkspaceExhausted)?,
            );
            cursor += len;
        }
        if let (Some(state), Some(start)) = (profile.as_deref_mut(), started) {
            state.add_output(start);
        }
        if let Some(state) = profile {
            report.output_materialization = state.report.output_materialization;
        }
        self.state.output_valid = report.output_valid;
        Ok(report)
    }
}
