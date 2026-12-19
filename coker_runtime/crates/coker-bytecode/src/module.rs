use crate::{validate_bytecode_module_semantics, BytecodeError, Layer};
use alloc::vec::Vec;
use rkyv::{Archive, Deserialize, Serialize};

/// Caller-visible storage requirement for one bound module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Archive, Serialize, Deserialize)]
pub struct WorkspaceRequirements {
    pub byte_len: u32,
    pub alignment: u16,
}

/// Top-level compact bytecode module with one public entry program at executable ID zero.
///
/// This is the canonical evaluation archive payload. Autodiff metadata is owned
/// by [`AutodiffBytecodeModule`] and is never serialized here.
#[derive(Debug, Clone, PartialEq, Archive, Serialize, Deserialize)]
pub struct BytecodeModule {
    pub workspace: WorkspaceRequirements,
    /// Module-wide immutable scalar constants used by internal call bindings.
    pub constants: Vec<f32>,
    pub executables: Vec<Executable>,
}

/// Caller-owned execution layout for an autodiff archive.
#[derive(Debug, Clone, PartialEq, Archive, Serialize, Deserialize)]
pub struct AutodiffLayout {
    /// Forward values retained for derivative passes.
    pub primal: AutodiffMemoryRegion,
    /// Retained preimages for reverse traversal of overwrite-capable layers.
    pub reverse_tape: AutodiffMemoryRegion,
    /// One derivative frame, reused by forward tangents and reverse adjoints.
    pub tangent: AutodiffMemoryRegion,
    /// QP derivative metadata and scratch, present only when the module has QP layers.
    pub qp: Option<QpDerivativeLayout>,
    pub byte_len: u32,
    pub alignment: u16,
}

/// One aligned, caller-owned byte region in an autodiff execution layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Archive, Serialize, Deserialize)]
pub struct AutodiffMemoryRegion {
    pub byte_offset: u32,
    pub byte_len: u32,
    pub alignment: u16,
}

/// Allocation-free scratch regions shared by one QP derivative pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Archive, Serialize, Deserialize)]
pub struct QpDerivativeScratchLayout {
    pub kkt_matrix: AutodiffMemoryRegion,
    pub rhs: AutodiffMemoryRegion,
    /// Active constraint row IDs in KKT order.
    pub active_rows: AutodiffMemoryRegion,
    /// Constraint row to active KKT row index, or `usize::MAX`.
    pub active_index: AutodiffMemoryRegion,
    /// Reusable constraint-matrix product buffer.
    pub ax: AutodiffMemoryRegion,
    /// Reusable symmetric `P * x` buffer.
    pub px: AutodiffMemoryRegion,
    /// Derivative streams for canonical `P`, `q`, `E`, `G`, `d`, `h`, and `r`.
    pub dp: AutodiffMemoryRegion,
    pub dq: AutodiffMemoryRegion,
    pub de: AutodiffMemoryRegion,
    pub dg: AutodiffMemoryRegion,
    pub dd: AutodiffMemoryRegion,
    pub dh: AutodiffMemoryRegion,
    pub dr: AutodiffMemoryRegion,
}

/// QP derivative metadata and caller-owned scratch layout.
#[derive(Debug, Clone, PartialEq, Archive, Serialize, Deserialize)]
pub struct QpDerivativeLayout {
    pub scratch: QpDerivativeScratchLayout,
    pub plans: Vec<QpDerivativePlan>,
}

/// Metadata identifying one QP derivative operation in an autodiff archive.
#[derive(Debug, Clone, PartialEq, Archive, Serialize, Deserialize)]
pub struct QpDerivativePlan {
    pub executable_id: u16,
    pub layer_index: u16,
    /// Distance from a bound at which a constraint becomes active.
    pub active_tolerance: f32,
    /// Minimum accepted pivot magnitude when solving the active-set KKT system.
    pub pivot_tolerance: f32,
}

/// Separate archive payload combining evaluation bytecode with its autodiff plan.
#[derive(Debug, Clone, PartialEq, Archive, Serialize, Deserialize)]
pub struct AutodiffBytecodeModule {
    pub module: BytecodeModule,
    pub layout: AutodiffLayout,
}

/// Compiler-facing selection of compact versus autodiff archive encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BytecodeProfile {
    Standard,
    Autodiff,
}

/// One module-private executable.
#[derive(Debug, Clone, PartialEq, Archive, Serialize, Deserialize)]
pub enum Executable {
    Program(Program),
}

/// Borrowed archived executable and its compiler-assigned module-local ID.
#[derive(Clone, Copy)]
pub enum ArchivedExecutableRef<'a> {
    Program(u16, &'a ArchivedProgram),
}

impl BytecodeModule {
    /// Builds a module containing only ordinary programs.
    pub fn new(workspace: WorkspaceRequirements, functions: Vec<Program>) -> Self {
        Self::from_executables(
            workspace,
            functions.into_iter().map(Executable::Program).collect(),
        )
    }

    /// Builds a module from explicit executable ordering.
    pub fn from_executables(
        workspace: WorkspaceRequirements,
        executables: Vec<Executable>,
    ) -> Self {
        Self::from_executables_with_constants(workspace, Vec::new(), executables)
    }

    /// Builds a module from shared constants and explicit executable ordering.
    pub fn from_executables_with_constants(
        workspace: WorkspaceRequirements,
        constants: Vec<f32>,
        executables: Vec<Executable>,
    ) -> Self {
        Self {
            workspace,
            constants,
            executables,
        }
    }

    /// Returns an ordinary executable by module-local ID.
    pub fn program(&self, id: u16) -> Option<&Program> {
        self.executables
            .get(id as usize)
            .map(|executable| match executable {
                Executable::Program(program) => program,
            })
    }

    /// Returns the sole public entry program.
    pub fn entry_program(&self) -> Option<&Program> {
        self.program(0)
    }

    /// Runs compiler-side structural and semantic validation before serialization.
    pub fn validate_semantics(&self) -> Result<(), BytecodeError> {
        validate_bytecode_module_semantics(self)
    }
}

/// Plain executable with local scalar workspace and ordered layers.
#[derive(Debug, Clone, PartialEq, Archive, Serialize, Deserialize)]
pub struct Program {
    pub local_scalar_slots: u32,
    pub input_specs: Vec<InputSpec>,
    pub output_specs: Vec<OutputSpec>,
    pub intermediate_layers: Vec<Layer>,
}

impl Program {
    /// Constructs a plain program from compiler-lowered components.
    pub fn new(
        local_scalar_slots: u32,
        input_specs: Vec<InputSpec>,
        output_specs: Vec<OutputSpec>,
        intermediate_layers: Vec<Layer>,
    ) -> Self {
        Self {
            local_scalar_slots,
            input_specs,
            output_specs,
            intermediate_layers,
        }
    }
}

/// One public program input copied into internal workspace.
#[derive(Debug, Clone, PartialEq, Eq, Archive, Serialize, Deserialize)]
pub struct InputSpec {
    pub workspace_offset: u32,
    pub length: u16,
}

/// One public program output copied from internal workspace.
#[derive(Debug, Clone, PartialEq, Eq, Archive, Serialize, Deserialize)]
pub struct OutputSpec {
    pub workspace_offset: u32,
    pub length: u16,
}
