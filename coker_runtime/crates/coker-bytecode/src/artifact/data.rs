use super::*;
use alloc::vec::Vec;

/// Hard limits enforced by both owned and archived validation.
pub const ARCHIVE_MAX_FUNCTIONS: usize = 4096;
pub const ARCHIVE_MAX_PHASES: usize = 4096;
pub const ARCHIVE_MAX_FRAME_DEPTH: usize = 1024;
pub const ARCHIVE_MAX_LOCAL_INDEX: u32 = u16::MAX as u32;
pub const ARCHIVE_MAX_TERMS: usize = 1 << 20;
pub const ARCHIVE_MAX_WORKSPACE: u32 = 1 << 24;

/// Legacy phase-table scalar opcode. New `BytecodeModule` programs use `ScalarOp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum LegacyScalarOp {
    Identity,
    Sin,
    Cos,
    Tan,
    Exp,
    Sqrt,
    Log,
    Neg,
    Abs,
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    IntPow,
    Atan2,
    Equal,
    LessThan,
    LessEqual,
    Case,
}

impl LegacyScalarOp {
    pub const fn from_opcode(opcode: u8) -> Option<Self> {
        match opcode {
            0 => Some(Self::Identity),
            1 => Some(Self::Sin),
            2 => Some(Self::Cos),
            3 => Some(Self::Tan),
            4 => Some(Self::Exp),
            5 => Some(Self::Sqrt),
            6 => Some(Self::Log),
            7 => Some(Self::Neg),
            8 => Some(Self::Abs),
            9 => Some(Self::Add),
            10 => Some(Self::Sub),
            11 => Some(Self::Mul),
            12 => Some(Self::Div),
            13 => Some(Self::Pow),
            14 => Some(Self::IntPow),
            15 => Some(Self::Atan2),
            16 => Some(Self::Equal),
            17 => Some(Self::LessThan),
            18 => Some(Self::LessEqual),
            19 => Some(Self::Case),
            _ => None,
        }
    }

    pub const fn nonlinear_arity(self) -> Option<u8> {
        match self {
            Self::Identity
            | Self::Sin
            | Self::Cos
            | Self::Tan
            | Self::Exp
            | Self::Sqrt
            | Self::Log
            | Self::Neg
            | Self::Abs => Some(1),
            Self::Add
            | Self::Sub
            | Self::Mul
            | Self::Div
            | Self::Pow
            | Self::IntPow
            | Self::Atan2
            | Self::Equal
            | Self::LessThan
            | Self::LessEqual => Some(2),
            Self::Case => None,
        }
    }
}

/// Encoded kind of one phase in an archived evaluator.
///
/// `PhaseHeader` retains the raw byte to preserve the mapped archive layout;
/// producers and consumers must use these discriminants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum PhaseKind {
    /// Evaluates and overwrites bilinear outputs.
    Overwrite = 0,
    /// Accumulates certified residual rows.
    Residual = 1,
    /// Gathers workspace values into an output span.
    Gather = 2,
    /// Evaluates scalar nonlinear operations.
    Nonlinear = 3,
    /// Calls another archived function.
    Evaluate = 4,
    /// Selects one scalar branch.
    Case = 5,
}

/// Archive discriminator for [`PhaseKind::Overwrite`].
pub const PHASE_OVERWRITE: u8 = PhaseKind::Overwrite as u8;
/// Archive discriminator for [`PhaseKind::Residual`].
pub const PHASE_RESIDUAL: u8 = PhaseKind::Residual as u8;
/// Archive discriminator for [`PhaseKind::Gather`].
pub const PHASE_GATHER: u8 = PhaseKind::Gather as u8;
/// Archive discriminator for [`PhaseKind::Nonlinear`].
pub const PHASE_NONLINEAR: u8 = PhaseKind::Nonlinear as u8;
/// Archive discriminator for [`PhaseKind::Evaluate`].
pub const PHASE_EVALUATE: u8 = PhaseKind::Evaluate as u8;
/// Archive discriminator for [`PhaseKind::Case`].
pub const PHASE_CASE: u8 = PhaseKind::Case as u8;

/// Maps raw phase bytes to their named archive kinds.
impl PhaseKind {
    /// Decodes a raw archive phase discriminator.
    pub const fn from_byte(kind: u8) -> Option<Self> {
        match kind {
            0 => Some(Self::Overwrite),
            1 => Some(Self::Residual),
            2 => Some(Self::Gather),
            3 => Some(Self::Nonlinear),
            4 => Some(Self::Evaluate),
            5 => Some(Self::Case),
            _ => None,
        }
    }
}
/// Encoded source for one input binding of an evaluate phase.
///
/// The archive stores this as a byte in `OwnedModel::call_input_binding_kind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CallInputBindingKind {
    /// Copy the input from the caller's workspace.
    Workspace = 0,
    /// Materialize the input from the archive's constant table.
    Constant = 1,
}

/// `u16` operand marker representing the multiplicative identity.
pub const HOMOGENEOUS_TERM_INDEX: u16 = u16::MAX;

impl CallInputBindingKind {
    /// Decodes a raw archive call-input binding discriminator.
    pub const fn from_byte(kind: u8) -> Option<Self> {
        match kind {
            0 => Some(Self::Workspace),
            1 => Some(Self::Constant),
            _ => None,
        }
    }
}

/// Module-level index ranges into the program and function header tables.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Archive, Serialize, Deserialize)]
pub struct ModuleHeader {
    pub program_start: u32,
    pub program_count: u32,
    pub function_start: u32,
    pub function_count: u32,
}

/// Program metadata and phase/function/spec spans.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Archive, Serialize, Deserialize)]
pub struct ProgramHeader {
    pub workspace_size: u32,
    pub phase_start: u32,
    pub phase_count: u32,
    pub function_start: u32,
    pub function_count: u32,
    pub input_spec_start: u32,
    pub input_spec_count: u32,
    pub output_spec_start: u32,
    pub output_spec_count: u32,
}

/// Function entry indexed by call phases, including declared IO spans.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Archive, Serialize, Deserialize)]
pub struct FunctionHeader {
    pub program_id: u32,
    pub phase_start: u32,
    pub phase_count: u32,
    pub workspace_base: u32,
    pub workspace_size: u32,
    pub input_spec_start: u32,
    pub input_spec_count: u32,
    pub output_spec_start: u32,
    pub output_spec_count: u32,
}
/// Kind and row span for one flattened phase table.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Archive, Serialize, Deserialize)]
pub struct PhaseHeader {
    pub kind: u8,
    pub row_start: u32,
    pub row_count: u32,
}

#[derive(Debug, Clone, Default, PartialEq, Archive, Serialize, Deserialize)]
pub struct OwnedModel {
    pub module_header: ModuleHeader,
    pub program_headers: Vec<ProgramHeader>,
    pub function_headers: Vec<FunctionHeader>,
    pub phase_headers: Vec<PhaseHeader>,
    /// Flattened declared program/function IO specifications.
    pub input_specs: Vec<InputSpec>,
    pub output_specs: Vec<OutputSpec>,
    /// Call rows and their flattened input/output binding spans.
    pub call_input_binding_start: Vec<u32>,
    pub call_input_binding_count: Vec<u32>,
    pub call_output_binding_start: Vec<u32>,
    pub call_output_binding_count: Vec<u32>,
    pub call_input_binding_kind: Vec<u8>,
    pub call_input_binding_offset: Vec<u32>,
    pub call_input_binding_len: Vec<u16>,
    pub call_input_binding_const_start: Vec<u32>,
    pub call_input_binding_const_count: Vec<u32>,
    pub call_input_binding_constants: Vec<f32>,
    pub call_output_binding_offset: Vec<u32>,
    pub call_output_binding_len: Vec<u16>,
    pub overwrite_input_base: Vec<u32>,
    pub overwrite_output_base: Vec<u32>,
    pub overwrite_input_len: Vec<u16>,
    pub overwrite_output_len: Vec<u16>,
    pub overwrite_term_start: Vec<u32>,
    pub term_left: Vec<u16>,
    pub term_right: Vec<u16>,
    pub term_coeff: Vec<f32>,
    pub residual_workspace_base: Vec<u32>,
    pub residual_length: Vec<u16>,
    pub residual_update_order: Vec<u16>,
    pub residual_term_start: Vec<u32>,
    pub gather_source_indices: Vec<u32>,
    pub gather_output_base: Vec<u32>,
    pub gather_length: Vec<u16>,
    /// N operation input/output spans, indexed by N phase metadata rows.
    pub n_input_base: Vec<u32>,
    pub n_input_len: Vec<u16>,
    pub n_output_base: Vec<u32>,
    pub n_output_len: Vec<u16>,
    pub n_descriptor_start: Vec<u32>,
    pub n_descriptor_count: Vec<u32>,
    /// Flattened MIMD descriptors. Output is the implicit descriptor row.
    pub n_opcode: Vec<u8>,
    pub n_left: Vec<u16>,
    pub n_right: Vec<u16>,
    pub call_callee_id: Vec<u16>,
    /// Dedicated selected-branch Case rows: condition, then, else input coordinates and output.
    pub case_condition: Vec<u16>,
    pub case_then: Vec<u16>,
    pub case_else: Vec<u16>,
    pub case_output_base: Vec<u32>,
    pub case_output_len: Vec<u16>,
    pub case_input_base: Vec<u32>,
    pub case_input_len: Vec<u16>,
}
