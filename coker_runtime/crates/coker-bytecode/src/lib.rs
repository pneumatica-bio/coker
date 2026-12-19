#![cfg_attr(not(feature = "std"), no_std)]
#![allow(clippy::large_enum_variant)]

extern crate alloc;

use alloc::{
    format,
    string::{String, ToString},
    vec,
    vec::Vec,
};
use core::{convert::TryFrom, mem::align_of};
use rkyv::{Archive, Deserialize, Serialize};
use thiserror::Error;
/// Compact evaluation archive magic and schema version.
pub const BYTECODE_MAGIC: [u8; 8] = *b"COKERB03";
pub const BYTECODE_VERSION: u16 = 13;
/// Eval+autodiff archive magic and schema version.
pub const AUTODIFF_BYTECODE_MAGIC: [u8; 8] = *b"COKERAD1";
pub const AUTODIFF_BYTECODE_VERSION: u16 = 4;
const HEADER_SIZE: usize = 16;
#[cfg(test)]
const MAGIC: [u8; 8] = BYTECODE_MAGIC;
const EMBEDDED_QP_PLAN_VERSION: u16 = 8;
type ArchivedU32Vec = rkyv::vec::ArchivedVec<rkyv::rend::u32_le>;

/// Plain-integer persistent QP identity storage; never stores Rust enums or pointers.
/// The runtime reconstructs typed solver setup from the immutable validated plan.
#[repr(C)]
pub struct QpStateStorage {
    pub magic: u32,
    /// Plain 0/1 retained-solution marker, checked by the runtime before use.
    pub warm_initialized: u32,
    pub layer_addr: usize,
    pub arena_addr: usize,
    pub arena_bytes: usize,
}

impl QpStateStorage {
    /// Required region capacity for this unchanged identity header followed by
    /// one retained positive row-normalization factor per inequality.
    /// Header-only legacy regions with inequalities are not valid state storage.
    pub fn required_byte_len(inequality_count: u32) -> Option<u32> {
        let header_bytes = u32::try_from(core::mem::size_of::<Self>()).ok()?;
        let scale_bytes = inequality_count.checked_mul(core::mem::size_of::<f32>() as u32)?;
        header_bytes.checked_add(scale_bytes)
    }
}

/// Half-open slice into the flattened QP coefficient output buffer.
#[derive(Debug, Clone, PartialEq, Archive, Serialize, Deserialize)]
pub struct QpOutputSlice {
    pub start: u32,
    pub length: u32,
}

/// Partition of coefficient evaluator outputs into QP numeric update slices.
#[derive(Debug, Clone, PartialEq, Archive, Serialize, Deserialize)]
pub struct QpCoefficientOutputs {
    pub px: QpOutputSlice,
    pub q: QpOutputSlice,
    pub ax: QpOutputSlice,
    pub l: QpOutputSlice,
    pub u: QpOutputSlice,
    pub r: QpOutputSlice,
}

/// Embedded solver profile encoded in a pointer-free QP plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Archive, Serialize, Deserialize)]
#[repr(u8)]
pub enum EmbeddedQpProfile {
    QpV4EmbeddedLdl,
}

/// Embedded linear-system backend encoded in a pointer-free QP plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Archive, Serialize, Deserialize)]
#[repr(u8)]
pub enum EmbeddedLinsysSolver {
    Ldl,
}

/// Pointer-free CSC sparsity pattern with QP-compatible signed indices.
///
/// `indptr` and `indices` use the embedded QP `i32` index representation.
/// Mapped embedded runtimes may borrow their little-endian archive storage
/// directly after checking target endianness and pointer alignment.
#[derive(Debug, Clone, PartialEq, Archive, Serialize, Deserialize)]
pub struct EmbeddedCscPattern {
    pub nrows: u32,
    pub ncols: u32,
    pub nnz: u32,
    pub indptr: Vec<u32>,
    pub indices: Vec<u32>,
}

/// Validated controls for the implemented embedded PMM/LDL QP solver.
///
/// Values use `f64` at the archive boundary and must remain finite and strictly
/// positive when converted to the solver's `f32` controls. The defaults match
/// the public Coker QP configuration: tolerance `1e-6`, 4000 iterations, PMM
/// enabled with delta `1e-6` and rho `0.1`, minima `1e-6`, pivot tolerance
/// `1e-12`, and warm starts enabled. Validate before compiling or binding.
#[derive(Debug, Clone, PartialEq, Archive, Serialize, Deserialize)]
pub struct EmbeddedQpSettings {
    /// Absolute and relative termination tolerance.
    pub termination_tolerance: f64,
    /// Maximum PMM iterations.
    pub max_iterations: u32,
    /// Whether PMM updates are enabled.
    pub pmm_enabled: bool,
    /// PMM augmented-Lagrangian penalty.
    pub pmm_delta: f64,
    /// PMM proximal primal regularizer.
    pub pmm_rho: f64,
    /// Minimum PMM penalty after adaptive updates.
    pub pmm_delta_min: f64,
    /// Minimum PMM proximal regularizer after adaptive updates.
    pub pmm_rho_min: f64,
    /// LDL factorization pivot tolerance.
    pub ldl_pivot_tolerance: f64,
    /// Whether the caller-provided primal state is used as a warm start.
    pub warm_start: bool,
}

impl Default for EmbeddedQpSettings {
    fn default() -> Self {
        Self {
            termination_tolerance: 1.0e-6,
            max_iterations: 4_000,
            pmm_enabled: true,
            pmm_delta: 1.0e-6,
            pmm_rho: 0.1,
            pmm_delta_min: 1.0e-6,
            pmm_rho_min: 1.0e-6,
            ldl_pivot_tolerance: 1.0e-12,
            warm_start: true,
        }
    }
}

/// Symbolic LDL factorization metadata for the embedded KKT solve.
#[derive(Debug, Clone, PartialEq, Archive, Serialize, Deserialize)]
pub struct LdlSymbolicL {
    pub l_pattern: EmbeddedCscPattern,
    pub etree: Vec<u32>,
}

/// Validates the symbolic factorization against the KKT sparsity pattern.
impl LdlSymbolicL {
    pub fn validate(&self, kkt_pattern: &EmbeddedCscPattern) -> Result<(), BytecodeError> {
        validate_ldl_symbolic_l(self, kkt_pattern)
    }
}

/// Fixed byte offsets and lengths for the caller-owned QP workspace.
///
/// Every field names one canonical solver buffer directly. Offsets are relative
/// to the workspace base and lengths are measured in bytes.
#[derive(Debug, Clone, PartialEq, Archive, Serialize, Deserialize)]
pub struct QpSolverPlan {
    /// Stable archive schema identifier for caller-owned QP state.
    pub abi_version: u16,
    pub profile: EmbeddedQpProfile,
    pub version: u16,
    pub parameters: EmbeddedQpSettings,
    pub total_bytes: u32,
    pub workspace_alignment: u32,
    pub p_values_offset: u32,
    pub p_values_len: u32,
    pub e_values_offset: u32,
    pub e_values_len: u32,
    pub g_values_offset: u32,
    pub g_values_len: u32,
    pub linear_offset: u32,
    pub linear_len: u32,
    pub equality_rhs_offset: u32,
    pub equality_rhs_len: u32,
    pub inequality_rhs_offset: u32,
    pub inequality_rhs_len: u32,
    /// Coefficients preserved across the primal solve for QP autodiff.
    ///
    /// Compact evaluation archives omit this storage entirely.
    pub retained: Option<QpRetainedCoefficients>,
    pub equality_scratch_offset: u32,
    pub equality_scratch_len: u32,
    pub inequality_scratch_offset: u32,
    pub inequality_scratch_len: u32,
    pub primal_offset: u32,
    pub primal_len: u32,
    pub dual_offset: u32,
    pub dual_len: u32,
    pub kkt_values_offset: u32,
    pub kkt_values_len: u32,
    pub rhs_offset: u32,
    pub rhs_len: u32,
    pub ldl_scratch_offset: u32,
    pub ldl_scratch_len: u32,
    pub ldl_d_offset: u32,
    pub ldl_d_len: u32,
    pub ldl_work_offset: u32,
    pub ldl_work_len: u32,
    pub ldl_pattern_offset: u32,
    pub ldl_pattern_len: u32,
    pub ldl_flag_offset: u32,
    pub ldl_flag_len: u32,
    pub ldl_column_counts_offset: u32,
    pub ldl_column_counts_len: u32,
    pub ldl_row_indices_offset: u32,
    pub ldl_row_indices_len: u32,
    pub ldl_values_offset: u32,
    pub ldl_values_len: u32,
    pub x_offset: u32,
    pub x_len: u32,
    pub y_offset: u32,
    pub y_len: u32,
    pub z_offset: u32,
    pub z_len: u32,
    pub s_offset: u32,
    pub s_len: u32,
    pub dz_offset: u32,
    pub dz_len: u32,
    pub ds_offset: u32,
    pub ds_len: u32,
    pub corrector_offset: u32,
    pub corrector_len: u32,
    pub dy_offset: u32,
    pub dy_len: u32,
    pub predictor_offset: u32,
    pub predictor_len: u32,
    pub primal_residual_offset: u32,
    pub primal_residual_len: u32,
    pub dual_residual_offset: u32,
    pub dual_residual_len: u32,
    /// Fixed canonical E/G CSC patterns and symbolic LDL metadata.
    pub ldl_plan: QpLdlPlan,
    pub equality_count: u32,
    pub inequality_count: u32,
    pub amd_permutation: Vec<u32>,
    pub amd_inverse: Vec<u32>,
}

/// QP coefficient values retained by an autodiff archive after primal execution.
#[derive(Debug, Clone, PartialEq, Archive, Serialize, Deserialize)]
pub struct QpRetainedCoefficients {
    pub p_offset: u32,
    pub p_len: u32,
    pub e_offset: u32,
    pub e_len: u32,
    pub g_offset: u32,
    pub g_len: u32,
    pub linear_offset: u32,
    pub linear_len: u32,
    pub equality_rhs_offset: u32,
    pub equality_rhs_len: u32,
    pub inequality_rhs_offset: u32,
    pub inequality_rhs_len: u32,
    pub r_offset: u32,
    pub r_len: u32,
}

#[derive(Debug, Clone, PartialEq, Archive, Serialize, Deserialize)]
pub struct QpLdlPlan {
    /// Canonical equality matrix pattern.
    pub e_pattern: EmbeddedCscPattern,
    /// Canonical upper-inequality matrix pattern.
    pub g_pattern: EmbeddedCscPattern,
    pub p_pattern: EmbeddedCscPattern,
    pub kkt_pattern: EmbeddedCscPattern,
    pub p_to_kkt: Vec<u32>,
    pub e_to_kkt: Vec<u32>,
    pub g_to_kkt: Vec<u32>,
    pub rho_to_kkt: Vec<u32>,
    /// KKT sparsity in AMD order, used to gather numeric values without scans.
    pub ordered_kkt_pattern: EmbeddedCscPattern,
    /// Original KKT value slot for each ordered KKT pattern entry.
    pub ordered_kkt_source_slots: Vec<u32>,
    pub symbolic_l: LdlSymbolicL,
}

/// Compact embedded LDL metadata stored in the standalone solver-plan payload.
#[derive(Debug, Clone, PartialEq, Archive, Serialize, Deserialize)]
pub struct EmbeddedLdlPlan {
    pub p_pattern: EmbeddedCscPattern,
    pub e_pattern: EmbeddedCscPattern,
    pub g_pattern: EmbeddedCscPattern,
    pub kkt_pattern: EmbeddedCscPattern,
    pub p_to_kkt: Vec<u32>,
    pub e_to_kkt: Vec<u32>,
    pub g_to_kkt: Vec<u32>,
    pub rho_to_kkt: Vec<u32>,
}

/// Pointer-free solver-plan payload for the fixed QP v4 + LDL profile.
///
/// Embedded runtimes must refuse to bind a QP archive unless this separately
/// encoded plan payload is present and validates against the archive structure.
#[derive(Debug, Clone, PartialEq, Archive, Serialize, Deserialize)]
pub struct EmbeddedQpPlan {
    pub profile: EmbeddedQpProfile,
    pub version: u16,
    pub parameters: EmbeddedQpSettings,
    pub ldl_plan: EmbeddedLdlPlan,
}

/// Validates matrix dimensions, nonzero count, row pointers, and index bounds.
impl EmbeddedCscPattern {
    pub fn validate(&self, field: &'static str) -> Result<(), BytecodeError> {
        if usize::try_from(self.nnz)
            .map_err(|_| BytecodeError::Decode(format!("{field} nnz exceeds usize")))?
            != self.indices.len()
        {
            return Err(BytecodeError::Decode(format!(
                "{field} nnz must match the number of indices"
            )));
        }
        validate_embedded_csc_pattern(self.nrows, self.ncols, &self.indptr, &self.indices, field)
    }
}

/// Validates embedded QP scalar settings.
impl EmbeddedQpSettings {
    pub fn validate(&self) -> Result<(), BytecodeError> {
        validate_embedded_qp_settings(self)
    }
}

/// Fixed QP v4 solver workspace and symbolic LDL plan.
impl QpSolverPlan {
    /// Embedded solver profile and canonical CSC index ABI.
    pub const ABI_VERSION: u16 = 8;
    pub const PROFILE: EmbeddedQpProfile = EmbeddedQpProfile::QpV4EmbeddedLdl;
    pub const VERSION: u16 = EMBEDDED_QP_PLAN_VERSION;

    /// Validates the embedded plan header, settings, layout, and LDL metadata.
    pub fn validate(&self) -> Result<(), BytecodeError> {
        if self.abi_version != Self::ABI_VERSION {
            return Err(BytecodeError::Decode(format!(
                "unsupported embedded QP plan abi version: expected {}, found {}",
                Self::ABI_VERSION,
                self.abi_version
            )));
        }
        if self.profile != Self::PROFILE {
            return Err(BytecodeError::Decode(format!(
                "unsupported embedded QP plan profile: expected {:?}, found {:?}",
                Self::PROFILE,
                self.profile
            )));
        }
        if self.version != Self::VERSION {
            return Err(BytecodeError::Decode(format!(
                "unsupported embedded QP plan version: expected {}, found {}",
                Self::VERSION,
                self.version
            )));
        }
        self.parameters.validate()?;
        if self.workspace_alignment == 0 || !self.workspace_alignment.is_power_of_two() {
            return Err(BytecodeError::Decode("invalid workspace alignment".into()));
        }
        let expected_base = self
            .ldl_plan
            .p_pattern
            .nrows
            .checked_add(self.equality_count)
            .ok_or_else(|| BytecodeError::Decode("canonical KKT dimensions overflow".into()))?;
        let expected_inequalities = self
            .ldl_plan
            .kkt_pattern
            .nrows
            .checked_sub(expected_base)
            .ok_or_else(|| BytecodeError::Decode("canonical KKT dimensions underflow".into()))?;
        if expected_inequalities != self.inequality_count {
            return Err(BytecodeError::Decode(
                "canonical constraint counts are inconsistent".into(),
            ));
        }
        let n = self.ldl_plan.p_pattern.ncols as usize;
        let p = self.equality_count as usize;
        let mi = self.inequality_count as usize;
        let m = p + mi;
        let mi = self.inequality_count as usize;
        let k = n
            .checked_add(p)
            .and_then(|v| v.checked_add(mi))
            .ok_or_else(|| BytecodeError::Decode("workspace dimensions overflow".into()))?;
        let expected = [
            (
                "p_values",
                self.p_values_len,
                self.ldl_plan.p_pattern.indices.len(),
                core::mem::size_of::<f32>(),
            ),
            (
                "e_values",
                self.e_values_len,
                self.ldl_plan.e_pattern.indices.len(),
                core::mem::size_of::<f32>(),
            ),
            (
                "g_values",
                self.g_values_len,
                self.ldl_plan.g_pattern.indices.len(),
                core::mem::size_of::<f32>(),
            ),
            ("linear", self.linear_len, n, core::mem::size_of::<f32>()),
            (
                "equality_rhs",
                self.equality_rhs_len,
                p,
                core::mem::size_of::<f32>(),
            ),
            (
                "inequality_rhs",
                self.inequality_rhs_len,
                mi,
                core::mem::size_of::<f32>(),
            ),
            (
                "equality_scratch",
                self.equality_scratch_len,
                p,
                core::mem::size_of::<f32>(),
            ),
            (
                "inequality_scratch",
                self.inequality_scratch_len,
                mi,
                core::mem::size_of::<f32>(),
            ),
            ("primal", self.primal_len, n, core::mem::size_of::<f32>()),
            ("dual", self.dual_len, m, core::mem::size_of::<f32>()),
            (
                "kkt_values",
                self.kkt_values_len,
                self.ldl_plan.kkt_pattern.indices.len(),
                core::mem::size_of::<f32>(),
            ),
            ("rhs", self.rhs_len, k, core::mem::size_of::<f32>()),
            (
                "ldl_scratch",
                self.ldl_scratch_len,
                k,
                core::mem::size_of::<f32>(),
            ),
            ("ldl_d", self.ldl_d_len, k, core::mem::size_of::<f32>()),
            (
                "ldl_work",
                self.ldl_work_len,
                k,
                core::mem::size_of::<f32>(),
            ),
            (
                "ldl_pattern",
                self.ldl_pattern_len,
                k,
                core::mem::size_of::<u32>(),
            ),
            (
                "ldl_flag",
                self.ldl_flag_len,
                k,
                core::mem::size_of::<u32>(),
            ),
            (
                "ldl_column_counts",
                self.ldl_column_counts_len,
                k,
                core::mem::size_of::<u32>(),
            ),
            (
                "ldl_row_indices",
                self.ldl_row_indices_len,
                self.ldl_plan.symbolic_l.l_pattern.indices.len(),
                core::mem::size_of::<u32>(),
            ),
            (
                "ldl_values",
                self.ldl_values_len,
                self.ldl_plan.symbolic_l.l_pattern.indices.len(),
                core::mem::size_of::<f32>(),
            ),
            ("x", self.x_len, n, core::mem::size_of::<f32>()),
            ("y", self.y_len, m, core::mem::size_of::<f32>()),
            ("z", self.z_len, mi, core::mem::size_of::<f32>()),
            ("s", self.s_len, mi, core::mem::size_of::<f32>()),
            ("dz", self.dz_len, mi, core::mem::size_of::<f32>()),
            ("ds", self.ds_len, mi, core::mem::size_of::<f32>()),
            (
                "corrector",
                self.corrector_len,
                mi,
                core::mem::size_of::<f32>(),
            ),
            ("dy", self.dy_len, p, core::mem::size_of::<f32>()),
            (
                "predictor",
                self.predictor_len,
                k,
                core::mem::size_of::<f32>(),
            ),
            (
                "primal_residual",
                self.primal_residual_len,
                p + mi,
                core::mem::size_of::<f32>(),
            ),
            (
                "dual_residual",
                self.dual_residual_len,
                n,
                core::mem::size_of::<f32>(),
            ),
        ];
        for (name, bytes, count, width) in expected {
            let expected_bytes = count
                .checked_mul(width)
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| {
                    BytecodeError::Decode(format!("workspace {name} dimensions overflow"))
                })?;
            if bytes != expected_bytes {
                return Err(BytecodeError::Decode(format!(
                    "workspace {name} has incorrect dimension"
                )));
            }
        }
        if let Some(retained) = &self.retained {
            let expected = [
                retained.p_len,
                retained.e_len,
                retained.g_len,
                retained.linear_len,
                retained.equality_rhs_len,
                retained.inequality_rhs_len,
                retained.r_len,
            ];
            let counts = [
                self.ldl_plan.p_pattern.indices.len(),
                self.ldl_plan.e_pattern.indices.len(),
                self.ldl_plan.g_pattern.indices.len(),
                n,
                p,
                mi,
                1,
            ];
            for (bytes, count) in expected.into_iter().zip(counts) {
                if bytes != u32::try_from(count * core::mem::size_of::<f32>()).unwrap_or(u32::MAX) {
                    return Err(BytecodeError::Decode(
                        "retained QP coefficient buffer has incorrect dimension".into(),
                    ));
                }
            }
        }
        if self.amd_permutation.len() != self.ldl_plan.kkt_pattern.nrows as usize
            || self.amd_inverse.len() != self.amd_permutation.len()
        {
            return Err(BytecodeError::Decode(
                "AMD permutation dimensions do not match expanded KKT".into(),
            ));
        }
        self.ldl_plan.validate()?;
        Ok(())
    }
}

/// Validates the standalone embedded LDL payload.
impl QpLdlPlan {
    /// Validates both canonical coefficient patterns and LDL index tables.
    pub fn validate(&self) -> Result<(), BytecodeError> {
        self.e_pattern.validate("ldl_plan.e_pattern")?;
        self.g_pattern.validate("ldl_plan.g_pattern")?;
        self.ordered_kkt_pattern
            .validate("ldl_plan.ordered_kkt_pattern")?;
        if self.ordered_kkt_pattern.nrows != self.kkt_pattern.nrows
            || self.ordered_kkt_pattern.ncols != self.kkt_pattern.ncols
            || self.ordered_kkt_source_slots.len() != self.ordered_kkt_pattern.indices.len()
            || self
                .ordered_kkt_source_slots
                .iter()
                .any(|&slot| slot as usize >= self.kkt_pattern.indices.len())
        {
            return Err(BytecodeError::Decode(
                "ordered KKT scatter plan does not match KKT pattern".into(),
            ));
        }
        validate_qp_ldl_plan(self)
    }
}

impl EmbeddedLdlPlan {
    /// Validates the standalone LDL metadata and canonical E/G patterns.
    pub fn validate(&self) -> Result<(), BytecodeError> {
        self.p_pattern.validate("ldl_plan.p_pattern")?;
        self.e_pattern.validate("ldl_plan.e_pattern")?;
        self.g_pattern.validate("ldl_plan.g_pattern")?;
        self.kkt_pattern.validate("ldl_plan.kkt_pattern")?;
        validate_embedded_qp_plan_dimensions_impl(
            self.p_pattern.nrows,
            self.p_pattern.ncols,
            &self.p_pattern.indptr,
            &self.p_pattern.indices,
            self.e_pattern.nrows,
            self.e_pattern.ncols,
            &self.e_pattern.indptr,
            &self.e_pattern.indices,
            self.g_pattern.nrows,
            self.g_pattern.ncols,
            &self.g_pattern.indptr,
            &self.g_pattern.indices,
            self.kkt_pattern.nrows,
            self.kkt_pattern.ncols,
            &self.kkt_pattern.indptr,
            &self.kkt_pattern.indices,
            &self.p_to_kkt,
            &self.e_to_kkt,
            &self.g_to_kkt,
            &self.rho_to_kkt,
        )
    }
}

/// Embedded solver profile expected by the standalone plan payload.
impl EmbeddedQpPlan {
    /// Standalone embedded plan encoding version.
    pub const PROFILE: EmbeddedQpProfile = EmbeddedQpProfile::QpV4EmbeddedLdl;
    pub const VERSION: u16 = EMBEDDED_QP_PLAN_VERSION;

    /// Validates the standalone embedded plan payload.
    pub fn validate(&self) -> Result<(), BytecodeError> {
        if self.profile != Self::PROFILE {
            return Err(BytecodeError::Decode(format!(
                "unsupported embedded QP plan profile: expected {:?}, found {:?}",
                Self::PROFILE,
                self.profile
            )));
        }
        if self.version != Self::VERSION {
            return Err(BytecodeError::Decode(format!(
                "unsupported embedded QP plan version: expected {}, found {}",
                Self::VERSION,
                self.version
            )));
        }
        self.parameters.validate()?;
        self.ldl_plan.validate()?;
        Ok(())
    }
}

/// Fixed-size mapped-bytecode header stored before every archived payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Archive, Serialize, Deserialize)]
pub struct BytecodeHeader {
    /// Payload alignment in bytes.
    ///
    /// This field is encoded as a little-endian `u16` and is checked while
    /// finalizing compiler output before the payload is trusted.
    pub payload_alignment: u16,
    /// Exact entry-traversal QP visit count, encoded in header bytes 12..16 as
    /// little-endian `u32`. Compact13/AD4 are unreleased schemas: these formerly
    /// reserved bytes now require graph-validated metadata, not zero padding.
    pub qp_execution_capacity: u32,
}

impl BytecodeHeader {
    fn write_into(self, bytes: &mut Vec<u8>, magic: &[u8; 8], version: u16) {
        bytes.extend_from_slice(magic);
        bytes.extend_from_slice(&version.to_le_bytes());
        bytes.extend_from_slice(&self.payload_alignment.to_le_bytes());
        bytes.extend_from_slice(&self.qp_execution_capacity.to_le_bytes());
    }
}
fn payload_start_offset(payload_alignment: usize) -> usize {
    let payload_alignment = payload_alignment.max(1);
    let padding = (payload_alignment - HEADER_SIZE % payload_alignment) % payload_alignment;
    HEADER_SIZE + padding
}

#[cfg(feature = "std")]
fn version_from_header(bytes: &[u8], magic: &[u8; 8]) -> u16 {
    let version_bytes: [u8; 2] = bytes[magic.len()..magic.len() + 2]
        .try_into()
        .expect("header size includes version bytes");
    u16::from_le_bytes(version_bytes)
}

/// Alignment required for directly mapping an archived [`BytecodeModule`].
pub const ARCHIVED_MODULE_ALIGNMENT: usize = align_of::<ArchivedBytecodeModule>();

/// Fixed-alignment byte wrapper for embedding archived modules in static storage.
#[repr(C, align(16))]
pub struct AlignedModuleBytes<const N: usize> {
    bytes: [u8; N],
}

impl<const N: usize> AlignedModuleBytes<N> {
    /// Wraps already-aligned bytes for direct archived access.
    pub const fn new(bytes: [u8; N]) -> Self {
        Self { bytes }
    }

    /// Returns the underlying byte slice.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }
}

impl<const N: usize> AsRef<[u8]> for AlignedModuleBytes<N> {
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

mod layer;
mod module;

pub use layer::*;
pub use module::*;

/// Row-indexed sparse bilinear coefficients.
#[derive(Debug, Clone, PartialEq, Archive, Serialize, Deserialize)]
pub struct BilinearTerms {
    /// CSR row boundaries; length is the output row count plus one.
    pub row_offsets: Vec<u32>,
    pub left: Vec<u16>,
    pub right: Vec<u16>,
    pub coefficient: Vec<f32>,
}

impl BilinearTerms {
    pub fn try_from_row_major_array<const ROW_COUNT: usize, const COLUMN_COUNT: usize>(
        data: &[[f32; ROW_COUNT]; COLUMN_COUNT],
    ) -> Result<Self, BytecodeError> {
        if ROW_COUNT >= u16::MAX as usize || COLUMN_COUNT >= u16::MAX as usize {
            return Err(BytecodeError::Encode("array too large".into()));
        }
        let mut row_offsets = Vec::with_capacity(ROW_COUNT + 1);
        let mut left = Vec::new();
        let mut right = Vec::new();
        let mut coefficient = Vec::new();
        row_offsets.push(0);
        for row in 0..ROW_COUNT {
            for (column, values) in data.iter().enumerate() {
                let value = values[row];
                if value != 0.0 {
                    left.push(column as u16);
                    right.push(u16::MAX);
                    coefficient.push(value);
                }
            }
            row_offsets.push(
                u32::try_from(left.len())
                    .map_err(|_| BytecodeError::Encode("too many bilinear terms".into()))?,
            );
        }
        Ok(Self {
            row_offsets,
            left,
            right,
            coefficient,
        })
    }
}

/// Errors raised while finalizing an encoded bytecode header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum BytecodeHeaderError {
    #[error("bytecode header too short")]
    TooShort,
    #[error("bytecode magic mismatch")]
    MagicMismatch,
    #[error("unsupported bytecode version: {found}")]
    UnsupportedVersion { found: u16 },
    #[error("invalid bytecode payload alignment: {actual}")]
    InvalidPayloadAlignment { actual: u16 },
    #[error("bytecode payload alignment too small: minimum {minimum}, got {actual}")]
    PayloadAlignmentTooSmall { minimum: usize, actual: usize },
    #[error(
        "bytecode archive payload too short: expected at least {expected} bytes, got {actual}"
    )]
    PayloadTooShort { expected: usize, actual: usize },
    #[error("bytecode archive payload must be {expected}-byte aligned, got remainder {actual}")]
    PayloadMisaligned { expected: usize, actual: usize },
}

/// Maximum admitted per-call QP diagnostic records, independent of graph size.
pub const ARCHIVE_MAX_QP_EXECUTIONS: u32 = 1 << 20;

/// Typed admission failures for the physical call graph's expanded QP count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum QpExecutionCapacityError {
    #[error("invalid, recursive, or excessively deep QP execution call graph")]
    InvalidGraph,
    #[error("QP execution count overflows u32")]
    Overflow,
    #[error("QP execution count {required} exceeds admission limit {maximum}")]
    ResourceLimit { required: u32, maximum: u32 },
}

/// Errors raised while encoding, decoding, or validating bytecode payloads.
#[derive(Debug, Error)]
pub enum BytecodeError {
    #[error("failed to encode bytecode module: {0}")]
    Encode(String),
    #[error("failed to decode bytecode module: {0}")]
    Decode(String),
    #[error("invalid bytecode header: {0}")]
    Header(#[from] BytecodeHeaderError),
    #[error("invalid QP execution capacity: {0}")]
    QpExecutionCapacity(#[from] QpExecutionCapacityError),
    #[cfg(feature = "std")]
    #[error("failed to load bytecode artifact: {0}")]
    Load(#[source] alloc::boxed::Box<ArtifactLoadError>),
}

mod artifact;
pub use self::codec::{
    encode_autodiff_module, encode_module, required_qp_execution_capacity,
    required_reverse_tape_bytes,
};
pub use archived::{bind_autodiff_module, bind_module};
#[cfg(feature = "std")]
pub use artifact::{CompiledArtifact, LoadedArtifact};
pub use artifact::{
    ARCHIVE_MAX_FRAME_DEPTH, ARCHIVE_MAX_FUNCTIONS, ARCHIVE_MAX_LOCAL_INDEX, ARCHIVE_MAX_PHASES,
    ARCHIVE_MAX_TERMS, ARCHIVE_MAX_WORKSPACE,
};
mod archived;
mod validated;
pub use artifact::{
    CallInputBindingKind, FunctionHeader, LegacyScalarOp, ModuleHeader, OwnedModel, PhaseHeader,
    PhaseKind, ProgramHeader, HOMOGENEOUS_TERM_INDEX,
};
pub use validated::{
    ArtifactInspection, ArtifactLoadError, ArtifactValidationKind, IoInspection, QpInspection,
    RuntimeCapabilities, ValidatedArtifact,
};
mod codec;
mod convert;
mod validate;

#[allow(unused_imports)]
use self::{codec::*, convert::*, validate::*};

#[cfg(test)]
mod tests;
