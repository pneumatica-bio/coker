use coker_qp::QpSolveStatus;
use coker_runtime::{ExecutionProfile, QpDiagnostic};
use core::mem::size_of;

pub const ABI_VERSION: u32 = 1;
pub const OK: u32 = 0;
pub const INVALID_ARGUMENT: u32 = 1;
#[cfg(feature = "std")]
pub const INVALID_ARTIFACT: u32 = 2;
pub const UNSUPPORTED: u32 = 3;
pub const STORAGE: u32 = 4;
pub const WORKSPACE: u32 = 5;
pub const BUFFER_LENGTH: u32 = 6;
pub const OVERLAP: u32 = 7;
pub const QP_OUTCOME: u32 = 8;
pub const EXECUTION: u32 = 9;
pub const PANIC: u32 = 10;
pub const NOT_INITIALIZED: u32 = 11;
pub const ABI_MISMATCH: u32 = 12;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CokerStorageRequirements {
    pub struct_size: u32,
    pub abi_version: u32,
    pub bytes: usize,
    pub alignment: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CokerRuntimeInfo {
    pub struct_size: u32,
    pub abi_version: u32,
    pub features: u32,
    pub standard_format_version: u32,
    pub autodiff_format_version: u32,
    pub archive_pointer_bits: u32,
    pub float_bits: u32,
    pub little_endian: u32,
    pub version: [u8; 32],
    pub target: [u8; 128],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CokerArtifactInfo {
    pub struct_size: u32,
    pub abi_version: u32,
    pub profile: u32,
    pub format_version: u32,
    pub capabilities: u32,
    pub reserved: u32,
    pub format_magic: [u8; 8],
    pub artifact_bytes: usize,
    pub archive_alignment: usize,
    pub workspace_bytes: usize,
    pub workspace_alignment: usize,
    pub input_count: usize,
    pub output_count: usize,
    pub input_length: usize,
    pub output_length: usize,
    pub qp_capacity: usize,
    pub instance_bytes: usize,
    pub instance_alignment: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CokerIoInfo {
    pub struct_size: u32,
    pub abi_version: u32,
    pub index: usize,
    pub flat_offset: usize,
    pub length: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CokerExecutionReport {
    pub struct_size: u32,
    pub abi_version: u32,
    pub qp_status: u32,
    pub output_valid: u32,
    pub iterations: i32,
    pub reserved: u32,
    pub primal_residual: f32,
    pub dual_residual: f32,
    pub qp_count: usize,
    pub failed_qps: usize,
}

impl CokerExecutionReport {
    pub fn invalid() -> Self {
        Self {
            struct_size: size_of::<Self>() as u32,
            abi_version: ABI_VERSION,
            qp_status: 4,
            output_valid: 0,
            iterations: 0,
            reserved: 0,
            primal_residual: 0.0,
            dual_residual: 0.0,
            qp_count: 0,
            failed_qps: 0,
        }
    }

    pub fn from_profile(report: ExecutionProfile) -> Self {
        Self {
            qp_status: qp_code(report.qp_status),
            output_valid: u32::from(report.output_valid),
            iterations: report.qp_iterations,
            primal_residual: report.qp_primal_residual,
            dual_residual: report.qp_dual_residual,
            qp_count: report.qp_count,
            failed_qps: report.failed_qps,
            ..Self::invalid()
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CokerQpDiagnostic {
    pub struct_size: u32,
    pub abi_version: u32,
    pub qp_status: u32,
    pub output_valid: u32,
    pub iterations: i32,
    pub executable_id: u32,
    pub layer_index: usize,
    pub primal_residual: f32,
    pub dual_residual: f32,
    pub certificate_present: u32,
    pub certificate_valid: u32,
    pub multiplier_l1_norm: f64,
    pub stationarity_residual: f64,
    pub stationarity_margin: f64,
    pub contradiction: f64,
    pub contradiction_margin: f64,
    pub minimum_inequality_multiplier: f64,
    pub nonnegative_margin: f64,
}

impl CokerQpDiagnostic {
    pub fn from_native(record: QpDiagnostic) -> Self {
        let mut out = Self {
            struct_size: size_of::<Self>() as u32,
            abi_version: ABI_VERSION,
            qp_status: qp_code(record.status),
            output_valid: u32::from(record.output_valid),
            iterations: record.iterations,
            executable_id: u32::from(record.executable_id),
            layer_index: record.layer_index,
            primal_residual: record.primal_residual,
            dual_residual: record.dual_residual,
            certificate_present: 0,
            certificate_valid: 0,
            multiplier_l1_norm: 0.0,
            stationarity_residual: 0.0,
            stationarity_margin: 0.0,
            contradiction: 0.0,
            contradiction_margin: 0.0,
            minimum_inequality_multiplier: 0.0,
            nonnegative_margin: 0.0,
        };
        if let Some(certificate) = record.certificate {
            out.certificate_present = 1;
            out.certificate_valid = u32::from(certificate.valid);
            out.multiplier_l1_norm = certificate.multiplier_l1_norm;
            out.stationarity_residual = certificate.stationarity_residual;
            out.stationarity_margin = certificate.stationarity_margin;
            out.contradiction = certificate.contradiction;
            out.contradiction_margin = certificate.contradiction_margin;
            out.minimum_inequality_multiplier = certificate.minimum_inequality_multiplier;
            out.nonnegative_margin = certificate.nonnegative_margin;
        }
        out
    }
}

fn qp_code(status: QpSolveStatus) -> u32 {
    match status {
        QpSolveStatus::Solved => 0,
        QpSolveStatus::IterationLimit => 1,
        QpSolveStatus::PrimalInfeasible => 2,
        QpSolveStatus::NumericalFailure => 3,
        QpSolveStatus::InvalidInput => 4,
    }
}
