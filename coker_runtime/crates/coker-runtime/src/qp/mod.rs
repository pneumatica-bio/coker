#[cfg(feature = "autodiff")]
mod derivative;
mod embedded;
#[cfg(feature = "autodiff")]
pub(crate) use derivative::{
    solve_active_set_jvp, solve_active_set_vjp, ActiveSetQp, QpDerivativeScratch, QpJvpDirection,
    QpJvpOutput, QpParameterCotangent, QpVjpCotangent,
};
#[cfg(feature = "test-support")]
pub(crate) use embedded::with_expected_warm_start;
pub(crate) use embedded::{
    direct_state_layout, execute_direct_layer_state, initialize_direct_layer_state,
};
#[cfg(feature = "autodiff")]
pub(crate) use embedded::{
    execute_direct_layer_jvp, execute_direct_layer_vjp, DirectLayerJvpContext,
    DirectLayerVjpContext,
};

use coker_qp::{FarkasCertificateReport, QpSolveStatus};

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct QpSolveDiagnostics {
    pub status: QpSolveStatus,
    pub iterations: i32,
    pub primal_residual: f32,
    pub dual_residual: f32,
    pub certificate: Option<FarkasCertificateReport>,
}
