#![no_std]
// Sparse numerical kernels use coupled indexed buffers; grouping their
// caller-provided workspace into wrapper types would obscure ownership.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

//! Allocation-free sparse quadratic-programming primitives.
//!
//! This crate accepts only compressed sparse column (CSC) matrix storage. Its
//! public APIs borrow caller-owned problem data and workspace so setup, updates,
//! and solves can remain usable in `no_std` embedded applications.
//!
//! [`Solver`] cold-initializes newly bound workspaces. Explicit primal warm
//! starts initialize only the primal point; full reuse additionally requires
//! retained scaled primal, dual, slack, and inequality-multiplier state from a
//! successful solve under the same plan and preconditioning. Invalid retained
//! numerical state produces [`QpSolveStatus::NumericalFailure`], not a cold
//! fallback. [`Solver::solve_with_entry_observer`] observes initialized state
//! before any predictor or iteration work without allocating.

mod csc;
mod initialization;
mod ldl;
mod mehrotra;
mod ordering;
mod penalty_update;
mod pmm;
mod precondition;
mod reduced_kkt;
mod regularization;
mod residuals;
mod ruiz;
mod simd;
mod solver;
mod termination;

#[cfg(test)]
mod numerical_test_support;

#[cfg(test)]
mod warm_state_tests;

pub use solver::numerics::solve_kkt_ldl;
pub use solver::{
    CanonicalQpProblem, CanonicalSetupState, KktPlan, QpSolveStatus, SetupError, SolveReport,
    Solver, Workspace,
};

pub use initialization::{initialize_eq12, InitializationError};
pub use ldl::{analyze_upper, factor_upper, solve_ldl, LdlError, LdlNumeric, LdlSymbolic};
pub use mehrotra::{
    affine_fraction_to_boundary, corrector_complementarity_residual, cubic_centering_parameter,
    fraction_to_boundary, reconstruct_slack, reconstruct_slack_from_activity, update_dual,
    update_primal,
};
pub use ordering::{amd_order, OrderingError};
pub use penalty_update::{estimate_complementarity_reduction, PenaltyState, PenaltyUpdateError};
pub use pmm::{PmmError, PmmSettings, PmmState};
pub use reduced_kkt::{
    assemble_equality, assemble_inequality, assemble_primal, scatter_add, CscScatterMap,
    DiagonalScatterMap, ReducedKktError,
};
pub use regularization::{
    RegularizationError, RegularizationParameters, RegularizationPolicy, RegularizationState,
};
pub use residuals::{build_reduced_rhs, compute_equation_six_residuals, ResidualError};
pub use ruiz::{
    apply_constraints, apply_hessian, apply_linear, equilibrate, RuizConfig, RuizError, RuizScales,
};
pub use termination::{
    evaluate_termination, verify_primal_farkas_certificate, FarkasCertificateError,
    FarkasCertificateReport, PrimalFarkasProblem, TerminationError, TerminationProblem,
    TerminationReport, TerminationTolerances,
};

pub use precondition::{PreconditionerError, StaticPreconditioner};

pub use csc::{CscError, CscMatrix, CscPattern};
