use crate::mehrotra::{
    corrector_complementarity_residual, cubic_centering_parameter, fraction_to_boundary,
    reconstruct_slack, update_primal,
};
use crate::pmm::{PmmSettings, PmmState};
use crate::termination::{
    direct_primal_farkas_certificate, verify_primal_farkas_certificate, FarkasCertificateReport,
    PrimalFarkasProblem,
};
use crate::{CscError, CscMatrix, LdlSymbolic, PreconditionerError, StaticPreconditioner};

use numerics::{
    all_finite, all_not_nan, assemble_kkt_direct, canonical_inequality, check_workspace,
    duality_gap, finite_metric, max_abs, original_residuals, residuals_canonical, sanitize_finite,
    scaled_bound, scaled_constraint_entry, solve_kkt_retry, termination_limits,
};

/// Upper-CSC pattern, symbolic LDL analysis, and direct numeric slot maps.
#[derive(Clone, Copy)]
pub struct KktPlan<'a> {
    pub pattern: crate::CscPattern<'a>,
    pub symbolic: LdlSymbolic<'a>,
    /// KKT slots corresponding to P CSC values.
    pub p_to_kkt: &'a [u32],
    /// KKT slots corresponding to equality CSC values.
    pub e_to_kkt: &'a [u32],
    /// KKT slots corresponding to upper-inequality CSC values.
    pub g_to_kkt: &'a [u32],
    /// KKT diagonal slots for rho regularization.
    pub rho_to_kkt: &'a [u32],
}

/// Canonical convex quadratic program:
/// `min .5 x'Px + q'x` subject to `E x = d` and `G x <= h`.
#[derive(Clone, Copy)]
pub struct CanonicalQpProblem<'a> {
    pub hessian: CscMatrix<'a>,
    pub linear: &'a [f32],
    /// Equality matrix `E` in CSC form.
    pub equalities: CscMatrix<'a>,
    /// Upper-inequality matrix `G` in CSC form.
    pub inequalities: CscMatrix<'a>,
    pub equality_rhs: &'a [f32],
    pub inequality_rhs: &'a [f32],
}

impl<'a> CanonicalQpProblem<'a> {
    /// Validates canonical dimensions and sparse matrix structure.
    pub fn validate(&self) -> Result<(), SetupError> {
        let n = self.hessian.pattern().columns();
        let p = self.equality_rhs.len();
        let mi = self.inequality_rhs.len();
        if self.equalities.pattern().columns() != n
            || self.inequalities.pattern().columns() != n
            || self.equalities.pattern().rows() != p
            || self.inequalities.pattern().rows() != mi
            || self.linear.len() != n
        {
            return Err(SetupError::InvalidParameter);
        }
        self.hessian.validate()?;
        self.equalities.validate()?;
        self.inequalities.validate()?;
        Ok(())
    }
}

/// Caller-owned state and all sparse factorization workspace.
pub struct Workspace<'a> {
    pub primal: &'a mut [f32],
    pub dual: &'a mut [f32],
    pub kkt_values: &'a mut [f32],
    pub rhs: &'a mut [f32],
    pub ldl_scratch: &'a mut [f32],
    pub ldl_row_indices: &'a mut [u32],
    pub ldl_values: &'a mut [f32],
    pub ldl_d: &'a mut [f32],
    pub ldl_work: &'a mut [f32],
    pub ldl_pattern: &'a mut [u32],
    pub ldl_flag: &'a mut [u32],
    pub ldl_column_counts: &'a mut [u32],
    pub x: &'a mut [f32],
    pub y: &'a mut [f32],
    pub z: &'a mut [f32],
    pub s: &'a mut [f32],
    pub dy: &'a mut [f32],
    pub dz: &'a mut [f32],
    pub ds: &'a mut [f32],
    pub predictor: &'a mut [f32],
    pub corrector: &'a mut [f32],
    pub primal_residual: &'a mut [f32],
    pub dual_residual: &'a mut [f32],
    pub equality_scratch: &'a mut [f32],
    pub inequality_scratch: &'a mut [f32],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SetupError {
    Csc(CscError),
    Preconditioner(PreconditionerError),
    WorkspaceTooSmall,
    InvalidParameter,
}
impl From<CscError> for SetupError {
    fn from(e: CscError) -> Self {
        Self::Csc(e)
    }
}
impl From<PreconditionerError> for SetupError {
    fn from(e: PreconditionerError) -> Self {
        Self::Preconditioner(e)
    }
}

/// Terminal outcome of a completed numerical QP solve.
///
/// Input validation, workspace, and artifact failures are reported through
/// `Result` APIs rather than this enum.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum QpSolveStatus {
    /// The requested tolerances were reached.
    Solved,
    /// A valid Farkas certificate proves the primal constraints are infeasible.
    PrimalInfeasible,
    /// The iteration budget expired without convergence or a valid certificate.
    IterationLimit,
    /// Numerical instability prevented a reliable result.
    NumericalFailure,
    /// The numerical solve could not proceed because inputs were invalid.
    #[default]
    InvalidInput,
}
impl QpSolveStatus {
    /// Stable text representation for language bindings and diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Solved => "solved",
            Self::PrimalInfeasible => "primal_infeasible",
            Self::IterationLimit => "iteration_limit",
            Self::NumericalFailure => "numerical_failure",
            Self::InvalidInput => "invalid_input",
        }
    }
}

impl core::fmt::Display for QpSolveStatus {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.as_str())
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolveReport {
    pub status: QpSolveStatus,
    pub iterations: usize,
    pub primal_residual: f32,
    pub dual_residual: f32,
    pub duality_gap: f32,
    /// Primal Farkas verification performed after an iteration limit.
    ///
    /// This is present only when the normal solver exhausted its budget.
    pub certificate: Option<FarkasCertificateReport>,
}
/// Immutable dimensions and sparse-plan facts validated once for a canonical
/// problem. The state contains no borrowed data and can therefore be retained
/// by an allocation-free caller between executions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CanonicalSetupState {
    n: usize,
    p: usize,
    mi: usize,
    hessian_nnz: usize,
    constraint_nnz: usize,
    kkt_nnz: usize,
    l_nnz: usize,
}

impl CanonicalSetupState {
    /// Reconstructs setup facts from an already validated immutable sparse plan.
    ///
    /// # Safety
    ///
    /// The canonical dimensions, sparse patterns, symbolic factorization and KKT
    /// maps must satisfy all invariants checked by [`Self::validate`]. Numeric
    /// coefficients must satisfy the canonical problem's validation requirements.
    pub unsafe fn from_validated_plan(problem: &CanonicalQpProblem<'_>, plan: KktPlan<'_>) -> Self {
        Self {
            n: problem.hessian.pattern().columns(),
            p: problem.equality_rhs.len(),
            mi: problem.inequality_rhs.len(),
            hessian_nnz: problem.hessian.pattern().nnz(),
            constraint_nnz: problem.equalities.pattern().nnz()
                + problem.inequalities.pattern().nnz(),
            kkt_nnz: plan.pattern.nnz(),
            l_nnz: plan.symbolic.l_nnz(),
        }
    }

    /// Validates canonical dimensions and the archived KKT plan, returning
    /// compact facts suitable for later solver rebinding.
    pub fn validate(
        problem: &CanonicalQpProblem<'_>,
        plan: KktPlan<'_>,
    ) -> Result<Self, SetupError> {
        problem.validate()?;
        let n = problem.hessian.pattern().columns();
        let p = problem.equality_rhs.len();
        let mi = problem.inequality_rhs.len();
        let k = n
            .checked_add(p)
            .and_then(|v| v.checked_add(mi))
            .ok_or(SetupError::InvalidParameter)?;
        let maps_empty = plan.p_to_kkt.is_empty()
            && plan.e_to_kkt.is_empty()
            && plan.g_to_kkt.is_empty()
            && plan.rho_to_kkt.is_empty();
        if !maps_empty
            && (plan.p_to_kkt.len() != problem.hessian.pattern().nnz()
                || plan.e_to_kkt.len() != problem.equalities.pattern().nnz()
                || plan.g_to_kkt.len() != problem.inequalities.pattern().nnz()
                || plan.rho_to_kkt.len() != p + mi
                || plan
                    .p_to_kkt
                    .iter()
                    .chain(plan.e_to_kkt.iter())
                    .chain(plan.g_to_kkt.iter())
                    .chain(plan.rho_to_kkt.iter())
                    .any(|&slot| slot as usize >= plan.pattern.nnz()))
        {
            return Err(SetupError::InvalidParameter);
        }
        plan.pattern.validate()?;
        plan.symbolic
            .validate(k)
            .map_err(|_| SetupError::WorkspaceTooSmall)?;
        // SAFETY: the complete canonical problem and plan were checked above.
        Ok(unsafe { Self::from_validated_plan(problem, plan) })
    }
}

pub struct Solver<'a> {
    problem: CanonicalQpProblem<'a>,
    plan: KktPlan<'a>,
    preconditioner: Option<StaticPreconditioner<'a>>,
    tolerance: f32,
    max_iterations: usize,
    ldl_pivot_tolerance: f32,
    warm_start_enabled: bool,
    retained_warm_state_initialized: bool,
    primal_warm_start_initialized: bool,
    report: SolveReport,
    pmm_delta: f32,
    pmm_rho: f32,
    pmm_delta_min: f32,
    pmm_rho_min: f32,
    pmm_enabled: bool,
}
impl<'a> Solver<'a> {
    /// Sets up a canonical problem, validating its immutable sparse plan.
    pub fn setup_canonical(
        problem: CanonicalQpProblem<'a>,
        plan: KktPlan<'a>,
        preconditioner: Option<StaticPreconditioner<'a>>,
        workspace: &mut Workspace<'_>,
    ) -> Result<Self, SetupError> {
        let state = CanonicalSetupState::validate(&problem, plan)?;
        Self::setup_canonical_with_state(problem, plan, preconditioner, workspace, state)
    }

    /// Rebinds numeric slices to a previously validated canonical sparse plan.
    ///
    /// `state` must have been produced for the same archived problem and plan.
    /// This method retains no references after returning and performs no heap
    /// allocation.
    pub fn setup_canonical_with_state(
        problem: CanonicalQpProblem<'a>,
        plan: KktPlan<'a>,
        preconditioner: Option<StaticPreconditioner<'a>>,
        workspace: &mut Workspace<'_>,
        state: CanonicalSetupState,
    ) -> Result<Self, SetupError> {
        if state.n != problem.hessian.pattern().columns()
            || state.p != problem.equality_rhs.len()
            || state.p + state.mi
                != problem.equalities.pattern().rows() + problem.inequalities.pattern().rows()
            || state.hessian_nnz != problem.hessian.pattern().nnz()
            || state.constraint_nnz
                != problem.equalities.pattern().nnz() + problem.inequalities.pattern().nnz()
            || plan.pattern.nnz() != state.kkt_nnz
            || plan.symbolic.l_nnz() != state.l_nnz
        {
            return Err(SetupError::InvalidParameter);
        }
        let n = state.n;
        let p = state.p;
        let mi = state.mi;
        if let Some(pre) = preconditioner {
            pre.validate(n, p + mi)?;
        }
        check_workspace(
            workspace,
            n,
            p + mi,
            p,
            mi,
            plan.pattern.nnz(),
            plan.symbolic.l_nnz(),
        )?;
        Ok(Self {
            problem,
            plan,
            preconditioner,
            tolerance: 1e-4,
            max_iterations: 50,
            ldl_pivot_tolerance: 1.0e-7,
            warm_start_enabled: true,
            retained_warm_state_initialized: false,
            primal_warm_start_initialized: false,
            pmm_delta: 1.0e-4,
            pmm_rho: 1.0e-4,
            pmm_delta_min: 1.0e-6,
            pmm_rho_min: 1.0e-6,
            pmm_enabled: true,
            report: SolveReport {
                status: QpSolveStatus::IterationLimit,
                iterations: 0,
                primal_residual: f32::INFINITY,
                dual_residual: f32::INFINITY,
                duality_gap: f32::INFINITY,
                certificate: None,
            },
        })
    }
    /// Configures PMM penalty and proximal regularization, including Algorithm 2 floors.
    pub fn set_pmm_parameters(&mut self, settings: PmmSettings) -> Result<(), SetupError> {
        if PmmSettings::new(
            settings.delta,
            settings.rho,
            settings.delta_min,
            settings.rho_min,
        )
        .is_err()
        {
            return Err(SetupError::InvalidParameter);
        }
        self.pmm_delta = settings.delta;
        self.pmm_rho = settings.rho;
        self.pmm_delta_min = settings.delta_min;
        self.pmm_rho_min = settings.rho_min;
        self.pmm_enabled = true;
        Ok(())
    }
    /// Changes stopping controls without changing the sparse plan.
    pub fn set_parameters(
        &mut self,
        tolerance: f32,
        max_iterations: usize,
    ) -> Result<(), SetupError> {
        if !tolerance.is_finite() || tolerance <= 0.0 || max_iterations == 0 {
            return Err(SetupError::InvalidParameter);
        }
        self.tolerance = tolerance;
        self.max_iterations = max_iterations;
        Ok(())
    }
    /// Sets the LDL pivot tolerance used for each numeric factorization.
    pub fn set_ldl_pivot_tolerance(&mut self, tolerance: f32) -> Result<(), SetupError> {
        if !tolerance.is_finite() || tolerance <= 0.0 {
            return Err(SetupError::InvalidParameter);
        }
        self.ldl_pivot_tolerance = tolerance;
        Ok(())
    }

    /// Controls whether explicitly initialized primal or full retained state
    /// can be used for the next solve. Disabling this forces cold initialization.
    pub fn set_warm_start(&mut self, enabled: bool) {
        self.warm_start_enabled = enabled;
    }

    /// Marks the workspace's scaled `x`, `y`, `s`, and `z` as retained state.
    ///
    /// The state must come from a successful solve under the same sparse plan
    /// and preconditioner. A newly set-up solver starts with this marker false.
    /// Numerical failures clear the marker; successful solves set it true.
    /// Full reuse also requires [`Self::set_warm_start`] to be enabled.
    pub fn set_retained_warm_state(&mut self, initialized: bool) {
        self.retained_warm_state_initialized = initialized;
        if !initialized {
            self.primal_warm_start_initialized = false;
        }
    }

    /// Enables or disables adaptive PMM parameter updates.
    pub fn set_pmm_enabled(&mut self, enabled: bool) {
        self.pmm_enabled = enabled;
    }
    /// Installs a caller-provided primal warm start.
    pub fn warm_start(
        &mut self,
        primal: &[f32],
        workspace: &mut Workspace<'_>,
    ) -> Result<(), SetupError> {
        if primal.len() != workspace.primal.len() {
            return Err(SetupError::WorkspaceTooSmall);
        }
        workspace.primal.copy_from_slice(primal);
        workspace.x.copy_from_slice(primal);
        self.primal_warm_start_initialized = true;
        self.retained_warm_state_initialized = false;
        Ok(())
    }
    /// Solves the QP predictor-corrector equations.
    pub fn solve(&mut self, w: &mut Workspace<'_>) -> SolveReport {
        self.solve_with_entry_observer(w, |_, _, _, _| {})
    }

    /// Solves while observing the state actually consumed by the iterations.
    ///
    /// The observer runs after cold or retained initialization and its numeric
    /// validation, but before predictor initialization. The borrowed slices are
    /// scaled primal `x`, combined dual `y`, and active inequality multipliers
    /// `z`. The flag denotes full retained reuse, not a primal-only warm start.
    /// Invalid inputs or numerical state return without invoking the observer.
    /// No allocation or additional sparse-plan validation is performed.
    pub fn solve_with_entry_observer(
        &mut self,
        w: &mut Workspace<'_>,
        observer: impl FnOnce(&[f32], &[f32], &[f32], bool),
    ) -> SolveReport {
        let retained_warm = self.warm_start_enabled && self.retained_warm_state_initialized;
        let primal_warm = self.warm_start_enabled && self.primal_warm_start_initialized;
        // Only a successfully completed solve may make this state reusable.
        self.retained_warm_state_initialized = false;
        self.primal_warm_start_initialized = false;
        let n = self.problem.hessian.pattern().columns();
        let m =
            self.problem.equalities.pattern().rows() + self.problem.inequalities.pattern().rows();
        let p = self.problem.equality_rhs.len();
        let mi = self.problem.inequality_rhs.len();
        let k = n + p + mi;
        if check_workspace(
            w,
            n,
            m,
            p,
            mi,
            self.plan.pattern.nnz(),
            self.plan.symbolic.l_nnz(),
        )
        .is_err()
        {
            self.report = SolveReport {
                status: QpSolveStatus::InvalidInput,
                iterations: 0,
                primal_residual: f32::MAX,
                dual_residual: f32::MAX,
                duality_gap: f32::MAX,
                certificate: None,
            };
            return self.report;
        }
        if !all_finite(self.problem.linear)
            || !all_not_nan(self.problem.equality_rhs)
            || !all_not_nan(self.problem.inequality_rhs)
            || !all_finite(self.problem.hessian.values())
            || !all_finite(self.problem.equalities.values())
            || !all_finite(self.problem.inequalities.values())
        {
            return self.failure_report(0, 0.0, 0.0, 0.0);
        }
        if !retained_warm {
            if !primal_warm {
                w.primal.fill(0.0);
            }
            w.dual.fill(0.0);
            // A primal-only warm start does not initialize dual/slack state.
            if let Some(scale) = self.preconditioner {
                for i in 0..n {
                    w.x[i] = w.primal[i] / scale.variable_scale()[i];
                }
            } else {
                w.x.copy_from_slice(w.primal);
            }
            w.y.fill(0.0);
            for j in 0..mi {
                let (src, sign, bound) = canonical_inequality(&self.problem, j);
                let mut ax = 0.0;
                for i in 0..n {
                    ax += scaled_constraint_entry(&self.problem, src, i, self.preconditioner)
                        * w.x[i];
                }
                let bound = scaled_bound(bound, src, self.preconditioner);
                let sign = if let Some(scale) = self.preconditioner {
                    sign * scale.constraint_scale()[src]
                } else {
                    sign
                };
                let slack = (bound - sign * ax).max(1.0);
                w.s[j] = slack;
                // Keep the initial complementarity product near one so an
                // intentionally inactive 1e20 bound does not dominate the gap.
                w.z[j] = 1.0 / slack;
                w.y[src] += sign * w.z[j];
            }
        }
        if !all_finite(w.x)
            || !all_finite(w.y)
            || w.s[..mi]
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0)
            || w.z[..mi]
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return self.numerical_failure(w, 0, 0.0, 0.0, 0.0);
        }
        observer(w.x, w.y, &w.z[..mi], retained_warm);
        {
            let (xi, rest) = w.predictor.split_at_mut(n);
            let (lambda, nu) = rest.split_at_mut(p);
            xi.copy_from_slice(w.x);
            lambda[..p].copy_from_slice(&w.y[..p]);
            nu[..mi].copy_from_slice(&w.z[..mi]);
        }
        let (mut pmm_delta, mut pmm_rho) = (self.pmm_delta, self.pmm_rho);
        let (mut previous_primal, mut previous_dual, mut previous_gap) =
            (f32::INFINITY, f32::INFINITY, f32::INFINITY);
        let mut gap = f32::INFINITY;
        let (mut termination_primal, mut termination_dual) = (f32::INFINITY, f32::INFINITY);
        for iter in 0..self.max_iterations {
            let (xi, rest) = w.predictor.split_at(n);
            let (lambda, nu) = rest.split_at(p);
            // Scaled KKT residual equations (paper's primal/dual feasibility
            // and proximal residuals) are evaluated before each direction.
            residuals_canonical(
                &self.problem,
                w.x,
                w.y,
                w.s,
                w.z,
                pmm_delta,
                pmm_rho,
                xi,
                lambda,
                &nu[..mi],
                &mut w.primal_residual[..p + mi],
                w.dual_residual,
                w.equality_scratch,
                w.inequality_scratch,
                self.preconditioner,
            );
            let pr = max_abs(&w.primal_residual[..p + mi]);
            let dr = max_abs(w.dual_residual);
            gap = duality_gap(w.s, w.z, mi);
            // PMM residuals include proximal terms and therefore can be zero
            // at the minimizer of a regularized subproblem.  Stopping must
            // instead certify the original QP KKT residuals.
            (termination_primal, termination_dual) = original_residuals(
                &self.problem,
                w.x,
                w.y,
                w.s,
                w.equality_scratch,
                w.inequality_scratch,
                self.preconditioner,
            );
            if self.pmm_enabled && iter > 0 {
                let reduction = if mi == 0 {
                    // There is no complementarity measure for an unconstrained
                    // QP; a successful dual step still permits full PMM decay.
                    1.0
                } else if previous_gap > 0.0 && previous_gap.is_finite() {
                    (1.0 - gap / previous_gap).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                for j in 0..p {
                    w.dy[j] = w.y[j];
                }
                let (ok, new_delta, new_rho) = {
                    let settings =
                        PmmSettings::new(pmm_delta, pmm_rho, self.pmm_delta_min, self.pmm_rho_min)
                            .unwrap();
                    let (xi, rest) = w.predictor.split_at_mut(n);
                    let (lambda, nu) = rest.split_at_mut(p);
                    let mut state = PmmState::new(xi, lambda, &mut nu[..mi], settings).unwrap();
                    let result = state.algorithm2(
                        previous_primal,
                        pr,
                        previous_dual,
                        dr,
                        reduction,
                        w.x,
                        &w.dy[..p],
                        &w.z[..mi],
                    );
                    (result.is_ok(), state.delta, state.rho)
                };
                if !ok {
                    return self.numerical_failure(w, iter, pr, dr, gap);
                }
                pmm_delta = new_delta;
                pmm_rho = new_rho;
            }
            // Preserve the metrics from this iterate for Algorithm 2 on the
            // next pass. Without this update its previous values remain
            // infinite, so the paper's 95% progress test can never accept an
            // estimate or adapt either regularizer.
            previous_primal = pr;
            previous_dual = dr;
            previous_gap = gap;
            if !all_finite(&w.primal_residual[..p + mi])
                || !all_finite(w.dual_residual)
                || !pr.is_finite()
                || !dr.is_finite()
                || !gap.is_finite()
            {
                return self.numerical_failure(w, iter, pr, dr, gap);
            }
            // Termination uses scaled infinity norms and objective-gap scale;
            // unscale primal/dual outputs only after convergence is certified.
            let (a, b, c) = termination_limits(
                &self.problem,
                w.x,
                w.y,
                w.s,
                w.z,
                self.tolerance,
                w.equality_scratch,
                w.inequality_scratch,
                self.preconditioner,
            );
            if termination_primal <= a && termination_dual <= b && gap <= c {
                if let Some(scale) = self.preconditioner {
                    for i in 0..n {
                        w.primal[i] = scale.variable_scale()[i] * w.x[i];
                    }
                    for j in 0..m {
                        w.dual[j] = scale.objective_scale() * w.y[j] / scale.constraint_scale()[j];
                    }
                } else {
                    w.primal.copy_from_slice(w.x);
                    w.dual.copy_from_slice(w.y);
                }
                self.pmm_delta = pmm_delta;
                self.pmm_rho = pmm_rho;
                self.retained_warm_state_initialized = true;
                self.report = SolveReport {
                    status: QpSolveStatus::Solved,
                    iterations: iter,
                    primal_residual: termination_primal,
                    dual_residual: termination_dual,
                    duality_gap: gap,
                    certificate: None,
                };
                return self.report;
            }
            // Mehrotra affine direction: solve the residual-only Newton
            // system, then derive its complementarity step and step lengths.
            assemble_kkt_direct(
                &self.problem,
                self.plan,
                w.kkt_values,
                w.s,
                w.z,
                pmm_rho,
                pmm_delta,
                self.preconditioner,
            );
            if !all_finite(w.kkt_values) {
                return self.numerical_failure(w, iter, pr, dr, gap);
            }
            for i in 0..n {
                w.rhs[i] = -w.dual_residual[i];
            }
            for j in 0..p {
                w.rhs[n + j] = -w.primal_residual[j];
            }
            for j in 0..mi {
                w.rhs[n + p + j] = -w.primal_residual[p + j] + w.s[j];
            }
            if !all_finite(&w.rhs[..k])
                || solve_kkt_retry(self.plan, w, self.ldl_pivot_tolerance).is_err()
                || !all_finite(&w.rhs[..k])
            {
                return self.numerical_failure(w, iter, pr, dr, gap);
            }
            w.dy[..p].copy_from_slice(&w.rhs[n..n + p]);
            w.dz[..mi].copy_from_slice(&w.rhs[n + p..k]);
            for j in 0..mi {
                w.corrector[j] = -w.s[j] * w.z[j];
            }
            reconstruct_slack(
                &w.s[..mi],
                &w.z[..mi],
                &w.corrector[..mi],
                &w.dz[..mi],
                &mut w.ds[..mi],
            );
            if !all_finite(&w.dy[..p])
                || !all_finite(&w.dz[..mi])
                || !all_finite(&w.corrector[..mi])
                || !all_finite(&w.ds[..mi])
            {
                return self.numerical_failure(w, iter, pr, dr, gap);
            }
            // Corrector direction: use σ from the cubic centering equation and
            // include the affine-product term in complementarity residuals.
            let ap = fraction_to_boundary(&w.s[..mi], &w.ds[..mi], 0.995);
            let ad = fraction_to_boundary(&w.z[..mi], &w.dz[..mi], 0.995);
            let sigma = cubic_centering_parameter(
                &w.s[..mi],
                &w.z[..mi],
                &w.ds[..mi],
                &w.dz[..mi],
                ap,
                ad,
                gap,
            );
            if !ap.is_finite() || !ad.is_finite() || !sigma.is_finite() {
                return self.numerical_failure(w, iter, pr, dr, gap);
            }
            corrector_complementarity_residual(
                &w.s[..mi],
                &w.z[..mi],
                &w.ds[..mi],
                &w.dz[..mi],
                sigma,
                gap,
                &mut w.corrector[..mi],
            );
            for i in 0..n {
                w.rhs[i] = -w.dual_residual[i];
            }
            for j in 0..p {
                w.rhs[n + j] = -w.primal_residual[j];
            }
            for j in 0..mi {
                w.rhs[n + p + j] = -w.primal_residual[p + j] - w.corrector[j] / w.z[j];
            }
            if !all_finite(&w.rhs[..k])
                || solve_kkt_retry(self.plan, w, self.ldl_pivot_tolerance).is_err()
                || !all_finite(&w.rhs[..k])
            {
                return self.numerical_failure(w, iter, pr, dr, gap);
            }
            w.dy[..p].copy_from_slice(&w.rhs[n..n + p]);
            w.dz[..mi].copy_from_slice(&w.rhs[n + p..k]);
            reconstruct_slack(
                &w.s[..mi],
                &w.z[..mi],
                &w.corrector[..mi],
                &w.dz[..mi],
                &mut w.ds[..mi],
            );
            let ap = fraction_to_boundary(&w.s[..mi], &w.ds[..mi], 0.995);
            let ad = fraction_to_boundary(&w.z[..mi], &w.dz[..mi], 0.995);
            if !ap.is_finite() || !ad.is_finite() {
                return self.numerical_failure(w, iter, pr, dr, gap);
            }
            update_primal(w.x, &w.rhs[..n], ap);
            for j in 0..p {
                let src = j;
                w.y[src] += ad * w.dy[j];
            }
            for j in 0..mi {
                let (src, sign, _) = canonical_inequality(&self.problem, j);
                let old = w.z[j];
                w.s[j] = (w.s[j] + ap * w.ds[j]).max(1e-7);
                w.z[j] = (w.z[j] + ad * w.dz[j]).max(1e-7);
                w.y[src] += sign * (w.z[j] - old);
            }
            if !all_finite(w.x)
                || !all_finite(w.y)
                || !all_finite(&w.s[..mi])
                || !all_finite(&w.z[..mi])
            {
                return self.numerical_failure(w, iter, pr, dr, gap);
            }
        }
        self.pmm_delta = pmm_delta;
        self.pmm_rho = pmm_rho;
        if let Some(scale) = self.preconditioner {
            for i in 0..n {
                w.primal[i] = scale.variable_scale()[i] * w.x[i];
            }
            for j in 0..m {
                w.dual[j] = scale.objective_scale() * w.y[j] / scale.constraint_scale()[j];
            }
        } else {
            w.primal.copy_from_slice(w.x);
            w.dual.copy_from_slice(w.y);
        }
        let certificate_problem = PrimalFarkasProblem {
            equalities: self.problem.equalities,
            inequalities: self.problem.inequalities,
            equality_rhs: self.problem.equality_rhs,
            inequality_rhs: self.problem.inequality_rhs,
        };
        let mut certificate = verify_primal_farkas_certificate(
            certificate_problem,
            &w.y[..p],
            &w.z[..mi],
            self.preconditioner,
        )
        .ok();
        if !certificate.is_some_and(|report| report.valid) {
            certificate = direct_primal_farkas_certificate(certificate_problem)
                .ok()
                .flatten()
                .or(certificate);
        }
        let status = status_after_iteration_limit(certificate);
        self.report = SolveReport {
            status,
            iterations: self.max_iterations,
            primal_residual: termination_primal,
            dual_residual: termination_dual,
            duality_gap: gap,
            certificate,
        };
        self.report
    }
    fn failure_report(
        &mut self,
        iterations: usize,
        primal_residual: f32,
        dual_residual: f32,
        duality_gap: f32,
    ) -> SolveReport {
        self.report = SolveReport {
            status: QpSolveStatus::NumericalFailure,
            iterations,
            primal_residual: finite_metric(primal_residual),
            dual_residual: finite_metric(dual_residual),
            duality_gap: finite_metric(duality_gap),
            certificate: None,
        };
        self.report
    }
    fn numerical_failure(
        &mut self,
        w: &mut Workspace<'_>,
        iterations: usize,
        primal_residual: f32,
        dual_residual: f32,
        duality_gap: f32,
    ) -> SolveReport {
        sanitize_finite(w.primal);
        sanitize_finite(w.dual);
        sanitize_finite(w.x);
        sanitize_finite(w.y);
        sanitize_finite(w.z);
        sanitize_finite(w.s);
        sanitize_finite(w.dy);
        sanitize_finite(w.dz);
        sanitize_finite(w.ds);
        sanitize_finite(w.predictor);
        sanitize_finite(w.corrector);
        self.report = SolveReport {
            status: QpSolveStatus::NumericalFailure,
            iterations,
            primal_residual: finite_metric(primal_residual),
            dual_residual: finite_metric(dual_residual),
            duality_gap: finite_metric(duality_gap),
            certificate: None,
        };
        self.report
    }

    pub const fn report(&self) -> SolveReport {
        self.report
    }
    pub fn apply_preconditioner(&self, values: &mut [f32]) -> Result<(), SetupError> {
        if let Some(p) = self.preconditioner {
            if values.len() != p.variable_scale().len() {
                return Err(SetupError::WorkspaceTooSmall);
            }
            for (v, s) in values.iter_mut().zip(p.variable_scale()) {
                *v *= *s;
            }
        }
        Ok(())
    }
}

fn status_after_iteration_limit(certificate: Option<FarkasCertificateReport>) -> QpSolveStatus {
    match certificate {
        Some(report) if report.valid => QpSolveStatus::PrimalInfeasible,
        _ => QpSolveStatus::IterationLimit,
    }
}
pub(super) mod numerics;
#[cfg(test)]
mod tests;
