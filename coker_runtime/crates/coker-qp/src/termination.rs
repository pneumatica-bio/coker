use crate::csc::{CscError, CscMatrix};
use crate::precondition::{PreconditionerError, StaticPreconditioner};

/// QP data needed to evaluate the QP/SCS stopping criteria.
pub struct TerminationProblem<'a> {
    /// Hessian in CSC form (`n` by `n`).
    pub p: CscMatrix<'a>,
    /// Equality-constraint matrix in CSC form (`p` by `n`).
    pub a: CscMatrix<'a>,
    /// Inequality-constraint matrix in CSC form (`m` by `n`).
    pub g: CscMatrix<'a>,
    /// Linear objective coefficients.
    pub c: &'a [f32],
    /// Equality right-hand side.
    pub b: &'a [f32],
    /// Inequality right-hand side.
    pub h: &'a [f32],
    /// Candidate primal variable.
    pub x: &'a [f32],
    /// Equality multiplier.
    pub y: &'a [f32],
    /// Inequality multiplier.
    pub z: &'a [f32],
    /// Non-negative inequality slack.
    pub s: &'a [f32],
}

/// Absolute and relative stopping tolerances from equation (13).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerminationTolerances {
    /// Absolute accuracy; must be finite and positive.
    pub absolute: f32,
    /// Relative accuracy; must be finite and non-negative.
    pub relative: f32,
}

/// Results of the three scale-aware equation (13) tests.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TerminationReport {
    /// Infinity norm of equality and inequality primal residuals.
    pub primal_residual: f32,
    /// Infinity norm of the stationarity residual.
    pub dual_residual: f32,
    /// Absolute primal-dual objective expression in (13c).
    pub objective_gap: f32,
    /// Relative scale used by the primal criterion.
    pub primal_scale: f32,
    /// Relative scale used by the dual criterion.
    pub dual_scale: f32,
    /// Relative scale used by the objective-gap criterion.
    pub gap_scale: f32,
    /// Right-hand side of the primal criterion.
    pub primal_limit: f32,
    /// Right-hand side of the dual criterion.
    pub dual_limit: f32,
    /// Right-hand side of the objective-gap criterion.
    pub gap_limit: f32,
    /// Whether equation (13a) passes.
    pub primal_ok: bool,
    /// Whether equation (13b) passes.
    pub dual_ok: bool,
    /// Whether equation (13c) passes.
    pub gap_ok: bool,
    /// Whether all three criteria pass.
    pub converged: bool,
}

/// Errors found while evaluating equation (13).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerminationError {
    /// A matrix or vector has an incompatible dimension.
    DimensionMismatch,
    /// The supplied scratch slice is shorter than `n + p + m`.
    WorkspaceTooSmall,
    /// A tolerance or problem value is NaN or infinite, or a tolerance is invalid.
    NonFiniteInput,
    /// The CSC structure is invalid.
    Csc(CscError),
}

/// Immutable canonical QP data used to verify a primal Farkas certificate.
///
/// The verifier always reads these original, unscaled matrices and right-hand
/// sides. Candidate multipliers may be marked as scaled by supplying the
/// preconditioner used by the solver.
#[derive(Clone, Copy)]
pub struct PrimalFarkasProblem<'a> {
    /// Equality matrix `E` in CSC form.
    pub equalities: CscMatrix<'a>,
    /// Upper-inequality matrix `G` in CSC form.
    pub inequalities: CscMatrix<'a>,
    /// Equality right-hand side `d`.
    pub equality_rhs: &'a [f32],
    /// Upper-inequality right-hand side `h`.
    pub inequality_rhs: &'a [f32],
}

/// Diagnostics from a normalized primal Farkas-certificate verification.
///
/// All numerical fields are evaluated in `f64` after converting any scaled
/// candidate multiplier back to the original QP units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FarkasCertificateReport {
    /// Original-unit L1 norm used to normalize the candidate multipliers.
    pub multiplier_l1_norm: f64,
    /// Infinity norm of `E^T lambda + G^T z` after normalization.
    pub stationarity_residual: f64,
    /// Scale-aware absolute-sum margin allowed for stationarity.
    pub stationarity_margin: f64,
    /// Normalized contradiction `d^T lambda + h^T z`.
    ///
    /// A valid certificate requires this value to be strictly less than
    /// `-contradiction_margin`.
    pub contradiction: f64,
    /// Scale-aware absolute-sum margin required by the strict contradiction.
    pub contradiction_margin: f64,
    /// Smallest normalized inequality multiplier.
    pub minimum_inequality_multiplier: f64,
    /// Scale-aware margin permitted below zero for inequality multipliers.
    pub nonnegative_margin: f64,
    /// Whether all normalized Farkas proof conditions pass.
    pub valid: bool,
}

/// Errors in immutable data supplied to the Farkas verifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FarkasCertificateError {
    /// Matrices, right-hand sides, or candidate multiplier slices disagree.
    DimensionMismatch,
    /// A matrix value or right-hand side is not finite.
    NonFiniteInput,
    /// The supplied CSC structure is invalid.
    Csc(CscError),
    /// The optional scaled-witness conversion plan is invalid.
    Preconditioner(PreconditionerError),
}

/// Evaluates QP's primal, dual, and objective-gap criteria without allocation.
///
/// `scratch` must contain at least `n + p + m` entries. The first `n` entries
/// are used for stationarity and the remainder for `Ax` and `Gx`; all entries
/// are overwritten. The objective-gap scale is
/// `max(|x'Px|, |c'x|, |b'y|, |h'z|)`, exactly the scale in (13c).
pub fn evaluate_termination(
    problem: TerminationProblem<'_>,
    tolerances: TerminationTolerances,
    scratch: &mut [f32],
) -> Result<TerminationReport, TerminationError> {
    let n = problem.p.pattern().columns();
    let p = problem.a.pattern().rows();
    let m = problem.g.pattern().rows();
    if problem.p.pattern().rows() != n
        || problem.a.pattern().columns() != n
        || problem.g.pattern().columns() != n
        || problem.c.len() != n
        || problem.x.len() != n
        || problem.b.len() != p
        || problem.y.len() != p
        || problem.h.len() != m
        || problem.z.len() != m
        || problem.s.len() != m
    {
        return Err(TerminationError::DimensionMismatch);
    }
    if scratch.len() < n + p + m {
        return Err(TerminationError::WorkspaceTooSmall);
    }
    if !tolerances.absolute.is_finite()
        || tolerances.absolute <= 0.0
        || !tolerances.relative.is_finite()
        || tolerances.relative < 0.0
    {
        return Err(TerminationError::NonFiniteInput);
    }
    problem.p.validate().map_err(TerminationError::Csc)?;
    problem.a.validate().map_err(TerminationError::Csc)?;
    problem.g.validate().map_err(TerminationError::Csc)?;
    for values in [
        problem.c, problem.b, problem.h, problem.x, problem.y, problem.z, problem.s,
    ] {
        if values.iter().any(|value| !value.is_finite()) {
            return Err(TerminationError::NonFiniteInput);
        }
    }
    if problem
        .p
        .values()
        .iter()
        .chain(problem.a.values())
        .chain(problem.g.values())
        .any(|v| !v.is_finite())
    {
        return Err(TerminationError::NonFiniteInput);
    }
    let (stationarity, rest) = scratch.split_at_mut(n);
    let (ax, gx) = rest.split_at_mut(p);
    matvec(problem.a, problem.x, ax);
    matvec(problem.g, problem.x, gx);
    let mut primal_residual: f32 = 0.0;
    for i in 0..p {
        primal_residual = primal_residual.max((ax[i] - problem.b[i]).abs());
    }
    for i in 0..m {
        primal_residual = primal_residual.max((gx[i] - problem.h[i] + problem.s[i]).abs());
    }
    matvec(problem.p, problem.x, stationarity);
    let quadratic = dot(problem.x, stationarity);
    let px_scale = max_abs(stationarity);
    let aty_scale = transpose_norm(problem.a, problem.y);
    let gtz_scale = transpose_norm(problem.g, problem.z);
    let c_scale = max_abs(problem.c);
    for i in 0..n {
        stationarity[i] += problem.c[i];
    }
    transpose_add(problem.a, problem.y, stationarity);
    transpose_add(problem.g, problem.z, stationarity);
    let mut dual_residual: f32 = 0.0;
    for &value in stationarity.iter() {
        dual_residual = dual_residual.max(value.abs());
    }

    let linear = dot(problem.c, problem.x);
    let equality = dot(problem.b, problem.y);
    let inequality = dot(problem.h, problem.z);
    let gap_expression = quadratic + linear + equality + inequality;
    let objective_gap = gap_expression.abs();
    let primal_scale = max_abs4(ax, problem.b, gx, problem.h).max(max_abs(problem.s));
    let dual_scale = px_scale.max(aty_scale).max(gtz_scale).max(c_scale);
    let gap_scale = quadratic
        .abs()
        .max(linear.abs())
        .max(equality.abs())
        .max(inequality.abs());
    let primal_limit = tolerances.absolute + tolerances.relative * primal_scale;
    let dual_limit = tolerances.absolute + tolerances.relative * dual_scale;
    let gap_limit = tolerances.absolute + tolerances.relative * gap_scale;
    let primal_ok = primal_residual <= primal_limit;
    let dual_ok = dual_residual <= dual_limit;
    let gap_ok = objective_gap <= gap_limit;
    Ok(TerminationReport {
        primal_residual,
        dual_residual,
        objective_gap,
        primal_scale,
        dual_scale,
        gap_scale,
        primal_limit,
        dual_limit,
        gap_limit,
        primal_ok,
        dual_ok,
        gap_ok,
        converged: primal_ok && dual_ok && gap_ok,
    })
}

/// Finds a one-row exact Farkas certificate without allocating workspace.
///
/// An identically zero inequality row with a negative right-hand side proves
/// `0 <= h` false. Likewise, an identically zero equality row with a nonzero
/// right-hand side proves `0 = d` false. This supplements the final
/// interior-point dual candidate when it has not converged to a witness.
pub(crate) fn direct_primal_farkas_certificate(
    problem: PrimalFarkasProblem<'_>,
) -> Result<Option<FarkasCertificateReport>, FarkasCertificateError> {
    let n = problem.equalities.pattern().columns();
    let p = problem.equalities.pattern().rows();
    let mi = problem.inequalities.pattern().rows();
    if problem.inequalities.pattern().columns() != n
        || problem.equality_rhs.len() != p
        || problem.inequality_rhs.len() != mi
    {
        return Err(FarkasCertificateError::DimensionMismatch);
    }
    problem
        .equalities
        .validate()
        .map_err(FarkasCertificateError::Csc)?;
    problem
        .inequalities
        .validate()
        .map_err(FarkasCertificateError::Csc)?;

    for row in 0..p {
        let rhs = f64::from(problem.equality_rhs[row]);
        if rhs != 0.0 && rhs.is_finite() && row_is_exactly_zero(problem.equalities, row) {
            return Ok(Some(FarkasCertificateReport {
                multiplier_l1_norm: 1.0,
                stationarity_residual: 0.0,
                stationarity_margin: 0.0,
                contradiction: -rhs.abs(),
                contradiction_margin: FARKAS_RELATIVE_MARGIN * rhs.abs(),
                minimum_inequality_multiplier: 0.0,
                nonnegative_margin: 0.0,
                valid: true,
            }));
        }
    }
    for row in 0..mi {
        let rhs = f64::from(problem.inequality_rhs[row]);
        if rhs < 0.0 && rhs.is_finite() && row_is_exactly_zero(problem.inequalities, row) {
            return Ok(Some(FarkasCertificateReport {
                multiplier_l1_norm: 1.0,
                stationarity_residual: 0.0,
                stationarity_margin: 0.0,
                contradiction: rhs,
                contradiction_margin: FARKAS_RELATIVE_MARGIN * rhs.abs(),
                minimum_inequality_multiplier: 1.0,
                nonnegative_margin: FARKAS_RELATIVE_MARGIN,
                valid: true,
            }));
        }
    }
    Ok(None)
}

fn row_is_exactly_zero(matrix: CscMatrix<'_>, row: usize) -> bool {
    for column in 0..matrix.pattern().columns() {
        for slot in matrix.pattern().column_range(column).unwrap() {
            if matrix.pattern().row_indices()[slot] as usize == row && matrix.values()[slot] != 0.0
            {
                return false;
            }
        }
    }
    true
}

/// Verifies a primal Farkas certificate without allocating workspace.
///
/// `lambda` and `z` must be the final equality and inequality multipliers
/// respectively. When `preconditioner` is supplied, they are interpreted in
/// scaled solver coordinates and converted to the original QP units before
/// `f64` normalization. A valid report proves `E^T lambda + G^T z` is within
/// a scale-aware margin, `z` is nonnegative within its margin, and
/// `d^T lambda + h^T z` is strictly negative beyond its margin.
pub fn verify_primal_farkas_certificate(
    problem: PrimalFarkasProblem<'_>,
    lambda: &[f32],
    z: &[f32],
    preconditioner: Option<StaticPreconditioner<'_>>,
) -> Result<FarkasCertificateReport, FarkasCertificateError> {
    let n = problem.equalities.pattern().columns();
    let p = problem.equalities.pattern().rows();
    let mi = problem.inequalities.pattern().rows();
    if problem.inequalities.pattern().columns() != n
        || problem.equality_rhs.len() != p
        || problem.inequality_rhs.len() != mi
        || lambda.len() != p
        || z.len() != mi
    {
        return Err(FarkasCertificateError::DimensionMismatch);
    }
    problem
        .equalities
        .validate()
        .map_err(FarkasCertificateError::Csc)?;
    problem
        .inequalities
        .validate()
        .map_err(FarkasCertificateError::Csc)?;
    if problem
        .equality_rhs
        .iter()
        .chain(problem.inequality_rhs)
        .chain(problem.equalities.values())
        .chain(problem.inequalities.values())
        .any(|value| !value.is_finite())
    {
        return Err(FarkasCertificateError::NonFiniteInput);
    }
    if let Some(preconditioner) = preconditioner {
        preconditioner
            .validate(n, p + mi)
            .map_err(FarkasCertificateError::Preconditioner)?;
    }
    if lambda.iter().chain(z).any(|value| !value.is_finite()) {
        return Ok(invalid_farkas_report(f64::INFINITY, f64::NEG_INFINITY));
    }

    let mut multiplier_l1_norm = 0.0_f64;
    for row in 0..p {
        multiplier_l1_norm += farkas_multiplier(lambda[row], row, preconditioner).abs();
    }
    for row in 0..mi {
        multiplier_l1_norm += farkas_multiplier(z[row], p + row, preconditioner).abs();
    }
    if multiplier_l1_norm == 0.0 || !multiplier_l1_norm.is_finite() {
        return Ok(invalid_farkas_report(multiplier_l1_norm, 0.0));
    }
    let normalization = multiplier_l1_norm.recip();

    let mut stationarity_residual = 0.0_f64;
    let mut stationarity_margin = 0.0_f64;
    for column in 0..n {
        let mut stationarity = 0.0;
        let mut absolute_sum = 0.0;
        for slot in problem.equalities.pattern().column_range(column).unwrap() {
            let row = problem.equalities.pattern().row_indices()[slot] as usize;
            let contribution = f64::from(problem.equalities.values()[slot])
                * farkas_multiplier(lambda[row], row, preconditioner)
                * normalization;
            stationarity += contribution;
            absolute_sum += contribution.abs();
        }
        for slot in problem.inequalities.pattern().column_range(column).unwrap() {
            let row = problem.inequalities.pattern().row_indices()[slot] as usize;
            let contribution = f64::from(problem.inequalities.values()[slot])
                * farkas_multiplier(z[row], p + row, preconditioner)
                * normalization;
            stationarity += contribution;
            absolute_sum += contribution.abs();
        }
        stationarity_residual = stationarity_residual.max(stationarity.abs());
        stationarity_margin =
            stationarity_margin.max(FARKAS_RELATIVE_MARGIN * (1.0 + absolute_sum));
    }

    let mut contradiction = 0.0_f64;
    let mut contradiction_absolute_sum = 0.0_f64;
    for row in 0..p {
        let contribution = f64::from(problem.equality_rhs[row])
            * farkas_multiplier(lambda[row], row, preconditioner)
            * normalization;
        contradiction += contribution;
        contradiction_absolute_sum += contribution.abs();
    }
    let mut minimum_inequality_multiplier = f64::INFINITY;
    let mut inequality_l1_norm = 0.0;
    for row in 0..mi {
        let multiplier = farkas_multiplier(z[row], p + row, preconditioner) * normalization;
        let contribution = f64::from(problem.inequality_rhs[row]) * multiplier;
        contradiction += contribution;
        contradiction_absolute_sum += contribution.abs();
        minimum_inequality_multiplier = minimum_inequality_multiplier.min(multiplier);
        inequality_l1_norm += multiplier.abs();
    }
    if mi == 0 {
        minimum_inequality_multiplier = 0.0;
    }
    let contradiction_margin = FARKAS_RELATIVE_MARGIN * (1.0 + contradiction_absolute_sum);
    let nonnegative_margin = FARKAS_RELATIVE_MARGIN * (1.0 + inequality_l1_norm);
    let valid = stationarity_residual <= stationarity_margin
        && minimum_inequality_multiplier >= -nonnegative_margin
        && contradiction < -contradiction_margin;
    Ok(FarkasCertificateReport {
        multiplier_l1_norm,
        stationarity_residual,
        stationarity_margin,
        contradiction,
        contradiction_margin,
        minimum_inequality_multiplier,
        nonnegative_margin,
        valid,
    })
}

const FARKAS_RELATIVE_MARGIN: f64 = 64.0 * (f32::EPSILON as f64);

fn farkas_multiplier(
    multiplier: f32,
    constraint: usize,
    preconditioner: Option<StaticPreconditioner<'_>>,
) -> f64 {
    preconditioner.map_or(f64::from(multiplier), |preconditioner| {
        preconditioner.unscale_farkas_multiplier(multiplier, constraint)
    })
}

fn invalid_farkas_report(
    multiplier_l1_norm: f64,
    minimum_inequality_multiplier: f64,
) -> FarkasCertificateReport {
    FarkasCertificateReport {
        multiplier_l1_norm,
        stationarity_residual: f64::INFINITY,
        stationarity_margin: 0.0,
        contradiction: 0.0,
        contradiction_margin: 0.0,
        minimum_inequality_multiplier,
        nonnegative_margin: 0.0,
        valid: false,
    }
}

fn matvec(matrix: CscMatrix<'_>, x: &[f32], out: &mut [f32]) {
    out.fill(0.0);
    for column in 0..matrix.pattern().columns() {
        let value = x[column];
        let range = matrix.pattern().column_range(column).unwrap();
        for entry in range {
            out[matrix.pattern().row_indices()[entry] as usize] += matrix.values()[entry] * value;
        }
    }
}

fn transpose_add(matrix: CscMatrix<'_>, vector: &[f32], out: &mut [f32]) {
    for column in 0..matrix.pattern().columns() {
        let range = matrix.pattern().column_range(column).unwrap();
        for entry in range {
            out[column] +=
                matrix.values()[entry] * vector[matrix.pattern().row_indices()[entry] as usize];
        }
    }
}

fn transpose_norm(matrix: CscMatrix<'_>, vector: &[f32]) -> f32 {
    let mut norm: f32 = 0.0;
    for column in 0..matrix.pattern().columns() {
        let mut value = 0.0;
        let range = matrix.pattern().column_range(column).unwrap();
        for entry in range {
            value +=
                matrix.values()[entry] * vector[matrix.pattern().row_indices()[entry] as usize];
        }
        norm = norm.max(value.abs());
    }
    norm
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}
fn max_abs(values: &[f32]) -> f32 {
    values.iter().fold(0.0, |m, &v| m.max(v.abs()))
}
fn max_abs4(a: &[f32], b: &[f32], c: &[f32], d: &[f32]) -> f32 {
    max_abs(a).max(max_abs(b)).max(max_abs(c)).max(max_abs(d))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numerical_test_support::matrix;

    fn unconstrained_problem<'a>(
        p: CscMatrix<'a>,
        c: &'a [f32],
        x: &'a [f32],
    ) -> TerminationProblem<'a> {
        let empty = matrix(0, 1, &[0, 0], &[], &[]);
        TerminationProblem {
            p,
            a: empty,
            g: empty,
            c,
            b: &[],
            h: &[],
            x,
            y: &[],
            z: &[],
            s: &[],
        }
    }

    fn contradictory_bounds() -> PrimalFarkasProblem<'static> {
        PrimalFarkasProblem {
            equalities: matrix(0, 1, &[0, 0], &[], &[]),
            inequalities: matrix(2, 1, &[0, 2], &[0, 1], &[1.0, -1.0]),
            equality_rhs: &[],
            inequality_rhs: &[0.0, -1.0],
        }
    }

    #[test]
    fn criteria_pass_and_gap_scale_is_component_maximum() {
        let problem = unconstrained_problem(matrix(1, 1, &[0, 1], &[0], &[1.0]), &[0.0], &[0.0]);
        let report = evaluate_termination(
            problem,
            TerminationTolerances {
                absolute: 1e-4,
                relative: 1e-2,
            },
            &mut [0.0; 1],
        )
        .unwrap();
        assert!(report.converged);
        assert_eq!(report.gap_scale, 0.0);
    }

    #[test]
    fn relative_gap_scale_allows_large_objective() {
        let problem = unconstrained_problem(matrix(1, 1, &[0, 1], &[0], &[2.0]), &[1.0], &[1.0]);
        let report = evaluate_termination(
            problem,
            TerminationTolerances {
                absolute: 1e-4,
                relative: 1.0,
            },
            &mut [0.0; 1],
        )
        .unwrap();
        assert!(report.gap_scale >= 2.0);
        assert!(report.gap_limit >= 2.0);
        assert!(!report.gap_ok || report.objective_gap <= report.gap_limit);
    }

    #[test]
    fn residual_over_absolute_limit_fails() {
        let problem = unconstrained_problem(matrix(1, 1, &[0, 0], &[], &[]), &[1.0], &[0.0]);
        let report = evaluate_termination(
            problem,
            TerminationTolerances {
                absolute: 1e-4,
                relative: 0.0,
            },
            &mut [0.0; 1],
        )
        .unwrap();
        assert!(!report.dual_ok);
        assert!(!report.converged);
    }

    #[test]
    fn verifies_a_normalized_primal_farkas_certificate() {
        let report =
            verify_primal_farkas_certificate(contradictory_bounds(), &[], &[3.0, 3.0], None)
                .unwrap();

        assert!(report.valid, "{report:?}");
        assert_eq!(report.multiplier_l1_norm, 6.0);
        assert!(report.stationarity_residual <= report.stationarity_margin);
        assert!(report.contradiction < -report.contradiction_margin);
        assert!(
            report.minimum_inequality_multiplier >= -report.nonnegative_margin,
            "{report:?}"
        );
    }

    #[test]
    fn rejects_non_certificate_witnesses() {
        let report =
            verify_primal_farkas_certificate(contradictory_bounds(), &[], &[1.0, 0.0], None)
                .unwrap();

        assert!(!report.valid);
        assert!(report.stationarity_residual > report.stationarity_margin);
    }

    #[test]
    fn converts_scaled_witness_before_verifying_original_problem() {
        let preconditioner = StaticPreconditioner::new(2.0, &[3.0], &[5.0, 7.0]);
        let report = verify_primal_farkas_certificate(
            contradictory_bounds(),
            &[],
            &[7.0, 5.0],
            Some(preconditioner),
        )
        .unwrap();

        assert!(report.valid, "{report:?}");
        assert_eq!(report.multiplier_l1_norm, 35.0);
        assert!(report.stationarity_residual <= report.stationarity_margin);
        assert!(report.contradiction < -report.contradiction_margin);
    }
}
