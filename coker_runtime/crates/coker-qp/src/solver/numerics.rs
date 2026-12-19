use super::{CanonicalQpProblem, KktPlan, SetupError, Workspace};
use crate::regularization::{RegularizationParameters, RegularizationPolicy};
use crate::{
    factor_upper, solve_ldl, CscMatrix, LdlError, LdlNumeric, LdlSymbolic, StaticPreconditioner,
};

pub(super) fn check_workspace(
    w: &Workspace<'_>,
    n: usize,
    m: usize,
    p: usize,
    mi: usize,
    nnz: usize,
    lnnz: usize,
) -> Result<(), SetupError> {
    let k = n + p + mi;
    if w.primal.len() != n
        || w.dual.len() != m
        || w.kkt_values.len() != nnz
        || w.rhs.len() != k
        || w.ldl_scratch.len() != k
        || w.ldl_row_indices.len() != lnnz
        || w.ldl_values.len() != lnnz
        || w.ldl_d.len() != k
        || w.ldl_work.len() != k
        || w.ldl_pattern.len() != k
        || w.ldl_flag.len() != k
        || w.ldl_column_counts.len() != k
        || w.x.len() != n
        || w.y.len() != m
        || w.z.len() < mi
        || w.s.len() < mi
        || w.dy.len() < p
        || w.dz.len() < mi
        || w.ds.len() < mi
        || w.predictor.len() != k
        || w.corrector.len() < mi
        || w.primal_residual.len() < p + mi
        || w.dual_residual.len() != n
        || w.equality_scratch.len() < p
        || w.inequality_scratch.len() < mi
    {
        Err(SetupError::WorkspaceTooSmall)
    } else {
        Ok(())
    }
}
pub(super) fn canonical_inequality(p: &CanonicalQpProblem<'_>, index: usize) -> (usize, f32, f32) {
    let equality_count = p.equality_rhs.len();
    (equality_count + index, 1.0, p.inequality_rhs[index])
}
pub(super) fn assemble_kkt_direct(
    p: &CanonicalQpProblem<'_>,
    plan: KktPlan<'_>,
    out: &mut [f32],
    s: &[f32],
    z: &[f32],
    rho: f32,
    delta: f32,
    pre: Option<StaticPreconditioner<'_>>,
) {
    out.fill(0.0);
    let n = p.hessian.pattern().columns();
    let mut slot = 0usize;
    for col in 0..n {
        for &row in &p.hessian.pattern().row_indices()[p.hessian.pattern().column_offsets()[col]
            as usize
            ..p.hessian.pattern().column_offsets()[col + 1] as usize]
        {
            let value = p.hessian.values()[slot]
                * pre.map_or(1.0, |v| {
                    v.objective_scale() * v.variable_scale()[row as usize] * v.variable_scale()[col]
                });
            out[plan.p_to_kkt[slot] as usize] = value;
            slot += 1;
        }
    }
    for (matrix, map, row_base) in [
        (p.equalities, plan.e_to_kkt, 0usize),
        (p.inequalities, plan.g_to_kkt, p.equality_rhs.len()),
    ] {
        let mut slot = 0usize;
        for col in 0..n {
            let begin = matrix.pattern().column_offsets()[col] as usize;
            let end = matrix.pattern().column_offsets()[col + 1] as usize;
            for local in begin..end {
                let row = matrix.pattern().row_indices()[local] as usize;
                let value = matrix.values()[local]
                    * pre.map_or(1.0, |v| {
                        v.constraint_scale()[row + row_base] * v.variable_scale()[col]
                    });
                out[map[slot] as usize] = value;
                slot += 1;
            }
        }
    }
    let eq = p.equality_rhs.len();
    for (row, &dst) in plan.rho_to_kkt.iter().enumerate() {
        out[dst as usize] = if row < eq {
            -delta
        } else {
            -s[row - eq] / z[row - eq] - delta
        };
    }
    for col in 0..n {
        let begin = p.hessian.pattern().column_offsets()[col] as usize;
        let end = p.hessian.pattern().column_offsets()[col + 1] as usize;
        for i in begin..end {
            if p.hessian.pattern().row_indices()[i] as usize == col {
                out[plan.p_to_kkt[i] as usize] += rho;
            }
        }
    }
}
fn scaled_entry(
    p: &CanonicalQpProblem<'_>,
    row: usize,
    col: usize,
    pre: Option<StaticPreconditioner<'_>>,
) -> f32 {
    // Canonical Hessians store only the upper triangle. Residuals and
    // termination must use the same symmetric matrix as KKT assembly.
    let value = entry(p.hessian, row.min(col), row.max(col));
    if let Some(s) = pre {
        value * s.objective_scale() * s.variable_scale()[row] * s.variable_scale()[col]
    } else {
        value
    }
}
pub(super) fn scaled_constraint_entry(
    p: &CanonicalQpProblem<'_>,
    row: usize,
    col: usize,
    pre: Option<StaticPreconditioner<'_>>,
) -> f32 {
    let eq = p.equality_rhs.len();
    let (matrix, local_row) = if row < eq {
        (p.equalities, row)
    } else {
        (p.inequalities, row - eq)
    };
    let value = entry(matrix, local_row, col);
    if let Some(s) = pre {
        value * s.constraint_scale()[row] * s.variable_scale()[col]
    } else {
        value
    }
}
fn scaled_linear(
    p: &CanonicalQpProblem<'_>,
    i: usize,
    pre: Option<StaticPreconditioner<'_>>,
) -> f32 {
    if let Some(s) = pre {
        p.linear[i] * s.objective_scale() * s.variable_scale()[i]
    } else {
        p.linear[i]
    }
}
pub(super) fn scaled_bound(value: f32, row: usize, pre: Option<StaticPreconditioner<'_>>) -> f32 {
    if let Some(s) = pre {
        value * s.constraint_scale()[row]
    } else {
        value
    }
}
pub(super) fn residuals_canonical(
    p: &CanonicalQpProblem<'_>,
    x: &[f32],
    y: &[f32],
    s: &[f32],
    z: &[f32],
    delta: f32,
    rho: f32,
    xi: &[f32],
    lambda: &[f32],
    nu: &[f32],
    res: &mut [f32],
    dual: &mut [f32],
    equality_scratch: &mut [f32],
    inequality_scratch: &mut [f32],
    pre: Option<StaticPreconditioner<'_>>,
) {
    let eq = p.equality_rhs.len();
    equality_scratch.fill(0.0);
    inequality_scratch.fill(0.0);
    for col in 0..x.len() {
        for row in 0..eq {
            equality_scratch[row] += scaled_constraint_entry(p, row, col, pre) * x[col];
        }
        for row in 0..inequality_scratch.len() {
            inequality_scratch[row] += scaled_constraint_entry(p, eq + row, col, pre) * x[col];
        }
    }
    for j in 0..eq {
        res[j] = equality_scratch[j]
            - scaled_bound(p.equality_rhs[j], j, pre)
            - delta * (y[j] - lambda[j]);
    }
    for j in 0..inequality_scratch.len() {
        res[eq + j] = inequality_scratch[j] - scaled_bound(p.inequality_rhs[j], eq + j, pre) + s[j]
            - delta * (z[j] - nu[j]);
    }
    for i in 0..x.len() {
        let mut v = scaled_linear(p, i, pre) + rho * (x[i] - xi[i]);
        for c in 0..x.len() {
            v += scaled_entry(p, i, c, pre) * x[c];
        }
        for j in 0..y.len() {
            v += scaled_constraint_entry(p, j, i, pre) * y[j];
        }
        dual[i] = v;
    }
}
pub(super) fn duality_gap(s: &[f32], z: &[f32], mi: usize) -> f32 {
    let mut g = 0.0;
    for i in 0..mi {
        g += s[i] * z[i];
    }
    g / (mi.max(1) as f32)
}
pub(super) fn max_abs(x: &[f32]) -> f32 {
    x.iter().fold(0.0, |a, &b| a.max(b.abs()))
}
pub(super) fn all_finite(values: &[f32]) -> bool {
    values.iter().all(|value| value.is_finite())
}
pub(super) fn all_not_nan(values: &[f32]) -> bool {
    values.iter().all(|value| !value.is_nan())
}
pub(super) fn sanitize_finite(values: &mut [f32]) {
    for value in values {
        if !value.is_finite() {
            *value = 0.0;
        }
    }
}
pub(super) fn finite_metric(value: f32) -> f32 {
    if value.is_finite() {
        value
    } else {
        f32::MAX
    }
}
fn entry(a: CscMatrix<'_>, row: usize, col: usize) -> f32 {
    for z in a.pattern().column_range(col).unwrap() {
        if a.pattern().row_indices()[z] as usize == row {
            return a.values()[z];
        }
    }
    0.0
}
pub(super) fn original_residuals(
    p: &CanonicalQpProblem<'_>,
    x: &[f32],
    y: &[f32],
    s: &[f32],
    equality_scratch: &mut [f32],
    inequality_scratch: &mut [f32],
    pre: Option<StaticPreconditioner<'_>>,
) -> (f32, f32) {
    let eq = p.equality_rhs.len();
    equality_scratch.fill(0.0);
    inequality_scratch.fill(0.0);
    for col in 0..x.len() {
        for row in 0..eq {
            equality_scratch[row] += scaled_constraint_entry(p, row, col, pre) * x[col];
        }
        for row in 0..inequality_scratch.len() {
            inequality_scratch[row] += scaled_constraint_entry(p, eq + row, col, pre) * x[col];
        }
    }
    let mut primal: f32 = 0.0;
    for row in 0..eq {
        primal =
            primal.max((equality_scratch[row] - scaled_bound(p.equality_rhs[row], row, pre)).abs());
    }
    for row in 0..inequality_scratch.len() {
        primal = primal.max(
            (inequality_scratch[row] - scaled_bound(p.inequality_rhs[row], eq + row, pre) + s[row])
                .abs(),
        );
    }
    let mut dual: f32 = 0.0;
    for i in 0..x.len() {
        let mut value = scaled_linear(p, i, pre);
        for col in 0..x.len() {
            value += scaled_entry(p, i, col, pre) * x[col];
        }
        for row in 0..y.len() {
            value += scaled_constraint_entry(p, row, i, pre) * y[row];
        }
        dual = dual.max(value.abs());
    }
    (primal, dual)
}
pub(super) fn termination_limits(
    p: &CanonicalQpProblem<'_>,
    x: &[f32],
    y: &[f32],
    s: &[f32],
    z: &[f32],
    tol: f32,
    equality_scratch: &mut [f32],
    inequality_scratch: &mut [f32],
    pre: Option<StaticPreconditioner<'_>>,
) -> (f32, f32, f32) {
    let n = x.len();
    let eq = p.equality_rhs.len();
    equality_scratch.fill(0.0);
    inequality_scratch.fill(0.0);
    for col in 0..n {
        for row in 0..eq {
            equality_scratch[row] += scaled_constraint_entry(p, row, col, pre) * x[col];
        }
        for row in 0..inequality_scratch.len() {
            inequality_scratch[row] += scaled_constraint_entry(p, eq + row, col, pre) * x[col];
        }
    }
    let mut primal_scale: f32 = 1.0;
    for j in 0..eq {
        primal_scale = primal_scale
            .max(scaled_bound(p.equality_rhs[j], j, pre).abs())
            .max(equality_scratch[j].abs());
    }
    for j in 0..inequality_scratch.len() {
        primal_scale = primal_scale
            .max(scaled_bound(p.inequality_rhs[j], eq + j, pre).abs())
            .max(inequality_scratch[j].abs());
    }
    let mut dual_scale: f32 = 1.0;
    for i in 0..n {
        let mut px: f32 = 0.0;
        for c in 0..n {
            px += scaled_entry(p, i, c, pre) * x[c];
        }
        dual_scale = dual_scale.max(px.abs()).max(scaled_linear(p, i, pre).abs());
    }
    for j in 0..y.len() {
        for i in 0..n {
            dual_scale = dual_scale.max((scaled_constraint_entry(p, j, i, pre) * y[j]).abs());
        }
    }
    let mut gap_scale: f32 = 1.0;
    for i in 0..s.len().min(z.len()) {
        gap_scale = gap_scale.max((s[i] * z[i]).abs());
    }
    (
        tol * (1.0 + primal_scale),
        tol * (1.0 + dual_scale),
        tol * (1.0 + gap_scale),
    )
}
fn solve_kkt(
    plan: KktPlan<'_>,
    w: &mut Workspace<'_>,
    pivot_tolerance: f32,
) -> Result<(), LdlError> {
    let mat = CscMatrix::new(plan.pattern, w.kkt_values);
    let mut num = LdlNumeric {
        l_row_indices: w.ldl_row_indices,
        l_values: w.ldl_values,
        d: w.ldl_d,
        work: w.ldl_work,
        pattern: w.ldl_pattern,
        flag: w.ldl_flag,
        column_counts: w.ldl_column_counts,
    };
    factor_upper(mat, plan.symbolic, &mut num, pivot_tolerance)?;
    solve_ldl(plan.symbolic, &num, w.rhs, w.ldl_scratch)
}

pub(super) fn solve_kkt_retry(
    plan: KktPlan<'_>,
    w: &mut Workspace<'_>,
    pivot_tolerance: f32,
) -> Result<(), LdlError> {
    if solve_kkt(plan, w, pivot_tolerance).is_ok() {
        return Ok(());
    }
    let policy = match RegularizationPolicy::new(
        RegularizationParameters {
            primal: 1.0e-5,
            constraint: 1.0e-5,
        },
        10.0,
        RegularizationParameters {
            primal: 1.0e-2,
            constraint: 1.0e-2,
        },
        3,
    ) {
        Ok(policy) => policy,
        Err(_) => return Err(LdlError::SingularPivot),
    };
    let mut state = policy.start();
    loop {
        let params = match state.retry(policy) {
            Ok(params) => params,
            Err(_) => return Err(LdlError::SingularPivot),
        };
        let n = w.x.len();
        for col in 0..plan.pattern.columns() {
            for slot in plan.pattern.column_range(col)? {
                if plan.pattern.row_indices()[slot] as usize == col {
                    w.kkt_values[slot] += if col < n {
                        params.primal
                    } else {
                        -params.constraint
                    };
                }
            }
        }
        if solve_kkt(plan, w, pivot_tolerance).is_ok() {
            return Ok(());
        }
    }
}

/// Factors and solves an archived upper-CSC KKT matrix without allocation.
pub fn solve_kkt_ldl(
    matrix: CscMatrix<'_>,
    symbolic: LdlSymbolic<'_>,
    numeric: &mut LdlNumeric<'_>,
    values: &mut [f32],
    rhs: &mut [f32],
    scratch: &mut [f32],
    pivot_tolerance: f32,
) -> Result<(), LdlError> {
    if values.len() != matrix.pattern().nnz() {
        return Err(LdlError::WorkspaceTooSmall);
    }
    values.copy_from_slice(matrix.values());
    factor_upper(
        CscMatrix::new(matrix.pattern(), values),
        symbolic,
        numeric,
        pivot_tolerance,
    )?;
    solve_ldl(symbolic, numeric, rhs, scratch)
}
