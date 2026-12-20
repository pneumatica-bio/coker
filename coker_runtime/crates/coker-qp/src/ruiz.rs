//! Allocation-free Ruiz equilibration for a convex QP in CSC storage.

use super::csc::{CscError, CscMatrix, CscPattern};

const DEFAULT_MIN_SCALE: f32 = 1.0e-4;
const DEFAULT_MAX_SCALE: f32 = 1.0e4;
const MAX_RUIZ_ITERATIONS: u32 = 100;

/// Configuration for bounded Ruiz iterations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RuizConfig {
    /// Number of equilibration passes, capped at 100.
    pub iterations: u32,
    /// Lower bound for each diagonal factor.
    pub min_scale: f32,
    /// Upper bound for each diagonal factor.
    pub max_scale: f32,
}

impl Default for RuizConfig {
    fn default() -> Self {
        Self {
            iterations: 10,
            min_scale: DEFAULT_MIN_SCALE,
            max_scale: DEFAULT_MAX_SCALE,
        }
    }
}

/// Caller-owned output factors and scratch storage.
#[derive(Debug)]
pub struct RuizScales<'a> {
    /// Scalar multiplying the objective (Hessian and linear term).
    pub objective: &'a mut f32,
    /// Diagonal factors multiplying variable columns and rows.
    pub variable: &'a mut [f32],
    /// Diagonal factors multiplying constraint rows.
    pub constraint: &'a mut [f32],
    /// Scratch, with one element per variable.
    pub variable_workspace: &'a mut [f32],
    /// Scratch, with one element per constraint.
    pub constraint_workspace: &'a mut [f32],
}

/// Errors reported before scaling output is committed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuizError {
    /// A CSC structure or numeric slice is malformed.
    Csc(CscError),
    /// Scale or scratch lengths do not match QP dimensions.
    DimensionMismatch,
    /// Bounds are not finite, positive, or ordered.
    InvalidConfig,
    /// A numeric coefficient or objective entry is not finite.
    NonFiniteInput,
    /// The objective vector has the wrong length.
    ObjectiveDimensionMismatch,
}

impl From<CscError> for RuizError {
    fn from(error: CscError) -> Self {
        Self::Csc(error)
    }
}

/// Computes objective, variable, and constraint factors in-place.
///
/// `p` is symmetric upper CSC and `a` is general CSC. The resulting scaled
/// data uses `P'[i,j] = objective*variable[i]*P[i,j]*variable[j]`,
/// `c'[i] = objective*variable[i]*c[i]`, and
/// `A'[r,j] = constraint[r]*A[r,j]*variable[j]`. Bounds are multiplied by
/// their corresponding constraint factor. No allocation occurs.
pub fn equilibrate(
    p: CscMatrix<'_>,
    a: CscMatrix<'_>,
    linear: &[f32],
    config: RuizConfig,
    scales: RuizScales<'_>,
) -> Result<(), RuizError> {
    let p_check = p.validate();
    if let Err(error) = p_check {
        return Err(RuizError::Csc(error));
    }
    let a_check = a.validate();
    if let Err(error) = a_check {
        return Err(RuizError::Csc(error));
    }
    let n = p.pattern().columns();
    let m = a.pattern().rows();
    if p.pattern().rows() != n
        || a.pattern().columns() != n
        || scales.variable.len() != n
        || scales.variable_workspace.len() != n
        || scales.constraint.len() != m
        || scales.constraint_workspace.len() != m
    {
        return Err(RuizError::DimensionMismatch);
    }
    if linear.len() != n {
        return Err(RuizError::ObjectiveDimensionMismatch);
    }
    if !config.min_scale.is_finite()
        || !config.max_scale.is_finite()
        || config.min_scale <= 0.0
        || config.max_scale < config.min_scale
    {
        return Err(RuizError::InvalidConfig);
    }

    for &value in p.values().iter().chain(a.values()).chain(linear.iter()) {
        if !value.is_finite() {
            return Err(RuizError::NonFiniteInput);
        }
    }
    *scales.objective = 1.0;
    scales.variable.fill(1.0);
    scales.constraint.fill(1.0);
    let mut objective_norm = 0.0_f32;
    for &value in p.values().iter().chain(linear.iter()) {
        objective_norm = objective_norm.max(value.abs());
    }
    if objective_norm > 1.0 {
        *scales.objective = 1.0 / objective_norm;
    }

    for _ in 0..config.iterations.min(MAX_RUIZ_ITERATIONS) {
        scales.variable_workspace.fill(0.0);
        scales.constraint_workspace.fill(0.0);
        for column in 0..n {
            let range = p.pattern().column_range(column)?;
            for slot in range {
                let row = p.pattern().row_indices()[slot] as usize;
                let value = (p.values()[slot] * *scales.objective).abs()
                    * scales.variable[row]
                    * scales.variable[column];
                scales.variable_workspace[row] = scales.variable_workspace[row].max(value);
                scales.variable_workspace[column] = scales.variable_workspace[column].max(value);
            }
        }
        for column in 0..n {
            let range = a.pattern().column_range(column)?;
            for slot in range {
                let row = a.pattern().row_indices()[slot] as usize;
                let value =
                    a.values()[slot].abs() * scales.constraint[row] * scales.variable[column];
                scales.variable_workspace[column] = scales.variable_workspace[column].max(value);
                scales.constraint_workspace[row] = scales.constraint_workspace[row].max(value);
            }
        }
        for value in scales.variable_workspace.iter_mut() {
            *value = factor(*value, config.min_scale, config.max_scale);
        }
        for value in scales.constraint_workspace.iter_mut() {
            *value = factor(*value, config.min_scale, config.max_scale);
        }
        for i in 0..n {
            scales.variable[i] = (scales.variable[i] * scales.variable_workspace[i])
                .clamp(config.min_scale, config.max_scale);
        }
        for i in 0..m {
            scales.constraint[i] = (scales.constraint[i] * scales.constraint_workspace[i])
                .clamp(config.min_scale, config.max_scale);
        }
    }
    Ok(())
}

fn factor(norm: f32, min: f32, max: f32) -> f32 {
    if norm > 0.0 {
        (1.0_f32 / sqrt(norm)).clamp(min, max)
    } else {
        1.0_f32
    }
}

// Newton iteration avoids pulling a floating-point/math dependency into the
// strict no_std crate. Sixteen steps cover the full f32 exponent range.
fn sqrt(value: f32) -> f32 {
    let mut estimate = if value >= 1.0 { value } else { 1.0 };
    for _ in 0..16 {
        estimate = 0.5_f32 * (estimate + value / estimate);
    }
    estimate
}

/// Applies the objective and variable factors to upper-triangular Hessian values.
pub fn apply_hessian(
    pattern: CscPattern<'_>,
    values: &mut [f32],
    objective: f32,
    variable: &[f32],
) -> Result<(), CscError> {
    if values.len() != pattern.nnz()
        || variable.len() != pattern.columns()
        || pattern.rows() != pattern.columns()
    {
        return Err(CscError::DimensionMismatch);
    }
    for column in 0..pattern.columns() {
        for slot in pattern.column_range(column)? {
            let row = pattern.row_indices()[slot] as usize;
            if row > column {
                return Err(CscError::EntryBelowDiagonal);
            }
            values[slot] *= objective * variable[row] * variable[column];
        }
    }
    Ok(())
}

/// Applies objective and variable factors to a linear objective vector.
pub fn apply_linear(linear: &mut [f32], objective: f32, variable: &[f32]) -> Result<(), CscError> {
    if linear.len() != variable.len() {
        return Err(CscError::DimensionMismatch);
    }
    for i in 0..linear.len() {
        linear[i] *= objective * variable[i];
    }
    Ok(())
}

/// Applies constraint and variable factors to a general CSC matrix.
pub fn apply_constraints(
    pattern: CscPattern<'_>,
    values: &mut [f32],
    variable: &[f32],
    constraint: &[f32],
) -> Result<(), CscError> {
    if values.len() != pattern.nnz()
        || variable.len() != pattern.columns()
        || constraint.len() != pattern.rows()
    {
        return Err(CscError::DimensionMismatch);
    }
    for column in 0..pattern.columns() {
        for slot in pattern.column_range(column)? {
            values[slot] *= constraint[pattern.row_indices()[slot] as usize] * variable[column];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {

    use super::*;
    #[test]
    fn exact_application_conventions() {
        let p = CscPattern::new(2, 2, &[0, 1, 3], &[0, 0, 1]);
        let mut pv = [2.0, 3.0, 4.0];
        apply_hessian(p, &mut pv, 5.0, &[2.0, 3.0]).unwrap();
        assert_eq!(pv, [40.0, 90.0, 180.0]);
        let mut av = [7.0, 11.0];
        let a = CscPattern::new(2, 1, &[0, 2], &[0, 1]);
        apply_constraints(a, &mut av, &[3.0], &[2.0, 4.0]).unwrap();
        assert_eq!(av, [42.0, 132.0]);
    }

    #[test]
    fn iterations_reduce_coefficient_norm() {
        let p = CscPattern::new(2, 2, &[0, 1, 3], &[0, 0, 1]);
        let a = CscPattern::new(2, 2, &[0, 2, 4], &[0, 1, 0, 1]);
        let mut scaled_p = [100.0, 10.0, 1.0];
        let mut scaled_a = [20.0, 2.0, 3.0, 30.0];
        let mut objective = 0.0;
        let mut variable = [0.0; 2];
        let mut constraint = [0.0; 2];
        let mut variable_workspace = [0.0; 2];
        let mut constraint_workspace = [0.0; 2];
        equilibrate(
            CscMatrix::new(p, &scaled_p),
            CscMatrix::new(a, &scaled_a),
            &[1.0, 1.0],
            RuizConfig {
                iterations: 8,
                ..Default::default()
            },
            RuizScales {
                objective: &mut objective,
                variable: &mut variable,
                constraint: &mut constraint,
                variable_workspace: &mut variable_workspace,
                constraint_workspace: &mut constraint_workspace,
            },
        )
        .unwrap();
        assert!(variable[0] != 1.0 || variable[1] != 1.0);
        apply_hessian(p, &mut scaled_p, objective, &variable).unwrap();
        apply_constraints(a, &mut scaled_a, &variable, &constraint).unwrap();
        assert!(
            scaled_p
                .iter()
                .chain(scaled_a.iter())
                .map(|x| x.abs())
                .fold(0.0_f32, f32::max)
                < 100.0
        );
    }

    #[test]
    fn zero_pass_keeps_unit_factors() {
        let p = CscPattern::new(1, 1, &[0, 1], &[0]);
        let mut o = 0.0;
        let mut v = [0.0];
        let mut c = [];
        let mut vw = [0.0];
        let mut cw = [];
        equilibrate(
            CscMatrix::new(p, &[16.0]),
            CscMatrix::new(CscPattern::new(0, 1, &[0, 0], &[]), &[]),
            &[2.0],
            RuizConfig {
                iterations: 0,
                ..Default::default()
            },
            RuizScales {
                objective: &mut o,
                variable: &mut v,
                constraint: &mut c,
                variable_workspace: &mut vw,
                constraint_workspace: &mut cw,
            },
        )
        .unwrap();
        assert_eq!(o, 1.0 / 16.0);
        assert_eq!(v, [1.0]);
    }
}
