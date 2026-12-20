//! Allocation-free residuals for the QP primal-dual PMM step.
//!
//! The routines here use the equation (6) signs from the QP paper.  All
//! vectors and sparse matrices are borrowed; callers provide the single
//! length-`n` scratch vector needed by the sparse products.

use crate::{CscError, CscMatrix};

/// Input/output size or invalid diagonal data in a residual calculation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidualError {
    /// One vector or output buffer has the wrong dimension.
    DimensionMismatch,
    /// A CSC matrix has malformed structure or value storage.
    Csc(CscError),
    /// A zero entry in `z` makes `Z⁻¹ r_s` undefined.
    ZeroMultiplier,
}

impl From<CscError> for ResidualError {
    fn from(error: CscError) -> Self {
        Self::Csc(error)
    }
}

fn dimensions(
    hessian: CscMatrix<'_>,
    equality: CscMatrix<'_>,
    inequality: CscMatrix<'_>,
    n: usize,
    p: usize,
    m: usize,
) -> Result<(), ResidualError> {
    if hessian.pattern().rows() != n
        || hessian.pattern().columns() != n
        || equality.pattern().rows() != p
        || equality.pattern().columns() != n
        || inequality.pattern().rows() != m
        || inequality.pattern().columns() != n
    {
        return Err(ResidualError::DimensionMismatch);
    }
    Ok(())
}

/// Computes the four equation (6) residuals of QP.
///
/// The outputs are, respectively,
/// `r_x = -(Px + c + rho(x - xi) + Aᵀy + Gᵀz)`,
/// `r_y = -(Ax - delta(y - lambda) - b)`,
/// `r_z = -(Gx - delta(z - nu) - h + s)`, and
/// `r_s = -s ◦ z + sigma * mu * 1`.
///
/// `hessian` is the symmetric quadratic matrix (upper CSC is supported by
/// [`CscMatrix::symmetric_upper_mul`]); `equality` and `inequality` are the
/// CSC matrices `A` and `G`. `scratch` must have length `x.len()` and is
/// reused for each sparse product. No allocation is performed.
#[allow(clippy::too_many_arguments)]
pub fn compute_equation_six_residuals(
    hessian: CscMatrix<'_>,
    equality: CscMatrix<'_>,
    inequality: CscMatrix<'_>,
    x: &[f32],
    xi: &[f32],
    c: &[f32],
    y: &[f32],
    lambda: &[f32],
    b: &[f32],
    z: &[f32],
    nu: &[f32],
    h: &[f32],
    s: &[f32],
    rho: f32,
    delta: f32,
    sigma: f32,
    mu: f32,
    r_x: &mut [f32],
    r_y: &mut [f32],
    r_z: &mut [f32],
    r_s: &mut [f32],
    scratch: &mut [f32],
) -> Result<(), ResidualError> {
    let n = x.len();
    let p = y.len();
    let m = z.len();
    if xi.len() != n
        || c.len() != n
        || r_x.len() != n
        || scratch.len() != n
        || lambda.len() != p
        || b.len() != p
        || r_y.len() != p
        || nu.len() != m
        || h.len() != m
        || s.len() != m
        || r_z.len() != m
        || r_s.len() != m
    {
        return Err(ResidualError::DimensionMismatch);
    }
    dimensions(hessian, equality, inequality, n, p, m)?;

    hessian.symmetric_upper_mul(x, scratch)?;
    for i in 0..n {
        r_x[i] = -(scratch[i] + c[i] + rho * (x[i] - xi[i]));
    }
    equality.transpose_mul(y, scratch)?;
    for i in 0..n {
        r_x[i] -= scratch[i];
    }
    inequality.transpose_mul(z, scratch)?;
    for i in 0..n {
        r_x[i] -= scratch[i];
    }

    equality.mul(x, r_y)?;
    for i in 0..p {
        r_y[i] = -(r_y[i] - delta * (y[i] - lambda[i]) - b[i]);
    }
    inequality.mul(x, r_z)?;
    for i in 0..m {
        r_z[i] = -(r_z[i] - delta * (z[i] - nu[i]) - h[i] + s[i]);
        r_s[i] = -s[i] * z[i] + sigma * mu;
    }
    Ok(())
}

/// Builds the reduced Newton right-hand side after eliminating `Δs`.
///
/// The output is concatenated as `[r_x, r_y, r̄_z]`, where
/// `r̄_z = r_z - Z⁻¹ r_s`. This is the right-hand side for the symmetric
/// reduced system in QP Remark 1. `out` must have length
/// `r_x.len() + r_y.len() + r_z.len()`. Every `z[i]` must be nonzero.
/// The operation is allocation-free.
pub fn build_reduced_rhs(
    r_x: &[f32],
    r_y: &[f32],
    r_z: &[f32],
    r_s: &[f32],
    z: &[f32],
    out: &mut [f32],
) -> Result<(), ResidualError> {
    if r_s.len() != r_z.len()
        || z.len() != r_z.len()
        || out.len() != r_x.len() + r_y.len() + r_z.len()
    {
        return Err(ResidualError::DimensionMismatch);
    }
    let n = r_x.len();
    let p = r_y.len();
    out[..n].copy_from_slice(r_x);
    out[n..n + p].copy_from_slice(r_y);
    for i in 0..r_z.len() {
        if z[i] == 0.0 {
            return Err(ResidualError::ZeroMultiplier);
        }
        out[n + p + i] = r_z[i] - r_s[i] / z[i];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numerical_test_support::matrix;

    #[test]
    fn equation_six_matches_hand_calculation() {
        // P = [[2, 1], [1, 3]], A = [[1, 2]], G = [[2, -1]].
        let p = matrix(2, 2, &[0, 1, 3], &[0, 0, 1], &[2.0, 1.0, 3.0]);
        let a = matrix(1, 2, &[0, 1, 2], &[0, 0], &[1.0, 2.0]);
        let g = matrix(1, 2, &[0, 1, 2], &[0, 0], &[2.0, -1.0]);
        let mut rx = [0.0; 2];
        let mut ry = [0.0; 1];
        let mut rz = [0.0; 1];
        let mut rs = [0.0; 1];
        let mut scratch = [0.0; 2];
        compute_equation_six_residuals(
            p,
            a,
            g,
            &[1.0, 2.0],
            &[0.5, 1.0],
            &[1.0, -2.0],
            &[3.0],
            &[0.5],
            &[4.0],
            &[2.0],
            &[1.0],
            &[5.0],
            &[6.0],
            2.0,
            3.0,
            0.5,
            4.0,
            &mut rx,
            &mut ry,
            &mut rz,
            &mut rs,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(rx, [-13.0, -11.0]);
        assert_eq!(ry, [6.5]);
        assert_eq!(rz, [2.0]);
        assert_eq!(rs, [-10.0]);
    }

    #[test]
    fn reduced_rhs_subtracts_z_inverse_rs() {
        let mut out = [0.0; 4];
        build_reduced_rhs(
            &[1.0],
            &[2.0],
            &[6.0, 8.0],
            &[2.0, -4.0],
            &[2.0, 4.0],
            &mut out,
        )
        .unwrap();
        assert_eq!(out, [1.0, 2.0, 5.0, 9.0]);
    }
}
