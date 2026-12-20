use crate::{factor_upper, solve_ldl, CscError, CscMatrix, LdlError, LdlNumeric, LdlSymbolic};

/// Failure while constructing the equation-(12) initial point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InitializationError {
    /// Inputs or caller-owned output/work buffers have incompatible dimensions.
    DimensionMismatch,
    /// The regularization parameter is not finite and strictly positive.
    InvalidParameter,
    /// The assembled equation-(12) matrix is malformed.
    Csc(CscError),
    /// LDL analysis or solution failed.
    Ldl(LdlError),
}

impl From<CscError> for InitializationError {
    fn from(value: CscError) -> Self {
        Self::Csc(value)
    }
}

impl From<LdlError> for InitializationError {
    fn from(value: LdlError) -> Self {
        Self::Ldl(value)
    }
}

/// Solves equation (12) and initializes strictly positive inequality variables.
///
/// `matrix` is the caller-assembled upper-CSC matrix
/// `[(P+rho I), 0, A'; A, -delta I, 0; G, 0, -(1+delta) I]`.
/// Its dimensions must be `n + p + m`, where `c`, `b`, and `h` have lengths
/// `n`, `p`, and `m`. The matrix is factorized in-place in `numeric`, and the
/// caller's `rhs` and `scratch` buffers are reused by the callback-free LDL
/// solve. On success, `primal`, `equality_dual`, and `inequality_dual` contain
/// `x₀`, `lambda₀`, and `nu₀`; `inequality_slack` contains `s₀`.
///
/// The equation solve first produces `nu_tilde` and `s_tilde = -nu_tilde`.
/// Following §IV-A, conservative shifts are applied, then each side receives
/// half of the normalized complementarity violation. No allocation occurs.
pub fn initialize_eq12(
    matrix: CscMatrix<'_>,
    symbolic: LdlSymbolic<'_>,
    numeric: &mut LdlNumeric<'_>,
    c: &[f32],
    b: &[f32],
    h: &[f32],
    primal: &mut [f32],
    equality_dual: &mut [f32],
    inequality_slack: &mut [f32],
    inequality_dual: &mut [f32],
    rhs: &mut [f32],
    scratch: &mut [f32],
    delta: f32,
) -> Result<(), InitializationError> {
    let n = c.len();
    let p = b.len();
    let m = h.len();
    let dimension = n
        .checked_add(p)
        .and_then(|v| v.checked_add(m))
        .ok_or(InitializationError::DimensionMismatch)?;
    if !delta.is_finite()
        || delta <= 0.0
        || primal.len() != n
        || equality_dual.len() != p
        || inequality_slack.len() != m
        || inequality_dual.len() != m
        || rhs.len() != dimension
        || scratch.len() != dimension
        || matrix.pattern().rows() != dimension
        || matrix.pattern().columns() != dimension
    {
        return Err(if !delta.is_finite() || delta <= 0.0 {
            InitializationError::InvalidParameter
        } else {
            InitializationError::DimensionMismatch
        });
    }
    matrix.validate()?;
    symbolic
        .validate(dimension)
        .map_err(|_| InitializationError::DimensionMismatch)?;

    for i in 0..n {
        rhs[i] = -c[i];
    }
    rhs[n..n + p].copy_from_slice(&b[..p]);
    for i in 0..m {
        rhs[n + p + i] = h[i];
    }
    factor_upper(matrix, symbolic, numeric, 1.0e-7)?;
    solve_ldl(symbolic, numeric, rhs, scratch)?;

    primal.copy_from_slice(&rhs[..n]);
    equality_dual.copy_from_slice(&rhs[n..n + p]);
    for i in 0..m {
        inequality_dual[i] = rhs[n + p + i];
        inequality_slack[i] = -inequality_dual[i];
    }

    let mut shift_s = 0.0_f32;
    let mut shift_z = 0.0_f32;
    for i in 0..m {
        if inequality_slack[i] < 0.0 {
            shift_s = shift_s.max(-1.5 * inequality_slack[i]);
        }
        if inequality_dual[i] < 0.0 {
            shift_z = shift_z.max(-1.5 * inequality_dual[i]);
        }
    }
    let mut complementarity = 0.0_f32;
    let mut sum_s = 0.0_f32;
    let mut sum_z = 0.0_f32;
    for i in 0..m {
        let s = inequality_slack[i] + shift_s;
        let z = inequality_dual[i] + shift_z;
        complementarity += s * z;
        sum_s += s;
        sum_z += z;
    }
    if sum_z > 0.0 {
        shift_s += 0.5 * complementarity / sum_z;
    }
    if sum_s > 0.0 {
        shift_z += 0.5 * complementarity / sum_s;
    }
    for i in 0..m {
        inequality_slack[i] += shift_s;
        inequality_dual[i] += shift_z;
        if inequality_slack[i] <= 0.0 {
            inequality_slack[i] = f32::EPSILON;
        }
        if inequality_dual[i] <= 0.0 {
            inequality_dual[i] = f32::EPSILON;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numerical_test_support::{assert_close, LdlBuffers};
    use crate::CscPattern;

    #[test]
    fn equation12_values_and_shifts() {
        // Diagonal equation-(12) system: H=2, -delta=-1, -(1+delta)=-2.
        let pattern = CscPattern::new(5, 5, &[0, 1, 2, 3, 4, 5], &[0, 1, 2, 3, 4]);
        let values = [2.0, -1.0, -2.0, -2.0, -2.0];
        let matrix = CscMatrix::new(pattern, &values);
        let symbolic = LdlSymbolic::new(&[u32::MAX; 5], &[0, 0, 0, 0, 0, 0]);
        let mut buffers = LdlBuffers::<5, 0>::new();
        let mut numeric = buffers.numeric(symbolic.l_nnz());
        let mut x = [0.0];
        let mut y = [0.0];
        let mut s = [0.0; 3];
        let mut z = [0.0; 3];
        let mut rhs = [0.0; 5];
        let mut scratch = [0.0; 5];
        initialize_eq12(
            matrix,
            symbolic,
            &mut numeric,
            &[4.0],
            &[2.0],
            &[-2.0, 1.0, 0.0],
            &mut x,
            &mut y,
            &mut s,
            &mut z,
            &mut rhs,
            &mut scratch,
            1.0,
        )
        .unwrap();
        assert_eq!(x[0], -2.0);
        assert_eq!(y[0], -2.0);
        assert!(s.iter().all(|v| *v > 0.0));
        assert!(z.iter().all(|v| *v > 0.0));
        assert_close(s[0], 0.95454544, 1e-6);
        assert_close(z[0], 2.0625, 1e-6);
    }
}
