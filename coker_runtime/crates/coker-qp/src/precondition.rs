use crate::{CscError, CscMatrix};

/// Failure while validating a diagonal preconditioner plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreconditionerError {
    /// A scale vector does not match the corresponding problem dimension.
    DimensionMismatch,
    /// A scale is non-finite or not strictly positive.
    InvalidScale,
    /// A CSC matrix or numeric output buffer is malformed.
    Csc(CscError),
}

impl From<CscError> for PreconditionerError {
    fn from(value: CscError) -> Self {
        Self::Csc(value)
    }
}

/// Artifact-produced diagonal scaling for a fixed QP topology.
///
/// The compiler derives these scales from the complete static problem data and
/// serializes them with the symbolic LDL plan. Runtime updates only apply the
/// stored scales; they do not rerun Ruiz equilibration or allocate scratch
/// storage. The transformed problem uses `x = D x_scaled` and a positive
/// objective scale `c`:
///
/// - `P_scaled = c D P D`,
/// - `q_scaled = c D q`,
/// - `A_scaled = E A D`,
/// - `l_scaled = E l`, `u_scaled = E u`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StaticPreconditioner<'a> {
    objective_scale: f32,
    variable_scale: &'a [f32],
    constraint_scale: &'a [f32],
}

impl<'a> StaticPreconditioner<'a> {
    /// Creates a preconditioner plan without validating its dimensions or scales.
    pub const fn new(
        objective_scale: f32,
        variable_scale: &'a [f32],
        constraint_scale: &'a [f32],
    ) -> Self {
        Self {
            objective_scale,
            variable_scale,
            constraint_scale,
        }
    }

    /// Returns the positive objective scaling factor.
    pub const fn objective_scale(self) -> f32 {
        self.objective_scale
    }

    /// Returns the decision-variable diagonal scale `D`.
    pub const fn variable_scale(self) -> &'a [f32] {
        self.variable_scale
    }

    /// Returns the constraint diagonal scale `E`.
    pub const fn constraint_scale(self) -> &'a [f32] {
        self.constraint_scale
    }

    /// Validates the dimensions and positivity of every stored scale.
    pub fn validate(self, variables: usize, constraints: usize) -> Result<(), PreconditionerError> {
        if self.variable_scale.len() != variables || self.constraint_scale.len() != constraints {
            return Err(PreconditionerError::DimensionMismatch);
        }
        if !self.objective_scale.is_finite() || self.objective_scale <= 0.0 {
            return Err(PreconditionerError::InvalidScale);
        }
        for &scale in self.variable_scale.iter().chain(self.constraint_scale) {
            if !scale.is_finite() || scale <= 0.0 {
                return Err(PreconditionerError::InvalidScale);
            }
        }
        Ok(())
    }

    /// Scales upper-triangular Hessian values into caller-owned output storage.
    pub fn scale_hessian(
        self,
        hessian: CscMatrix<'_>,
        output: &mut [f32],
    ) -> Result<(), PreconditionerError> {
        self.validate(hessian.pattern().columns(), self.constraint_scale.len())?;
        if hessian.pattern().rows() != hessian.pattern().columns()
            || output.len() != hessian.values().len()
        {
            return Err(PreconditionerError::DimensionMismatch);
        }
        hessian.validate()?;
        for column in 0..hessian.pattern().columns() {
            let range = hessian.pattern().column_range(column)?;
            for slot in range {
                let row = hessian.pattern().row_indices()[slot] as usize;
                output[slot] = self.objective_scale
                    * self.variable_scale[row]
                    * hessian.values()[slot]
                    * self.variable_scale[column];
            }
        }
        Ok(())
    }

    /// Scales CSC constraint values into caller-owned output storage.
    pub fn scale_constraints(
        self,
        constraints: CscMatrix<'_>,
        output: &mut [f32],
    ) -> Result<(), PreconditionerError> {
        self.validate(
            constraints.pattern().columns(),
            constraints.pattern().rows(),
        )?;
        if output.len() != constraints.values().len() {
            return Err(PreconditionerError::DimensionMismatch);
        }
        constraints.validate()?;
        for column in 0..constraints.pattern().columns() {
            let range = constraints.pattern().column_range(column)?;
            for slot in range {
                let row = constraints.pattern().row_indices()[slot] as usize;
                output[slot] = self.constraint_scale[row]
                    * constraints.values()[slot]
                    * self.variable_scale[column];
            }
        }
        Ok(())
    }

    /// Scales the linear objective vector into caller-owned output storage.
    pub fn scale_linear(
        &self,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<(), PreconditionerError> {
        if input.len() != self.variable_scale.len() || output.len() != input.len() {
            return Err(PreconditionerError::DimensionMismatch);
        }
        for index in 0..input.len() {
            output[index] = self.objective_scale * self.variable_scale[index] * input[index];
        }
        Ok(())
    }

    /// Converts a solved scaled decision vector back to physical coordinates.
    pub fn unscale_primal(
        &self,
        scaled: &[f32],
        output: &mut [f32],
    ) -> Result<(), PreconditionerError> {
        if scaled.len() != self.variable_scale.len() || output.len() != scaled.len() {
            return Err(PreconditionerError::DimensionMismatch);
        }
        for index in 0..scaled.len() {
            output[index] = self.variable_scale[index] * scaled[index];
        }
        Ok(())
    }

    /// Converts one scaled certificate multiplier to the original QP units.
    ///
    /// The scaled constraints use `E A D` while the scaled objective uses the
    /// positive factor `c`. Therefore a Farkas multiplier from the scaled
    /// system represents the original multiplier `E * scaled / c`. The
    /// conversion is performed in `f64` so certificate validation does not
    /// discard precision before normalization.
    pub fn unscale_farkas_multiplier(self, scaled: f32, constraint: usize) -> f64 {
        f64::from(scaled) * f64::from(self.constraint_scale[constraint])
            / f64::from(self.objective_scale)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CscPattern;

    #[test]
    fn scales_hessian_and_constraints_without_allocation() {
        let preconditioner = StaticPreconditioner::new(2.0, &[3.0, 5.0], &[7.0]);
        let p = CscMatrix::new(
            CscPattern::new(2, 2, &[0, 1, 3], &[0, 0, 1]),
            &[1.0, 2.0, 4.0],
        );
        let a = CscMatrix::new(CscPattern::new(1, 2, &[0, 1, 2], &[0, 0]), &[11.0, 13.0]);
        let mut p_scaled = [0.0; 3];
        let mut a_scaled = [0.0; 2];

        preconditioner.scale_hessian(p, &mut p_scaled).unwrap();
        preconditioner.scale_constraints(a, &mut a_scaled).unwrap();

        assert_eq!(p_scaled, [18.0, 60.0, 200.0]);
        assert_eq!(a_scaled, [231.0, 455.0]);
    }

    #[test]
    fn unscales_farkas_multiplier_to_original_constraint_units() {
        let preconditioner = StaticPreconditioner::new(2.0, &[1.0], &[3.0, 5.0]);

        assert_eq!(preconditioner.unscale_farkas_multiplier(4.0, 1), 10.0);
    }
}
