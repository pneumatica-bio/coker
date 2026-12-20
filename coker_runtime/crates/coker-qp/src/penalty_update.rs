//! Allocation-free penalty and proximal-estimate updates from QP Algorithm 2.

/// Failure caused by mismatched caller-owned vectors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PenaltyUpdateError {
    /// A supplied vector does not have the length of its corresponding estimate.
    DimensionMismatch,
}

/// Computes the relative complementarity reduction used as `r` by Algorithm 2.
///
/// The result is `1 - (s_newᵀ z_new) / (s_oldᵀ z_old)`, clamped to `[0, 1]`.
/// A zero or non-finite old complementarity, or mismatched slices, produces zero.
pub fn estimate_complementarity_reduction(
    old_slack: &[f32],
    old_dual: &[f32],
    new_slack: &[f32],
    new_dual: &[f32],
) -> f32 {
    if old_slack.len() != old_dual.len()
        || new_slack.len() != new_dual.len()
        || old_slack.len() != new_slack.len()
    {
        return 0.0;
    }
    let mut old = 0.0;
    let mut new = 0.0;
    for (((&s_old, &z_old), &s_new), &z_new) in
        old_slack.iter().zip(old_dual).zip(new_slack).zip(new_dual)
    {
        old += s_old * z_old;
        new += s_new * z_new;
    }
    if !old.is_finite() || !new.is_finite() || old <= 0.0 {
        return 0.0;
    }
    let reduction = 1.0 - new / old;
    if reduction.is_finite() {
        reduction.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Caller-owned proximal estimates and penalty parameters.
///
/// The three vectors are updated in place, so this type performs no allocation.
/// `delta_min` and `rho_min` are hard lower bounds applied after every update.
pub struct PenaltyState<'a> {
    xi: &'a mut [f32],
    lambda: &'a mut [f32],
    nu: &'a mut [f32],
    delta: f32,
    rho: f32,
    delta_min: f32,
    rho_min: f32,
}

impl<'a> PenaltyState<'a> {
    /// Creates an update state over caller-owned proximal vectors.
    pub const fn new(
        xi: &'a mut [f32],
        lambda: &'a mut [f32],
        nu: &'a mut [f32],
        delta: f32,
        rho: f32,
        delta_min: f32,
        rho_min: f32,
    ) -> Self {
        Self {
            xi,
            lambda,
            nu,
            delta,
            rho,
            delta_min,
            rho_min,
        }
    }

    /// Applies Algorithm 2 using old/new primal and dual residual infinity norms.
    ///
    /// Progress means `new <= 0.95 * old`. On progress, the associated estimate
    /// is accepted and its penalty decreases by `r`; otherwise only a conservative
    /// `r / 3` decrease is made. Penalties are always clamped to their bounds.
    pub fn apply(
        &mut self,
        x_new: &[f32],
        y_new: &[f32],
        z_new: &[f32],
        primal_old: f32,
        primal_new: f32,
        dual_old: f32,
        dual_new: f32,
        reduction: f32,
    ) -> Result<(), PenaltyUpdateError> {
        if self.xi.len() != x_new.len()
            || self.lambda.len() != y_new.len()
            || self.nu.len() != z_new.len()
        {
            return Err(PenaltyUpdateError::DimensionMismatch);
        }
        let r = if reduction.is_finite() {
            reduction.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let delta_progress = primal_new <= 0.95 * primal_old;
        if delta_progress {
            self.lambda.copy_from_slice(y_new);
            self.nu.copy_from_slice(z_new);
            self.delta *= 1.0 - r;
        } else {
            self.delta *= 1.0 - r / 3.0;
        }
        if dual_new <= 0.95 * dual_old {
            self.xi.copy_from_slice(x_new);
            self.rho *= 1.0 - r;
        } else {
            self.rho *= 1.0 - r / 3.0;
        }
        self.delta = self.delta.max(self.delta_min);
        self.rho = self.rho.max(self.rho_min);
        Ok(())
    }

    /// Returns the current equality penalty parameter.
    pub const fn delta(&self) -> f32 {
        self.delta
    }

    /// Returns the current proximal penalty parameter.
    pub const fn rho(&self) -> f32 {
        self.rho
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numerical_test_support::assert_close;

    #[test]
    fn estimate_is_relative_complementarity_reduction() {
        let reduction =
            estimate_complementarity_reduction(&[2.0, 2.0], &[2.0, 2.0], &[1.0, 1.0], &[1.0, 1.0]);
        assert_close(reduction, 0.75, 1e-6);
    }

    #[test]
    fn progress_updates_multipliers_and_conservatively_decreases_penalties() {
        let mut xi = [0.0, 0.0];
        let mut lambda = [3.0];
        let mut nu = [4.0, 5.0];
        let (delta, rho) = {
            let mut state = PenaltyState::new(&mut xi, &mut lambda, &mut nu, 10.0, 9.0, 1.0, 2.0);
            state
                .apply(&[7.0, 8.0], &[1.0], &[2.0, 3.0], 1.0, 0.8, 1.0, 0.8, 0.2)
                .unwrap();
            (state.delta(), state.rho())
        };
        assert_eq!(xi, [7.0, 8.0]);
        assert_eq!(lambda, [1.0]);
        assert_eq!(nu, [2.0, 3.0]);
        assert_close(delta, 8.0, 1e-6);
        assert_close(rho, 7.2, 1e-6);
    }

    #[test]
    fn non_progress_keeps_estimates_and_uses_one_third_decrease() {
        let mut xi = [0.0];
        let mut lambda = [3.0];
        let mut nu = [4.0];
        let (delta, rho) = {
            let mut state = PenaltyState::new(&mut xi, &mut lambda, &mut nu, 10.0, 9.0, 1.0, 2.0);
            state
                .apply(&[7.0], &[1.0], &[2.0], 1.0, 1.0, 1.0, 1.0, 0.2)
                .unwrap();
            (state.delta(), state.rho())
        };
        assert_eq!(xi, [0.0]);
        assert_eq!(lambda, [3.0]);
        assert_eq!(nu, [4.0]);
        assert_close(delta, 10.0 * (1.0 - 0.2 / 3.0), 1e-6);
        assert_close(rho, 9.0 * (1.0 - 0.2 / 3.0), 1e-6);
    }
}
