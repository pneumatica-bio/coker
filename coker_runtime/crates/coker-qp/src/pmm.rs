//! Persistent proximal-method-of-multipliers state.
//!
//! The state owns no storage: all estimate vectors are borrowed from the
//! caller.  This keeps PMM updates usable in `no_std` code and makes repeated
//! solves allocation-free.

/// Validation and update failures for [`PmmState`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PmmError {
    /// One of the estimate vectors has a different length from its state
    /// vector, or the three state vectors do not have the requested shape.
    DimensionMismatch,
    /// A setting is non-finite, non-positive, or its current value is below
    /// its configured minimum.
    InvalidSettings,
    /// An estimate contains a non-finite value.
    InvalidEstimate,
    /// A residual is negative or a complementarity reduction is non-finite.
    InvalidUpdate,
}

/// PMM penalty and regularization settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PmmSettings {
    /// Equality/inequality augmented-Lagrangian penalty, `delta > 0`.
    pub delta: f32,
    /// Primal proximal regularizer, `rho > 0`.
    pub rho: f32,
    /// Lower bound retained by Algorithm 2 for `delta`.
    pub delta_min: f32,
    /// Lower bound retained by Algorithm 2 for `rho`.
    pub rho_min: f32,
}

impl PmmSettings {
    /// Validates settings and their minima.
    pub fn new(delta: f32, rho: f32, delta_min: f32, rho_min: f32) -> Result<Self, PmmError> {
        let settings = Self {
            delta,
            rho,
            delta_min,
            rho_min,
        };
        if !delta.is_finite()
            || !rho.is_finite()
            || !delta_min.is_finite()
            || !rho_min.is_finite()
            || delta <= 0.0
            || rho <= 0.0
            || delta_min <= 0.0
            || rho_min <= 0.0
            || delta < delta_min
            || rho < rho_min
        {
            return Err(PmmError::InvalidSettings);
        }
        Ok(settings)
    }
}

/// Caller-buffered persistent PMM estimate and regularizers.
///
/// `xi`, `lambda`, and `nu` are the estimates carried between PMM iterations.
/// The vectors remain owned by the caller and are copied into only through
/// [`PmmState::replace_estimate`].
pub struct PmmState<'a> {
    /// Proximal primal estimate, ξ.
    pub xi: &'a mut [f32],
    /// Equality multiplier estimate, λ.
    pub lambda: &'a mut [f32],
    /// Inequality multiplier estimate, ν.
    pub nu: &'a mut [f32],
    /// Equality/inequality penalty, δ.
    pub delta: f32,
    /// Primal proximal regularizer, ρ.
    pub rho: f32,
    delta_min: f32,
    rho_min: f32,
}

impl<'a> PmmState<'a> {
    /// Creates validated PMM state over caller-owned estimate vectors.
    pub fn new(
        xi: &'a mut [f32],
        lambda: &'a mut [f32],
        nu: &'a mut [f32],
        settings: PmmSettings,
    ) -> Result<Self, PmmError> {
        validate_vector(xi)?;
        validate_vector(lambda)?;
        validate_vector(nu)?;
        Ok(Self {
            xi,
            lambda,
            nu,
            delta: settings.delta,
            rho: settings.rho,
            delta_min: settings.delta_min,
            rho_min: settings.rho_min,
        })
    }

    /// Returns the configured lower bounds for `(delta, rho)`.
    pub fn minima(&self) -> (f32, f32) {
        (self.delta_min, self.rho_min)
    }

    /// Replaces all three estimates from caller-provided slices.
    pub fn replace_estimate(
        &mut self,
        xi: &[f32],
        lambda: &[f32],
        nu: &[f32],
    ) -> Result<(), PmmError> {
        if xi.len() != self.xi.len()
            || lambda.len() != self.lambda.len()
            || nu.len() != self.nu.len()
        {
            return Err(PmmError::DimensionMismatch);
        }
        validate_vector(xi)?;
        validate_vector(lambda)?;
        validate_vector(nu)?;
        self.xi.copy_from_slice(xi);
        self.lambda.copy_from_slice(lambda);
        self.nu.copy_from_slice(nu);
        Ok(())
    }

    /// Applies Algorithm 2's estimate and regularizer update.
    ///
    /// `primal_previous/current` and `dual_previous/current` are the infinity
    /// norm residuals `p_k,p_{k+1}` and `d_k,d_{k+1}`.  An estimate is replaced
    /// when its current residual is at most 95% of its previous residual.  The
    /// complementarity reduction `reduction` is bounded to `[0, 1]`; negative
    /// values are treated as no reduction. Improved residuals use
    /// `1-reduction`, while the other branch uses `1-reduction/3`. Both
    /// regularizers are floored at their configured minima.
    pub fn algorithm2(
        &mut self,
        primal_previous: f32,
        primal_current: f32,
        dual_previous: f32,
        dual_current: f32,
        reduction: f32,
        x: &[f32],
        y: &[f32],
        z: &[f32],
    ) -> Result<(), PmmError> {
        if !primal_previous.is_finite()
            || !primal_current.is_finite()
            || !dual_previous.is_finite()
            || !dual_current.is_finite()
            || primal_previous < 0.0
            || primal_current < 0.0
            || dual_previous < 0.0
            || dual_current < 0.0
            || !reduction.is_finite()
        {
            return Err(PmmError::InvalidUpdate);
        }
        if x.len() != self.xi.len() || y.len() != self.lambda.len() || z.len() != self.nu.len() {
            return Err(PmmError::DimensionMismatch);
        }
        validate_vector(x)?;
        validate_vector(y)?;
        validate_vector(z)?;
        let reduction = reduction.clamp(0.0, 1.0);
        let primal_good = primal_current <= 0.95 * primal_previous;
        let dual_good = dual_current <= 0.95 * dual_previous;
        if primal_good {
            self.lambda.copy_from_slice(y);
            self.nu.copy_from_slice(z);
            self.delta = (self.delta * (1.0 - reduction)).max(self.delta_min);
        } else {
            self.delta = (self.delta * (1.0 - reduction / 3.0)).max(self.delta_min);
        }
        if dual_good {
            self.xi.copy_from_slice(x);
            self.rho = (self.rho * (1.0 - reduction)).max(self.rho_min);
        } else {
            self.rho = (self.rho * (1.0 - reduction / 3.0)).max(self.rho_min);
        }
        Ok(())
    }
}

fn validate_vector(vector: &[f32]) -> Result<(), PmmError> {
    if vector.iter().any(|value| !value.is_finite()) {
        Err(PmmError::InvalidEstimate)
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_settings_and_replaces_estimates() {
        assert_eq!(
            PmmSettings::new(1.0, 1.0, 0.0, 1.0),
            Err(PmmError::InvalidSettings)
        );
        let settings = PmmSettings::new(2.0, 3.0, 0.5, 0.25).unwrap();
        let (mut xi, mut lambda, mut nu) = ([0.0; 2], [0.0; 1], [0.0; 3]);
        let mut state = PmmState::new(&mut xi, &mut lambda, &mut nu, settings).unwrap();
        state
            .replace_estimate(&[1.0, 2.0], &[3.0], &[4.0, 5.0, 6.0])
            .unwrap();
        assert_eq!(state.xi, &[1.0, 2.0]);
        assert_eq!(state.lambda, &[3.0]);
    }

    #[test]
    fn algorithm2_replaces_selected_estimates_and_respects_minima() {
        let settings = PmmSettings::new(2.0, 4.0, 1.0, 1.5).unwrap();
        let (mut xi, mut lambda, mut nu) = ([0.0], [0.0], [0.0]);
        let mut state = PmmState::new(&mut xi, &mut lambda, &mut nu, settings).unwrap();
        state
            .algorithm2(10.0, 5.0, 10.0, 10.0, 2.0, &[7.0], &[8.0], &[9.0])
            .unwrap();
        assert_eq!(state.lambda, &[8.0]);
        assert_eq!(state.xi, &[0.0]);
        assert_eq!(state.nu, &[9.0]);
        assert_eq!(state.delta, 1.0);
        assert_eq!(state.rho, 4.0 * (1.0 - 1.0 / 3.0));
    }
}
