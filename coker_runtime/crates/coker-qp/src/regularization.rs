//! Bounded diagonal perturbations for pivot-free KKT factorization retries.
//!
//! QP relies on a quasi-definite KKT matrix so that pivot-free LDL succeeds.
//! When a rare numerical failure violates that condition, callers can retry with
//! larger positive regularization. This module owns only retry policy/state;
//! factorization remains the caller's responsibility.

#![allow(clippy::float_cmp)]

/// Positive diagonal regularization values used by the QP KKT system.
///
/// `primal` is the positive term on the primal block (`rho`), while
/// `constraint` is the magnitude of the negative equality/inequality block
/// term (`delta`). Both values are perturbed together without allocating.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RegularizationParameters {
    /// Positive primal-block regularization (`rho`).
    pub primal: f32,
    /// Positive constraint-block regularization magnitude (`delta`).
    pub constraint: f32,
}

/// Configuration for bounded geometric regularization retries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RegularizationPolicy {
    initial: RegularizationParameters,
    growth_factor: f32,
    maximum: RegularizationParameters,
    max_retries: u32,
}

/// Caller-owned progress through one factorization/retry sequence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RegularizationState {
    current: RegularizationParameters,
    retries: u32,
}

/// Error returned when no further factorization retry is permitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegularizationError {
    /// Policy values are non-finite, non-positive, or otherwise inconsistent.
    InvalidPolicy,
    /// The configured number of retries has been consumed.
    RetryLimit,
    /// The policy reached its bounded maximum regularization.
    Saturated,
}

impl RegularizationPolicy {
    /// Creates a policy. The initial values must be positive and no greater
    /// than the corresponding maxima; `growth_factor` must be greater than one.
    pub const fn new(
        initial: RegularizationParameters,
        growth_factor: f32,
        maximum: RegularizationParameters,
        max_retries: u32,
    ) -> Result<Self, RegularizationError> {
        if !initial.primal.is_finite()
            || !initial.constraint.is_finite()
            || !maximum.primal.is_finite()
            || !maximum.constraint.is_finite()
            || !growth_factor.is_finite()
            || initial.primal <= 0.0
            || initial.constraint <= 0.0
            || maximum.primal < initial.primal
            || maximum.constraint < initial.constraint
            || growth_factor <= 1.0
        {
            return Err(RegularizationError::InvalidPolicy);
        }
        Ok(Self {
            initial,
            growth_factor,
            maximum,
            max_retries,
        })
    }

    /// Returns the initial regularization values.
    pub const fn initial(self) -> RegularizationParameters {
        self.initial
    }

    /// Starts a fresh sequence. The returned state is caller-owned and may be
    /// stored in an embedded solver workspace.
    pub const fn start(self) -> RegularizationState {
        RegularizationState {
            current: self.initial,
            retries: 0,
        }
    }

    /// Returns the largest allowed regularization values.
    pub const fn maximum(self) -> RegularizationParameters {
        self.maximum
    }

    /// Returns the configured number of retries after the initial attempt.
    pub const fn max_retries(self) -> u32 {
        self.max_retries
    }
}

impl RegularizationState {
    /// Returns values to use for the current factorization attempt.
    pub const fn parameters(self) -> RegularizationParameters {
        self.current
    }

    /// Number of failed attempts that have already caused a perturbation.
    pub const fn retries(self) -> u32 {
        self.retries
    }

    /// Advances to the next bounded perturbation after a factorization failure.
    ///
    /// The maximum is tried at most once. A subsequent failure returns
    /// [`RegularizationError::Saturated`]; no fallback factorization is done.
    pub fn retry(
        &mut self,
        policy: RegularizationPolicy,
    ) -> Result<RegularizationParameters, RegularizationError> {
        if self.retries >= policy.max_retries {
            return Err(RegularizationError::RetryLimit);
        }
        let next = RegularizationParameters {
            primal: (self.current.primal * policy.growth_factor).min(policy.maximum.primal),
            constraint: (self.current.constraint * policy.growth_factor)
                .min(policy.maximum.constraint),
        };
        self.retries += 1;
        if next == self.current {
            return Err(RegularizationError::Saturated);
        }
        self.current = next;
        Ok(next)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parameters(primal: f32, constraint: f32) -> RegularizationParameters {
        RegularizationParameters { primal, constraint }
    }

    fn policy() -> RegularizationPolicy {
        RegularizationPolicy::new(
            parameters(1.0e-6, 2.0e-6),
            10.0,
            parameters(1.0e-3, 2.0e-3),
            8,
        )
        .unwrap()
    }

    #[test]
    fn retries_follow_geometric_sequence() {
        let p = policy();
        let mut state = p.start();
        assert_eq!(state.parameters(), p.initial());
        assert_eq!(state.retry(p).unwrap(), parameters(1.0e-5, 2.0e-5));
        assert_eq!(state.retry(p).unwrap(), parameters(1.0e-4, 2.0e-4));
    }

    #[test]
    fn retry_saturates_at_bound() {
        let p = RegularizationPolicy::new(parameters(1.0, 1.0), 10.0, parameters(15.0, 12.0), 4)
            .unwrap();
        let mut state = p.start();
        assert_eq!(state.retry(p).unwrap(), parameters(10.0, 10.0));
        assert_eq!(state.retry(p).unwrap(), parameters(15.0, 12.0));
        assert_eq!(state.retry(p), Err(RegularizationError::Saturated));
    }

    #[test]
    fn retry_limit_is_failure_result() {
        let p = RegularizationPolicy::new(parameters(1.0, 1.0), 2.0, parameters(100.0, 100.0), 1)
            .unwrap();
        let mut state = p.start();
        assert!(state.retry(p).is_ok());
        assert_eq!(state.retry(p), Err(RegularizationError::RetryLimit));
    }
}
