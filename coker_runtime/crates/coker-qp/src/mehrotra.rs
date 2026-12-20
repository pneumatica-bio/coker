//! Allocation-free Mehrotra predictor/corrector algebra.
//!
//! The routines in this module deliberately operate on caller-owned slices. They
//! contain the vector equations used by QP, but do not know anything about a
//! matrix representation or a solver workspace.

/// Computes the largest fraction of a step that keeps positive entries
/// strictly inside the boundary.
///
/// For every `direction[i] < 0`, this returns at most
/// `safety * values[i] / -direction[i]`; nonnegative directions do not limit
/// the step. `safety` is normally QP's `0.995` (or another value in `(0, 1]`).
/// Empty slices and steps with no negative component return `1.0`.
///
/// The caller must provide equally sized slices and positive `values` for the
/// entries participating in the barrier.
pub fn fraction_to_boundary(values: &[f32], direction: &[f32], safety: f32) -> f32 {
    assert_eq!(values.len(), direction.len());
    let mut alpha = 1.0_f32;
    for (&value, &step) in values.iter().zip(direction.iter()) {
        if step < 0.0 && value > 0.0 {
            alpha = alpha.min(safety * value / -step);
        }
    }
    alpha.clamp(0.0, 1.0)
}

/// Computes separate affine fractions for primal slacks and dual variables.
///
/// This is equation (8): the primal fraction uses `(s, Δs_aff)` and the dual
/// fraction uses `(z, Δz_aff)`. Keeping the fractions separate is important for
/// QP's independently damped primal and dual updates.
pub fn affine_fraction_to_boundary(
    slack: &[f32],
    affine_slack: &[f32],
    dual: &[f32],
    affine_dual: &[f32],
    safety: f32,
) -> (f32, f32) {
    (
        fraction_to_boundary(slack, affine_slack, safety),
        fraction_to_boundary(dual, affine_dual, safety),
    )
}

/// Calculates the cubic Mehrotra centering parameter from an affine step.
///
/// This is equation (9):
/// `σ = (μ_aff / μ)^3`, where `μ_aff` is the mean complementarity after
/// applying the affine fractions. The result is clamped to `[0, 1]` so a
/// numerically noisy affine estimate cannot request extrapolating centering.
pub fn cubic_centering_parameter(
    slack: &[f32],
    dual: &[f32],
    affine_slack: &[f32],
    affine_dual: &[f32],
    alpha_primal: f32,
    alpha_dual: f32,
    mu: f32,
) -> f32 {
    assert_eq!(slack.len(), dual.len());
    assert_eq!(slack.len(), affine_slack.len());
    assert_eq!(slack.len(), affine_dual.len());
    if slack.is_empty() || !mu.is_finite() || mu <= 0.0 {
        return 0.0;
    }
    let mut affine_gap = 0.0_f32;
    for i in 0..slack.len() {
        affine_gap +=
            (slack[i] + alpha_primal * affine_slack[i]) * (dual[i] + alpha_dual * affine_dual[i]);
    }
    let mu_aff = affine_gap / slack.len() as f32;
    if !mu_aff.is_finite() {
        return 0.0;
    }
    let ratio = mu_aff / mu;
    (ratio * ratio * ratio).clamp(0.0, 1.0)
}

/// Forms the corrector complementarity residual.
///
/// This is equation (10), with the sign convention used by Newton systems:
/// `r_c = σ μ 1 - S z - Δs_aff ∘ Δz_aff`. `out` is overwritten and may not
/// alias any input slice.
pub fn corrector_complementarity_residual(
    slack: &[f32],
    dual: &[f32],
    affine_slack: &[f32],
    affine_dual: &[f32],
    sigma: f32,
    mu: f32,
    out: &mut [f32],
) {
    assert_eq!(slack.len(), dual.len());
    assert_eq!(slack.len(), affine_slack.len());
    assert_eq!(slack.len(), affine_dual.len());
    assert_eq!(slack.len(), out.len());
    for i in 0..out.len() {
        out[i] = sigma * mu - slack[i] * dual[i] - affine_slack[i] * affine_dual[i];
    }
}

/// Reconstructs the slack direction after solving the reduced Newton system.
///
/// This is the elimination identity in Remark 1,
/// `Δs = Z⁻¹(r_s - S Δz)`. `residual` is the complementarity right-hand side
/// for the current Newton solve (the quantity called `r_s` in the paper).
/// Every dual entry must be nonzero, as required by the interior-point
/// iterate.
pub fn reconstruct_slack(
    slack: &[f32],
    dual: &[f32],
    residual: &[f32],
    dual_direction: &[f32],
    slack_direction: &mut [f32],
) {
    assert_eq!(slack.len(), dual.len());
    assert_eq!(slack.len(), residual.len());
    assert_eq!(slack.len(), dual_direction.len());
    assert_eq!(slack.len(), slack_direction.len());
    for i in 0..slack_direction.len() {
        slack_direction[i] = (residual[i] - slack[i] * dual_direction[i]) / dual[i];
    }
}

/// Reconstructs positive slacks from constraint activity and its active bound.
///
/// `sign` is `+1` for a lower bound and `-1` for an upper bound. Equality or
/// unbounded rows should be excluded by the caller. No allocation is made.
pub fn reconstruct_slack_from_activity(
    activity: &[f32],
    bound: &[f32],
    sign: &[f32],
    slack: &mut [f32],
) {
    assert_eq!(activity.len(), bound.len());
    assert_eq!(activity.len(), sign.len());
    assert_eq!(activity.len(), slack.len());
    for i in 0..slack.len() {
        slack[i] = sign[i] * (activity[i] - bound[i]);
    }
}

/// Applies a damped primal update `x ← x + α Δx` in place.
pub fn update_primal(primal: &mut [f32], direction: &[f32], alpha: f32) {
    assert_eq!(primal.len(), direction.len());
    for (value, &step) in primal.iter_mut().zip(direction.iter()) {
        *value += alpha * step;
    }
}

/// Applies a damped dual update `y ← y + α Δy` in place.
pub fn update_dual(dual: &mut [f32], direction: &[f32], alpha: f32) {
    assert_eq!(dual.len(), direction.len());
    for (value, &step) in dual.iter_mut().zip(direction.iter()) {
        *value += alpha * step;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numerical_test_support::assert_close;

    #[test]
    fn hand_computed_affine_fractions_are_separate() {
        let (ap, ad) = affine_fraction_to_boundary(
            &[2.0, 1.0],
            &[-4.0, 2.0],
            &[3.0, 2.0],
            &[-6.0, 1.0],
            0.995,
        );
        assert_close(ap, 0.4975, 1e-6);
        assert_close(ad, 0.4975, 1e-6);
    }

    #[test]
    fn hand_computed_cubic_centering() {
        let sigma = cubic_centering_parameter(
            &[2.0, 1.0],
            &[3.0, 2.0],
            &[-4.0, 2.0],
            &[-6.0, 1.0],
            0.5,
            0.5,
            5.0,
        );
        let mu_aff: f32 = ((2.0 - 2.0) * (3.0 - 3.0) + (1.0 + 1.0) * (2.0 + 0.5)) / 2.0;
        let ratio = mu_aff / 5.0;
        let expected = ratio * ratio * ratio;
        assert_close(sigma, expected, 1e-6);
    }

    #[test]
    fn hand_computed_corrector_and_reconstruction() {
        let mut rc = [0.0; 2];
        corrector_complementarity_residual(
            &[2.0, 1.0],
            &[3.0, 2.0],
            &[-1.0, 0.5],
            &[-2.0, 1.0],
            0.2,
            2.5,
            &mut rc,
        );
        assert_eq!(rc, [-7.5, -2.0]);

        let mut ds = [0.0; 2];
        reconstruct_slack(
            &[2.0, 1.0],
            &[4.0, 2.0],
            &[-2.0, 3.0],
            &[1.0, -2.0],
            &mut ds,
        );
        assert_eq!(ds, [-1.0, 2.5]);
        let mut s = [0.0; 2];
        reconstruct_slack_from_activity(&[4.0, 3.0], &[1.0, 5.0], &[1.0, -1.0], &mut s);
        assert_eq!(s, [3.0, 2.0]);
    }

    #[test]
    fn primal_and_dual_updates_do_not_share_state() {
        let mut x = [1.0, 2.0];
        let mut y = [3.0, 4.0];
        update_primal(&mut x, &[2.0, -2.0], 0.25);
        update_dual(&mut y, &[-4.0, 2.0], 0.5);
        assert_eq!(x, [1.5, 1.5]);
        assert_eq!(y, [1.0, 5.0]);
    }
}
