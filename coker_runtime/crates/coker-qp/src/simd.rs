//! Allocation-free contiguous `f32` vector kernels.
//!
//! The functions in this module intentionally take slices rather than owning
//! vectors.  A length mismatch is reported before any output is modified.
//! Arithmetic follows IEEE-754 (in particular, elementwise division does not
//! treat a zero denominator as an error).

#![allow(dead_code)]

/// Shape errors for operations involving more than one vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VectorError {
    /// The participating slices do not have identical lengths.
    LengthMismatch,
    /// The requested fraction is not finite or is outside `[0, 1]`.
    InvalidFraction,
}

pub(crate) type Result<T, E = VectorError> = core::result::Result<T, E>;

#[inline]
pub(crate) fn fill(dst: &mut [f32], value: f32) {
    for x in dst {
        *x = value;
    }
}

#[inline]
pub(crate) fn copy(dst: &mut [f32], src: &[f32]) -> Result<()> {
    if dst.len() != src.len() {
        return Err(VectorError::LengthMismatch);
    }
    dst.copy_from_slice(src);
    Ok(())
}

/// Computes `y += alpha * x`.
#[inline]
pub(crate) fn axpy(y: &mut [f32], alpha: f32, x: &[f32]) -> Result<()> {
    if y.len() != x.len() {
        return Err(VectorError::LengthMismatch);
    }
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += alpha * *xi;
    }
    Ok(())
}

#[inline]
pub(crate) fn elementwise_product(dst: &mut [f32], a: &[f32], b: &[f32]) -> Result<()> {
    if dst.len() != a.len() || dst.len() != b.len() {
        return Err(VectorError::LengthMismatch);
    }
    for ((d, av), bv) in dst.iter_mut().zip(a).zip(b) {
        *d = *av * *bv;
    }
    Ok(())
}

/// Computes `dst[i] = a[i] / b[i]`; zero denominators retain IEEE semantics.
#[inline]
pub(crate) fn elementwise_ratio(dst: &mut [f32], a: &[f32], b: &[f32]) -> Result<()> {
    if dst.len() != a.len() || dst.len() != b.len() {
        return Err(VectorError::LengthMismatch);
    }
    for ((d, av), bv) in dst.iter_mut().zip(a).zip(b) {
        *d = *av / *bv;
    }
    Ok(())
}

#[inline]
pub(crate) fn dot(a: &[f32], b: &[f32]) -> Result<f32> {
    if a.len() != b.len() {
        return Err(VectorError::LengthMismatch);
    }
    let mut sum = 0.0;
    for (av, bv) in a.iter().zip(b) {
        sum += *av * *bv;
    }
    Ok(sum)
}

#[inline]
pub(crate) fn norm_inf(x: &[f32]) -> f32 {
    let mut result = 0.0;
    for value in x {
        let magnitude = value.abs();
        if magnitude > result || magnitude.is_nan() {
            result = magnitude;
        }
    }
    result
}

/// Returns the largest step `alpha` (at most `fraction`) that stays within
/// `lower <= x + alpha * direction <= upper`.
///
/// Infinite bounds are supported. A zero direction imposes no restriction.
/// NaN input propagates to the returned value, as does ordinary `f32`
/// arithmetic; callers that require a usable step should check `all_finite`.
#[inline]
pub(crate) fn fraction_to_boundary(
    x: &[f32],
    direction: &[f32],
    lower: &[f32],
    upper: &[f32],
    fraction: f32,
) -> Result<f32> {
    if x.len() != direction.len() || x.len() != lower.len() || x.len() != upper.len() {
        return Err(VectorError::LengthMismatch);
    }
    if !fraction.is_finite() || !(0.0..=1.0).contains(&fraction) {
        return Err(VectorError::InvalidFraction);
    }

    let mut max_step = f32::INFINITY;
    for (((xi, di), lo), hi) in x.iter().zip(direction).zip(lower).zip(upper) {
        let step = if *di > 0.0 {
            (*hi - *xi) / *di
        } else if *di < 0.0 {
            (*lo - *xi) / *di
        } else {
            f32::INFINITY
        };
        if step < max_step {
            max_step = step;
        }
    }
    let result = max_step.min(1.0) * fraction;
    if result < 0.0 {
        Ok(0.0)
    } else {
        Ok(result)
    }
}

#[inline]
pub(crate) fn all_finite(x: &[f32]) -> bool {
    x.iter().all(|value| value.is_finite())
}

/// Computes `dst[i] = diagonal[i] * src[i]`. The implementation also works
/// when buffers alias (callers must uphold Rust's slice borrowing rules).
#[inline]
pub(crate) fn diagonal_scale(dst: &mut [f32], src: &[f32], diagonal: &[f32]) -> Result<()> {
    if dst.len() != src.len() || dst.len() != diagonal.len() {
        return Err(VectorError::LengthMismatch);
    }
    for ((d, s), scale) in dst.iter_mut().zip(src).zip(diagonal) {
        *d = *s * *scale;
    }
    Ok(())
}

/// Backend boundary for replacing the scalar kernels with a packed backend.
/// Implementations must preserve slice lengths, aliasing rules, and IEEE
/// arithmetic of the free functions above; no method may allocate.
pub(crate) trait Backend {
    fn fill(dst: &mut [f32], value: f32);
    fn copy(dst: &mut [f32], src: &[f32]) -> Result<()>;
    fn axpy(y: &mut [f32], alpha: f32, x: &[f32]) -> Result<()>;
    fn elementwise_product(dst: &mut [f32], a: &[f32], b: &[f32]) -> Result<()>;
    fn elementwise_ratio(dst: &mut [f32], a: &[f32], b: &[f32]) -> Result<()>;
    fn dot(a: &[f32], b: &[f32]) -> Result<f32>;
    fn norm_inf(x: &[f32]) -> f32;
    fn fraction_to_boundary(
        x: &[f32],
        direction: &[f32],
        lower: &[f32],
        upper: &[f32],
        fraction: f32,
    ) -> Result<f32>;
    fn all_finite(x: &[f32]) -> bool;
    fn diagonal_scale(dst: &mut [f32], src: &[f32], diagonal: &[f32]) -> Result<()>;
}

pub(crate) struct ScalarBackend;

impl Backend for ScalarBackend {
    #[inline]
    fn fill(dst: &mut [f32], value: f32) {
        fill(dst, value)
    }
    #[inline]
    fn copy(dst: &mut [f32], src: &[f32]) -> Result<()> {
        copy(dst, src)
    }
    #[inline]
    fn axpy(y: &mut [f32], alpha: f32, x: &[f32]) -> Result<()> {
        axpy(y, alpha, x)
    }
    #[inline]
    fn elementwise_product(dst: &mut [f32], a: &[f32], b: &[f32]) -> Result<()> {
        elementwise_product(dst, a, b)
    }
    #[inline]
    fn elementwise_ratio(dst: &mut [f32], a: &[f32], b: &[f32]) -> Result<()> {
        elementwise_ratio(dst, a, b)
    }
    #[inline]
    fn dot(a: &[f32], b: &[f32]) -> Result<f32> {
        dot(a, b)
    }
    #[inline]
    fn norm_inf(x: &[f32]) -> f32 {
        norm_inf(x)
    }
    #[inline]
    fn fraction_to_boundary(x: &[f32], d: &[f32], l: &[f32], u: &[f32], f: f32) -> Result<f32> {
        fraction_to_boundary(x, d, l, u, f)
    }
    #[inline]
    fn all_finite(x: &[f32]) -> bool {
        all_finite(x)
    }
    #[inline]
    fn diagonal_scale(dst: &mut [f32], src: &[f32], diagonal: &[f32]) -> Result<()> {
        diagonal_scale(dst, src, diagonal)
    }
}
/// Portable backend selected when packed SIMD is not enabled.
#[cfg(not(feature = "packed-simd"))]
pub(crate) type ActiveBackend = ScalarBackend;

/// Feature-gated packed backend boundary.
///
/// This deliberately has no dependency on nightly-only portable SIMD APIs:
/// enabling the feature selects this type, while its operations retain the
/// scalar implementation until a target-specific packed implementation is
/// supplied.  The boundary is therefore safe to enable on stable Rust.
#[cfg(feature = "packed-simd")]
pub(crate) struct PackedSimdBackend;

#[cfg(feature = "packed-simd")]
impl Backend for PackedSimdBackend {
    #[inline]
    fn fill(dst: &mut [f32], value: f32) {
        ScalarBackend::fill(dst, value)
    }
    #[inline]
    fn copy(dst: &mut [f32], src: &[f32]) -> Result<()> {
        ScalarBackend::copy(dst, src)
    }
    #[inline]
    fn axpy(y: &mut [f32], alpha: f32, x: &[f32]) -> Result<()> {
        ScalarBackend::axpy(y, alpha, x)
    }
    #[inline]
    fn elementwise_product(dst: &mut [f32], a: &[f32], b: &[f32]) -> Result<()> {
        ScalarBackend::elementwise_product(dst, a, b)
    }
    #[inline]
    fn elementwise_ratio(dst: &mut [f32], a: &[f32], b: &[f32]) -> Result<()> {
        ScalarBackend::elementwise_ratio(dst, a, b)
    }
    #[inline]
    fn dot(a: &[f32], b: &[f32]) -> Result<f32> {
        ScalarBackend::dot(a, b)
    }
    #[inline]
    fn norm_inf(x: &[f32]) -> f32 {
        ScalarBackend::norm_inf(x)
    }
    #[inline]
    fn fraction_to_boundary(
        x: &[f32],
        direction: &[f32],
        lower: &[f32],
        upper: &[f32],
        fraction: f32,
    ) -> Result<f32> {
        ScalarBackend::fraction_to_boundary(x, direction, lower, upper, fraction)
    }
    #[inline]
    fn all_finite(x: &[f32]) -> bool {
        ScalarBackend::all_finite(x)
    }
    #[inline]
    fn diagonal_scale(dst: &mut [f32], src: &[f32], diagonal: &[f32]) -> Result<()> {
        ScalarBackend::diagonal_scale(dst, src, diagonal)
    }
}

#[cfg(feature = "packed-simd")]
pub(crate) type ActiveBackend = PackedSimdBackend;

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_f32_same(expected: f32, actual: f32) {
        if expected.is_nan() {
            assert!(actual.is_nan());
        } else {
            assert_eq!(expected.to_bits(), actual.to_bits());
        }
    }

    fn assert_slice_same(expected: &[f32], actual: &[f32]) {
        assert_eq!(expected.len(), actual.len());
        for (expected, actual) in expected.iter().zip(actual) {
            assert_f32_same(*expected, *actual);
        }
    }

    #[test]
    fn scalar_backend_conforms_for_every_kernel() {
        let values = [
            f32::NEG_INFINITY,
            -2.5,
            -0.0,
            0.0,
            3.25,
            f32::INFINITY,
            f32::NAN,
        ];
        let other = [2.0, -4.0, 0.5, -0.0, f32::INFINITY, 2.0, 1.0];

        let mut expected_fill = [0.0; 7];
        let mut actual_fill = [0.0; 7];
        fill(&mut expected_fill, f32::NAN);
        ScalarBackend::fill(&mut actual_fill, f32::NAN);
        assert_slice_same(&expected_fill, &actual_fill);
        let mut active_fill = [0.0; 7];
        ActiveBackend::fill(&mut active_fill, f32::NAN);
        assert_slice_same(&expected_fill, &active_fill);

        let mut expected = [0.0; 7];
        let mut actual = [0.0; 7];
        copy(&mut expected, &values).unwrap();
        ScalarBackend::copy(&mut actual, &values).unwrap();
        assert_slice_same(&expected, &actual);

        expected = values;
        actual = values;
        axpy(&mut expected, f32::NAN, &other).unwrap();
        ScalarBackend::axpy(&mut actual, f32::NAN, &other).unwrap();
        assert_slice_same(&expected, &actual);

        expected.fill(0.0);
        actual.fill(0.0);
        elementwise_product(&mut expected, &values, &other).unwrap();
        ScalarBackend::elementwise_product(&mut actual, &values, &other).unwrap();
        assert_slice_same(&expected, &actual);

        expected.fill(0.0);
        actual.fill(0.0);
        elementwise_ratio(&mut expected, &values, &other).unwrap();
        ScalarBackend::elementwise_ratio(&mut actual, &values, &other).unwrap();
        assert_slice_same(&expected, &actual);

        assert_f32_same(
            dot(&values, &other).unwrap(),
            ScalarBackend::dot(&values, &other).unwrap(),
        );
        assert_f32_same(norm_inf(&values), ScalarBackend::norm_inf(&values));
        assert_eq!(all_finite(&values), ScalarBackend::all_finite(&values));

        let lower = [-10.0, -1.0, -f32::INFINITY, -10.0];
        let upper = [10.0, 1.0, f32::INFINITY, 10.0];
        let x = [0.0, 0.5, 4.0, 2.0];
        let direction = [2.0, -1.0, 0.0, f32::NAN];
        for fraction in [0.0, 0.5, 1.0] {
            assert_f32_same(
                fraction_to_boundary(&x, &direction, &lower, &upper, fraction).unwrap(),
                ScalarBackend::fraction_to_boundary(&x, &direction, &lower, &upper, fraction)
                    .unwrap(),
            );
        }
        assert_eq!(
            fraction_to_boundary(&x, &direction, &lower, &upper, f32::NAN),
            ScalarBackend::fraction_to_boundary(&x, &direction, &lower, &upper, f32::NAN)
        );

        let diagonal = [2.0, -1.0, f32::INFINITY, f32::NAN, 0.0, -0.0, 1.0];
        expected.fill(0.0);
        actual.fill(0.0);
        diagonal_scale(&mut expected, &values, &diagonal).unwrap();
        ScalarBackend::diagonal_scale(&mut actual, &values, &diagonal).unwrap();
        assert_slice_same(&expected, &actual);
    }

    #[test]
    fn scalar_backend_rejects_shape_errors_without_writing() {
        let mut expected = [7.0, 8.0];
        let mut actual = expected;
        assert_eq!(
            copy(&mut expected, &[1.0]),
            Err(VectorError::LengthMismatch)
        );
        assert_eq!(
            ScalarBackend::copy(&mut actual, &[1.0]),
            Err(VectorError::LengthMismatch)
        );
        assert_eq!(expected, [7.0, 8.0]);
        assert_eq!(actual, [7.0, 8.0]);
        assert_eq!(
            ScalarBackend::fraction_to_boundary(&[0.0], &[1.0], &[-1.0], &[], 0.5),
            Err(VectorError::LengthMismatch)
        );
    }

    #[cfg(feature = "packed-simd")]
    #[test]
    fn packed_backend_is_a_dispatch_boundary() {
        let mut expected = [0.0; 5];
        let mut actual = [0.0; 5];
        let input = [f32::NEG_INFINITY, -1.0, 0.0, 1.0, f32::INFINITY];
        fill(&mut expected, 2.0);
        PackedSimdBackend::fill(&mut actual, 2.0);
        assert_slice_same(&expected, &actual);
        PackedSimdBackend::axpy(&mut actual, 0.5, &input).unwrap();
        axpy(&mut expected, 0.5, &input).unwrap();
        assert_slice_same(&expected, &actual);
    }
}
