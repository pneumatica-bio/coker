//! Scalar math backend for runtime nonlinear operations.
//!
//! Replace these re-exports behind target-specific `cfg` branches when a
//! platform supplies a different math implementation.

pub(crate) use libm::{
    acosf, asinf, atan2f, atanf, cosf, expf, fabsf, logf, powf, sinf, sqrtf, tanf,
};
