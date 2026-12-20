use super::*;
use crate::RuntimeError;

#[cfg(feature = "test-support")]
mod test_support {
    use std::cell::RefCell;
    struct Comparison {
        primal: std::vec::Vec<f32>,
        dual: std::vec::Vec<f32>,
        observation: Option<(bool, bool, bool)>,
    }
    thread_local! {
        static EXPECTED: RefCell<Option<Comparison>> = const { RefCell::new(None) };
    }
    struct ComparisonGuard(Option<Comparison>);
    impl Drop for ComparisonGuard {
        fn drop(&mut self) {
            EXPECTED.with(|slot| *slot.borrow_mut() = self.0.take());
        }
    }
    pub(super) fn with_expected<T>(
        p: &[f32],
        d: &[f32],
        f: impl FnOnce() -> T,
    ) -> (T, (bool, bool, bool)) {
        let expected = Comparison {
            primal: p.to_vec(),
            dual: d.to_vec(),
            observation: None,
        };
        let guard = ComparisonGuard(EXPECTED.with(|slot| slot.replace(Some(expected))));
        let r = f();
        let o = EXPECTED
            .with(|slot| {
                slot.borrow()
                    .as_ref()
                    .and_then(|expected| expected.observation)
            })
            .unwrap_or((false, false, false));
        drop(guard);
        (r, o)
    }
    pub(super) fn observe(
        layer_address: usize,
        p: &[f32],
        equality_dual: &[f32],
        inequality_dual: &[f32],
        w: bool,
    ) {
        EXPECTED.with(|slot| {
            if let Some(expected) = slot.borrow_mut().as_mut() {
                let dual_matches = expected
                    .dual
                    .iter()
                    .eq(equality_dual.iter().chain(inequality_dual.iter()));
                expected.observation = Some((expected.primal.as_slice() == p, dual_matches, w));
            }
        });
        crate::test_support::observe_embedded_qp_entry(
            layer_address,
            p,
            equality_dual,
            inequality_dual,
            w,
        );
    }
}
#[cfg(feature = "test-support")]
pub(crate) fn with_expected_warm_start<T>(
    p: &[f32],
    d: &[f32],
    f: impl FnOnce() -> T,
) -> (T, (bool, bool, bool)) {
    test_support::with_expected(p, d, f)
}

/// Detached POD identity/warm record: addresses are checked integer identities,
/// never stored Rust references, solver enums or lifetime-bearing solver state.
pub(crate) type DirectQpState = coker_bytecode::QpStateStorage;
#[derive(Default)]
pub(crate) struct QpExecutionTiming {
    pub numeric_update: u64,
    pub solve: u64,
}
pub(crate) fn direct_state_layout() -> (usize, usize) {
    (
        core::mem::size_of::<DirectQpState>(),
        core::mem::align_of::<DirectQpState>(),
    )
}
/// Initializes identity metadata after the caller has cleared the full workspace.
///
/// The caller must provide valid, disjoint state and already-zeroed arena regions
/// matching the admitted layer. Numeric initialization is owned by
/// `initialize_workspace`, which clears both ordinary and solver storage once.
pub(crate) unsafe fn initialize_direct_layer_state(
    layer: &coker_bytecode::ArchivedQpLayer,
    state: *mut DirectQpState,
    arena: *mut u8,
    bytes: usize,
) -> Result<(), RuntimeError> {
    if state.is_null()
        || arena.is_null()
        || !(arena as usize).is_multiple_of(core::mem::align_of::<f32>())
    {
        return Err(RuntimeError::EmbeddedQpWorkspaceInvalid);
    }
    state.write(DirectQpState {
        magic: u32::from_be_bytes(*b"QPST"),
        warm_initialized: 0,
        layer_addr: layer as *const _ as usize,
        arena_addr: arena as usize,
        arena_bytes: bytes,
    });
    Ok(())
}

mod autodiff;
mod execute;
#[cfg(feature = "autodiff")]
pub(crate) use autodiff::{
    execute_direct_layer_jvp, execute_direct_layer_vjp, DirectLayerJvpContext,
    DirectLayerVjpContext,
};
pub(crate) use execute::execute_direct_layer_state;
#[cfg(test)]
mod tests;
