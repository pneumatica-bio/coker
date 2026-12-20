use super::execute::normalize_inequality_rows;
use crate::{InstanceState, RuntimeError};
use coker_bytecode::{
    BytecodeModule, CompiledArtifact, EmbeddedCscPattern, EmbeddedQpSettings, InputSpec, Layer,
    LdlSymbolicL, OutputSpec, Program, QpCanonicalUpdate, QpCanonicalUpdates, QpCoefficients,
    QpLayer, QpLdlPlan, QpSolverPlan, QpStateStorage, QpWorkspaceRegion, WorkspaceRequirements,
};
use core::mem::size_of;
use rkyv::util::AlignedVec;

#[test]
fn normalization_rebases_slack_and_both_inequality_multiplier_vectors() {
    let mut g = [-1.0, 1.0, 2.0];
    let mut h = [-4.0, 2.0];
    let mut scales = [0.5, 0.25];
    let mut slack = [4.0, 9.0];
    let mut z = [6.0, 15.0];
    let mut y = [7.0, 12.0, 30.0];
    normalize_inequality_rows(
        &mut g,
        &mut h,
        &[0, 2, 3],
        &[0, 1, 1],
        &mut scales,
        Some((&mut slack, &mut z, &mut y[1..])),
    )
    .unwrap();
    assert_eq!(g, [-0.25, 0.5, 1.0]);
    assert_eq!(h, [-1.0, 1.0]);
    assert_eq!(scales, [0.25, 0.5]);
    assert_eq!(slack, [2.0, 18.0]);
    assert_eq!(z, [12.0, 7.5]);
    assert_eq!(y, [7.0, 24.0, 15.0]);
}

#[test]
fn normalization_rejects_bad_retained_scales_before_mutating_any_row() {
    for bad in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut g = [-1.0, 1.0];
        let mut h = [-4.0, 2.0];
        let mut scales = [0.5, bad];
        let mut slack = [4.0, 9.0];
        let mut z = [6.0, 15.0];
        let mut y = [12.0, 30.0];
        let result = normalize_inequality_rows(
            &mut g,
            &mut h,
            &[0, 2],
            &[0, 1],
            &mut scales,
            Some((&mut slack, &mut z, &mut y)),
        );
        assert!(matches!(
            result,
            Err(RuntimeError::EmbeddedQpWorkspaceInvalid)
        ));
        assert_eq!(g, [-1.0, 1.0]);
        assert_eq!(h, [-4.0, 2.0]);
        assert_eq!(slack, [4.0, 9.0]);
        assert_eq!(z, [6.0, 15.0]);
        assert_eq!(y, [12.0, 30.0]);
    }
}

#[test]
fn cold_normalization_replaces_uninitialized_scales_without_consuming_them() {
    let mut g = [-1.0, 1.0];
    let mut h = [-4.0, 2.0];
    let mut scales = [f32::NAN, 0.0];
    normalize_inequality_rows(&mut g, &mut h, &[0, 2], &[0, 1], &mut scales, None).unwrap();
    assert_eq!(g, [-0.25, 0.5]);
    assert_eq!(h, [-1.0, 1.0]);
    assert_eq!(scales, [0.25, 0.5]);
}

/// Real admitted bytecode for `min x² - 2 target x`, `lower <= x <= upper`.
/// Source streams use byte offsets in the ordinary input frame, not arena slots.
fn bounded_qp_artifact(warm_start: bool) -> CompiledArtifact {
    let p_pattern = EmbeddedCscPattern {
        nrows: 1,
        ncols: 1,
        nnz: 1,
        indptr: vec![0, 1],
        indices: vec![0],
    };
    let e_pattern = EmbeddedCscPattern {
        nrows: 0,
        ncols: 1,
        nnz: 0,
        indptr: vec![0, 0],
        indices: vec![],
    };
    let g_pattern = EmbeddedCscPattern {
        nrows: 2,
        ncols: 1,
        nnz: 2,
        indptr: vec![0, 2],
        indices: vec![0, 1],
    };
    let kkt_pattern = EmbeddedCscPattern {
        nrows: 3,
        ncols: 3,
        nnz: 5,
        indptr: vec![0, 1, 3, 5],
        indices: vec![0, 0, 1, 0, 2],
    };
    let settings = EmbeddedQpSettings {
        warm_start,
        ..EmbeddedQpSettings::default()
    };
    let mut cursor = 0;
    let mut reserve = |count: u32| {
        let offset = cursor;
        cursor += count * 4;
        offset
    };
    macro_rules! plan {
        ($(($offset:ident, $len:ident, $count:expr)),* $(,)?) => {
            QpSolverPlan {
                abi_version: QpSolverPlan::ABI_VERSION,
                profile: QpSolverPlan::PROFILE,
                version: QpSolverPlan::VERSION,
                parameters: settings.clone(),
                total_bytes: 0,
                workspace_alignment: 4,
                $($offset: reserve($count), $len: $count * 4,)*
                retained: None,
                equality_count: 0,
                inequality_count: 2,
                amd_permutation: vec![0, 1, 2],
                amd_inverse: vec![0, 1, 2],
                ldl_plan: QpLdlPlan {
                    p_pattern: p_pattern.clone(),
                    e_pattern: e_pattern.clone(),
                    g_pattern: g_pattern.clone(),
                    kkt_pattern: kkt_pattern.clone(),
                    p_to_kkt: vec![0],
                    e_to_kkt: vec![],
                    g_to_kkt: vec![1, 3],
                    rho_to_kkt: vec![2, 4],
                    ordered_kkt_pattern: kkt_pattern,
                    ordered_kkt_source_slots: vec![0, 1, 2, 3, 4],
                    symbolic_l: LdlSymbolicL {
                        l_pattern: EmbeddedCscPattern {
                            nrows: 3, ncols: 3, nnz: 3,
                            indptr: vec![0, 2, 3, 3], indices: vec![1, 2, 2],
                        },
                        etree: vec![1, 2, u32::MAX],
                    },
                },
            }
        };
    }
    let mut plan = plan!(
        (p_values_offset, p_values_len, 1),
        (e_values_offset, e_values_len, 0),
        (g_values_offset, g_values_len, 2),
        (linear_offset, linear_len, 1),
        (equality_rhs_offset, equality_rhs_len, 0),
        (inequality_rhs_offset, inequality_rhs_len, 2),
        (equality_scratch_offset, equality_scratch_len, 0),
        (inequality_scratch_offset, inequality_scratch_len, 2),
        (primal_offset, primal_len, 1),
        (dual_offset, dual_len, 2),
        (kkt_values_offset, kkt_values_len, 5),
        (rhs_offset, rhs_len, 3),
        (ldl_scratch_offset, ldl_scratch_len, 3),
        (ldl_d_offset, ldl_d_len, 3),
        (ldl_work_offset, ldl_work_len, 3),
        (ldl_pattern_offset, ldl_pattern_len, 3),
        (ldl_flag_offset, ldl_flag_len, 3),
        (ldl_column_counts_offset, ldl_column_counts_len, 3),
        (ldl_row_indices_offset, ldl_row_indices_len, 3),
        (ldl_values_offset, ldl_values_len, 3),
        (x_offset, x_len, 1),
        (y_offset, y_len, 2),
        (z_offset, z_len, 2),
        (s_offset, s_len, 2),
        (dz_offset, dz_len, 2),
        (ds_offset, ds_len, 2),
        (corrector_offset, corrector_len, 2),
        (dy_offset, dy_len, 0),
        (predictor_offset, predictor_len, 3),
        (primal_residual_offset, primal_residual_len, 2),
        (dual_residual_offset, dual_residual_len, 1),
    );
    plan.total_bytes = cursor;
    let update = |source_workspace_offset, destination, scale, sign| QpCanonicalUpdate {
        source_workspace_offset,
        source_start: 0,
        destinations: vec![destination],
        scale,
        sign,
        accumulate: false,
    };
    let mut layer = QpLayer::new(
        1,
        2,
        p_pattern,
        e_pattern,
        g_pattern,
        settings,
        plan,
        QpCoefficients {
            p: vec![2.0],
            q: vec![0.0],
            e: vec![],
            g: vec![-1.0, 1.0],
            d: vec![],
            h: vec![0.0, 0.0],
            r: 0.0,
            mutable: vec![],
            updates: QpCanonicalUpdates {
                p: vec![],
                e: vec![],
                g: vec![],
                q: vec![update(0, 0, 2.0, -1)],
                d: vec![],
                h: vec![update(4, 0, 1.0, -1), update(8, 1, 1.0, 1)],
                r: vec![],
            },
        },
        QpWorkspaceRegion {
            byte_offset: 0,
            byte_len: 12,
        },
        QpWorkspaceRegion {
            byte_offset: 16,
            byte_len: 8,
        },
        QpWorkspaceRegion {
            byte_offset: 32,
            byte_len: QpStateStorage::required_byte_len(2).unwrap() + 16,
        },
        QpWorkspaceRegion {
            byte_offset: 128,
            byte_len: cursor,
        },
    );
    layer.output_frame_offset = 4;
    CompiledArtifact::finalize(BytecodeModule::new(
        WorkspaceRequirements {
            byte_len: 4096,
            alignment: 16,
        },
        vec![Program::new(
            6,
            vec![InputSpec {
                workspace_offset: 0,
                length: 3,
            }],
            vec![OutputSpec {
                workspace_offset: 4,
                length: 2,
            }],
            vec![Layer::Qp(layer)],
        )],
    ))
    .unwrap()
}

fn workspace(artifact: &CompiledArtifact) -> AlignedVec<16> {
    let bytes = artifact.validated().workspace_requirements().byte_len as usize;
    let mut workspace = AlignedVec::with_capacity(bytes);
    workspace.resize(bytes, 0);
    workspace
}

fn scales<'a>(workspace: &'a mut [u8], layer: &coker_bytecode::ArchivedQpLayer) -> &'a mut [f32] {
    unsafe {
        super::execute::f32_region(
            workspace
                .as_mut_ptr()
                .add(layer.state_region.byte_offset.to_native() as usize),
            layer.state_region.byte_len.to_native() as usize,
            size_of::<QpStateStorage>() as u32,
            layer.solver_plan.inequality_count.to_native() * 4,
        )
        .unwrap()
    }
}

fn header<'a>(workspace: &'a [u8], layer: &coker_bytecode::ArchivedQpLayer) -> &'a QpStateStorage {
    unsafe {
        &*workspace
            .as_ptr()
            .add(layer.state_region.byte_offset.to_native() as usize)
            .cast()
    }
}

#[test]
fn bad_warm_scale_is_a_workspace_error_and_reset_clears_the_complete_state_tail() {
    let artifact = bounded_qp_artifact(true);
    for bad in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let validated = artifact.validated();
        let layer = validated.inspection().qps().next().unwrap().layer;
        let mut workspace = workspace(&artifact);
        let mut instance = InstanceState::bind(validated, workspace.as_mut_slice()).unwrap();
        let mut output = [0.0; 2];
        {
            let mut module =
                unsafe { instance.reborrow(validated, workspace.as_mut_slice()) }.unwrap();
            module.execute(&[-2.0, -1.0, 2.0], &mut output).unwrap();
        }
        assert_eq!(header(&workspace, layer).warm_initialized, 1);
        assert_eq!(scales(&mut workspace, layer), [1.0, 0.5]);
        scales(&mut workspace, layer)[1] = bad;
        let padding_start = layer.state_region.byte_offset.to_native() as usize
            + QpStateStorage::required_byte_len(2).unwrap() as usize;
        let padding_end = layer.state_region.byte_offset.to_native() as usize
            + layer.state_region.byte_len.to_native() as usize;
        workspace[padding_start..padding_end].fill(0xa5);
        // Exercise the raw-state entry's corruption check directly. A host must
        // reset externally changed workspace before resuming its instance.
        let state = unsafe {
            workspace
                .as_mut_ptr()
                .add(layer.state_region.byte_offset.to_native() as usize)
                .cast()
        };
        let arena_start = layer.solver_region.byte_offset.to_native() as usize;
        let arena_end = arena_start + layer.solver_region.byte_len.to_native() as usize;
        let source = [-2.0_f32, -1.0, 2.0];
        let result = unsafe {
            super::execute_direct_layer_state(
                layer,
                state,
                &source[..],
                0,
                &mut workspace[arena_start..arena_end],
                &mut output[..],
                None,
            )
        };
        assert!(matches!(
            result,
            Err(RuntimeError::EmbeddedQpWorkspaceInvalid)
        ));
        assert_eq!(header(&workspace, layer).warm_initialized, 0);
        {
            let mut module =
                unsafe { instance.reborrow(validated, workspace.as_mut_slice()) }.unwrap();
            module.reset().unwrap();
        }
        assert_eq!(header(&workspace, layer).warm_initialized, 0);
        let tail_start =
            layer.state_region.byte_offset.to_native() as usize + size_of::<QpStateStorage>();
        let state_end = layer.state_region.byte_offset.to_native() as usize
            + layer.state_region.byte_len.to_native() as usize;
        assert!(workspace[tail_start..state_end]
            .iter()
            .all(|byte| *byte == 0));
        {
            let mut module =
                unsafe { instance.reborrow(validated, workspace.as_mut_slice()) }.unwrap();
            module.execute(&[-2.0, -1.0, 2.0], &mut output).unwrap();
        }
        assert_eq!(header(&workspace, layer).warm_initialized, 1);
        assert_eq!(scales(&mut workspace, layer), [1.0, 0.5]);
        assert!((output[1] + 1.0).abs() < 5e-4);
    }
}

#[cfg(feature = "test-support")]
#[test]
fn rebased_real_warm_entry_survives_instance_reborrow_and_disabled_warm_stays_cold() {
    for warm_start in [true, false] {
        let artifact = bounded_qp_artifact(warm_start);
        let validated = artifact.validated();
        let layer = validated.inspection().qps().next().unwrap().layer;
        let mut workspace = workspace(&artifact);
        let mut instance = InstanceState::bind(validated, workspace.as_mut_slice()).unwrap();
        let mut output = [0.0; 2];
        let retained = {
            let mut module =
                unsafe { instance.reborrow(validated, workspace.as_mut_slice()) }.unwrap();
            module.execute(&[-2.0, -1.0, 2.0], &mut output).unwrap();
            module.test_support_qp_warm_state(0, 0).unwrap()
        };
        assert_eq!(
            header(&workspace, layer).warm_initialized,
            u32::from(warm_start)
        );
        let address = layer as *const _ as usize;
        let (result, entry) = crate::test_support::with_embedded_qp_entry(address, || {
            let mut module =
                unsafe { instance.reborrow(validated, workspace.as_mut_slice()) }.unwrap();
            module.execute(&[5.0, -2.0, 4.0], &mut output)
        });
        result.unwrap();
        let entry = entry.unwrap();
        assert_eq!(entry.warm_initialized, warm_start);
        if warm_start {
            assert_eq!(entry.primal, retained.0);
            for (actual, previous) in entry.dual.iter().zip(&retained.1) {
                assert_eq!(*actual, *previous * 2.0);
            }
        } else {
            assert_eq!(entry.primal, [0.0]);
            assert_eq!(entry.dual, [1.0, 1.0]);
        }
        assert_eq!(scales(&mut workspace, layer), [0.5, 0.25]);
        assert!((output[1] - 4.0).abs() < 5e-4);
    }
}
