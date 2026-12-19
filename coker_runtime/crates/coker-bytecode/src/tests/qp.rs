use super::*;

fn replace_qp_settings(module: &mut BytecodeModule, settings: EmbeddedQpSettings) {
    let layer = qp_layer_mut(module);
    layer.parameters = settings.clone();
    layer.solver_plan.parameters = settings;
}

fn set_numeric_qp_setting(settings: &mut EmbeddedQpSettings, field: usize, value: f64) {
    match field {
        0 => settings.termination_tolerance = value,
        1 => settings.pmm_delta = value,
        2 => settings.pmm_rho = value,
        3 => settings.pmm_delta_min = value,
        4 => settings.pmm_rho_min = value,
        5 => settings.ldl_pivot_tolerance = value,
        _ => unreachable!(),
    }
}

#[test]
fn embedded_qp_defaults_are_published_by_real_settings_resources() {
    let expected = EmbeddedQpSettings {
        termination_tolerance: 1e-6,
        max_iterations: 4_000,
        pmm_enabled: true,
        pmm_delta: 1e-6,
        pmm_rho: 0.1,
        pmm_delta_min: 1e-6,
        pmm_rho_min: 1e-6,
        ldl_pivot_tolerance: 1e-12,
        warm_start: true,
    };
    let mut module = inspected_qp_module();
    replace_qp_settings(&mut module, EmbeddedQpSettings::default());
    let owned = CompiledArtifact::finalize(module).unwrap();
    let loaded = crate::LoadedArtifact::from_bytes(owned.as_bytes())
        .validate()
        .unwrap();
    for artifact in [&owned, &loaded] {
        assert_eq!(
            artifact
                .validated()
                .inspection()
                .qps()
                .next()
                .unwrap()
                .settings(),
            expected
        );
    }
}

#[test]
fn embedded_qp_settings_accept_positive_f32_boundary_resources() {
    for value in [f64::from(f32::from_bits(1)), f64::from(f32::MAX)] {
        let mut settings = EmbeddedQpSettings::default();
        for field in 0..6 {
            set_numeric_qp_setting(&mut settings, field, value);
        }
        settings.validate().unwrap();
        settings.max_iterations = u32::MAX;
        settings.validate().unwrap();
        let mut standard = inspected_qp_module();
        replace_qp_settings(&mut standard, settings.clone());
        let mut autodiff = inspected_autodiff_qp_module();
        replace_qp_settings(&mut autodiff.module, settings.clone());
        for artifact in [
            CompiledArtifact::finalize(standard).unwrap(),
            CompiledArtifact::finalize_autodiff(autodiff).unwrap(),
        ] {
            let loaded = crate::LoadedArtifact::from_bytes(artifact.as_bytes())
                .validate()
                .unwrap();
            assert_eq!(
                loaded
                    .validated()
                    .inspection()
                    .qps()
                    .next()
                    .unwrap()
                    .settings(),
                settings
            );
        }
    }
}

fn assert_invalid_qp_settings_resources(settings: EmbeddedQpSettings) {
    let mut standard = inspected_qp_module();
    replace_qp_settings(&mut standard, settings.clone());
    let mut autodiff = inspected_autodiff_qp_module();
    replace_qp_settings(&mut autodiff.module, settings);
    for bytes in [
        unchecked_test_archive(&standard, BytecodeProfile::Standard),
        unchecked_test_archive(&autodiff, BytecodeProfile::Autodiff),
    ] {
        assert_semantics(
            ValidatedArtifact::validate(&bytes),
            ArtifactValidationKind::QpPlan,
            Some((Some(0), Some(0))),
            "invalid QP settings",
        );
    }
    for result in [
        encode_module(&standard).map(|_| ()),
        encode_autodiff_module(&autodiff).map(|_| ()),
        CompiledArtifact::finalize(standard).map(|_| ()),
        CompiledArtifact::finalize_autodiff(autodiff).map(|_| ()),
    ] {
        assert_owned_semantics(
            result,
            ArtifactValidationKind::QpPlan,
            Some((Some(0), Some(0))),
            "invalid QP settings",
        );
    }
}

#[test]
fn qp_settings_resources_reject_invalid_scalar_boundaries() {
    for field in 0..6 {
        for value in [
            0.0,
            -1.0,
            f64::MIN_POSITIVE,
            f64::from(f32::from_bits(1)) * 0.25,
            f64::from(f32::MAX) * 2.0,
            f64::MAX,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            let mut settings = EmbeddedQpSettings::default();
            set_numeric_qp_setting(&mut settings, field, value);
            assert!(
                settings.validate().is_err(),
                "field {field} accepted {value}"
            );
            assert_invalid_qp_settings_resources(settings);
        }
    }
    let settings = EmbeddedQpSettings {
        max_iterations: 0,
        ..EmbeddedQpSettings::default()
    };
    assert!(settings.validate().is_err());
    assert_invalid_qp_settings_resources(settings);
    for field in [3, 4] {
        let mut settings = EmbeddedQpSettings::default();
        let initial = if field == 3 {
            settings.pmm_delta
        } else {
            settings.pmm_rho
        };
        set_numeric_qp_setting(&mut settings, field, initial * 2.0);
        assert!(settings.validate().is_err());
        assert_invalid_qp_settings_resources(settings);
    }
}

#[test]
fn qp_state_capacity_includes_row_scales_with_checked_u32_arithmetic() {
    let header_bytes = core::mem::size_of::<QpStateStorage>() as u32;
    assert_eq!(QpStateStorage::required_byte_len(0), Some(header_bytes));
    assert_eq!(QpStateStorage::required_byte_len(1), Some(header_bytes + 4));
    assert_eq!(QpStateStorage::required_byte_len(2), Some(header_bytes + 8));
    let largest_count = (u32::MAX - header_bytes) / 4;
    assert_eq!(
        QpStateStorage::required_byte_len(largest_count),
        Some(header_bytes + largest_count * 4),
    );
    assert_eq!(QpStateStorage::required_byte_len(largest_count + 1), None);
    assert_eq!(QpStateStorage::required_byte_len(u32::MAX), None);
}

fn inspected_qp_module() -> BytecodeModule {
    let diagonal = EmbeddedCscPattern {
        nrows: 1,
        ncols: 1,
        nnz: 1,
        indptr: vec![0, 1],
        indices: vec![0],
    };
    let empty_rows = EmbeddedCscPattern {
        nrows: 0,
        ncols: 1,
        nnz: 0,
        indptr: vec![0, 0],
        indices: vec![],
    };
    let mut cursor = 0u32;
    let mut reserve = |bytes: u32| {
        let offset = cursor;
        cursor += bytes;
        offset
    };
    let settings = EmbeddedQpSettings {
        termination_tolerance: 2e-5,
        max_iterations: 73,
        pmm_enabled: false,
        pmm_delta: 3e-3,
        pmm_rho: 4e-3,
        pmm_delta_min: 5e-6,
        pmm_rho_min: 6e-6,
        ldl_pivot_tolerance: 7e-8,
        warm_start: false,
    };
    let mut plan = QpSolverPlan {
        abi_version: QpSolverPlan::ABI_VERSION,
        profile: QpSolverPlan::PROFILE,
        version: QpSolverPlan::VERSION,
        parameters: settings.clone(),
        total_bytes: 0,
        workspace_alignment: 4,
        p_values_offset: reserve(4),
        p_values_len: 4,
        e_values_offset: reserve(0),
        e_values_len: 0,
        g_values_offset: reserve(0),
        g_values_len: 0,
        linear_offset: reserve(4),
        linear_len: 4,
        equality_rhs_offset: reserve(0),
        equality_rhs_len: 0,
        inequality_rhs_offset: reserve(0),
        inequality_rhs_len: 0,
        retained: None,
        equality_scratch_offset: reserve(0),
        equality_scratch_len: 0,
        inequality_scratch_offset: reserve(0),
        inequality_scratch_len: 0,
        primal_offset: reserve(4),
        primal_len: 4,
        dual_offset: reserve(0),
        dual_len: 0,
        kkt_values_offset: reserve(4),
        kkt_values_len: 4,
        rhs_offset: reserve(4),
        rhs_len: 4,
        ldl_scratch_offset: reserve(4),
        ldl_scratch_len: 4,
        ldl_d_offset: reserve(4),
        ldl_d_len: 4,
        ldl_work_offset: reserve(4),
        ldl_work_len: 4,
        ldl_pattern_offset: reserve(4),
        ldl_pattern_len: 4,
        ldl_flag_offset: reserve(4),
        ldl_flag_len: 4,
        ldl_column_counts_offset: reserve(4),
        ldl_column_counts_len: 4,
        ldl_row_indices_offset: reserve(0),
        ldl_row_indices_len: 0,
        ldl_values_offset: reserve(0),
        ldl_values_len: 0,
        x_offset: reserve(4),
        x_len: 4,
        y_offset: reserve(0),
        y_len: 0,
        z_offset: reserve(0),
        z_len: 0,
        s_offset: reserve(0),
        s_len: 0,
        dz_offset: reserve(0),
        dz_len: 0,
        ds_offset: reserve(0),
        ds_len: 0,
        corrector_offset: reserve(0),
        corrector_len: 0,
        dy_offset: reserve(0),
        dy_len: 0,
        predictor_offset: reserve(4),
        predictor_len: 4,
        primal_residual_offset: reserve(0),
        primal_residual_len: 0,
        dual_residual_offset: reserve(4),
        dual_residual_len: 4,
        ldl_plan: QpLdlPlan {
            p_pattern: diagonal.clone(),
            e_pattern: empty_rows.clone(),
            g_pattern: empty_rows.clone(),
            kkt_pattern: diagonal.clone(),
            p_to_kkt: vec![0],
            e_to_kkt: vec![],
            g_to_kkt: vec![],
            rho_to_kkt: vec![],
            ordered_kkt_pattern: diagonal,
            ordered_kkt_source_slots: vec![0],
            symbolic_l: LdlSymbolicL {
                l_pattern: EmbeddedCscPattern {
                    nrows: 1,
                    ..empty_rows.clone()
                },
                etree: vec![u32::MAX],
            },
        },
        equality_count: 0,
        inequality_count: 0,
        amd_permutation: vec![0],
        amd_inverse: vec![0],
    };
    plan.total_bytes = cursor;
    let mut layer = QpLayer::new(
        1,
        0,
        plan.ldl_plan.p_pattern.clone(),
        empty_rows.clone(),
        empty_rows,
        settings,
        plan,
        QpCoefficients {
            p: vec![2.0],
            q: vec![-2.0],
            e: vec![],
            g: vec![],
            d: vec![],
            h: vec![],
            r: 1.0,
            mutable: vec![],
            updates: QpCanonicalUpdates {
                p: vec![],
                e: vec![],
                g: vec![],
                q: vec![],
                d: vec![],
                h: vec![],
                r: vec![],
            },
        },
        QpWorkspaceRegion {
            byte_offset: 0,
            byte_len: 4,
        },
        QpWorkspaceRegion {
            byte_offset: 16,
            byte_len: 8,
        },
        QpWorkspaceRegion {
            byte_offset: 32,
            byte_len: QpStateStorage::required_byte_len(0).unwrap(),
        },
        QpWorkspaceRegion {
            byte_offset: 128,
            byte_len: cursor,
        },
    );
    layer.output_frame_offset = 4;
    BytecodeModule::new(
        workspace(),
        vec![program(6, &[], &[(4, 2)], vec![Layer::Qp(layer)])],
    )
}

#[test]
fn inspection_reports_actual_qp_identity_versions_and_every_setting() {
    let module = inspected_qp_module();
    let Executable::Program(program) = &module.executables[0];
    let Layer::Qp(layer) = &program.intermediate_layers[0] else {
        unreachable!()
    };
    let expected = layer.parameters.clone();
    let owned = CompiledArtifact::finalize(module).unwrap();
    let loaded = crate::LoadedArtifact::from_bytes(owned.as_bytes())
        .validate()
        .unwrap();
    for artifact in [&owned, &loaded] {
        let info = artifact.validated().inspection();
        let qp = info.qps().next().unwrap();
        assert_eq!((qp.executable_id, qp.layer_index), (0, 0));
        assert_eq!(qp.abi_version(), QpSolverPlan::ABI_VERSION);
        assert_eq!(qp.plan_version(), QpSolverPlan::VERSION);
        assert_eq!(qp.profile(), QpSolverPlan::PROFILE);
        assert_eq!(qp.settings(), expected);
        assert!(info.capabilities().embedded_qp_ldl);
        assert!(!info.capabilities().qp_autodiff);
    }
}

#[test]
fn safe_loader_rejects_real_invalid_qp_plans_and_regions() {
    for case in [
        "ABI",
        "KKT slot",
        "inverse permutation",
        "symbolic cycle",
        "numeric overlap",
        "short state",
        "solver alignment",
        "output overlap",
        "settings underflow",
        "r update",
    ] {
        let mut module = inspected_qp_module();
        let layer = qp_layer_mut(&mut module);
        match case {
            "ABI" => layer.solver_plan.abi_version += 1,
            "KKT slot" => layer.solver_plan.ldl_plan.p_to_kkt[0] = 7,
            "inverse permutation" => layer.solver_plan.amd_inverse[0] = 7,
            "symbolic cycle" => layer.solver_plan.ldl_plan.symbolic_l.etree[0] = 0,
            "numeric overlap" => {
                layer.solver_plan.linear_offset = layer.solver_plan.p_values_offset
            }
            "short state" => layer.state_region.byte_len = 1,
            "solver alignment" => layer.solver_region.byte_offset = 130,
            "output overlap" => layer.output_region.byte_offset = 32,
            "settings underflow" => {
                layer.parameters.pmm_delta = f64::MIN_POSITIVE;
                layer.parameters.pmm_delta_min = f64::MIN_POSITIVE;
                layer.solver_plan.parameters = layer.parameters.clone();
            }
            "r update" => layer.coefficients.updates.r.push(QpCanonicalUpdate {
                source_workspace_offset: 0,
                source_start: 0,
                destinations: vec![1],
                scale: 1.0,
                sign: 1,
                accumulate: false,
            }),
            _ => unreachable!(),
        }
        let bytes = unchecked_test_archive(&module, BytecodeProfile::Standard);
        assert_semantics(
            ValidatedArtifact::validate(&bytes),
            ArtifactValidationKind::QpPlan,
            Some((Some(0), Some(0))),
            case,
        );
        for result in [
            encode_module(&module).map(|_| ()),
            CompiledArtifact::finalize(module.clone()).map(|_| ()),
        ] {
            assert_owned_semantics(
                result,
                ArtifactValidationKind::QpPlan,
                Some((Some(0), Some(0))),
                case,
            );
        }
    }
}

fn inspected_autodiff_qp_module() -> AutodiffBytecodeModule {
    let mut module = inspected_qp_module();
    let layer = qp_layer_mut(&mut module);
    let base = layer.solver_plan.total_bytes;
    layer.solver_plan.retained = Some(QpRetainedCoefficients {
        p_offset: base,
        p_len: 4,
        e_offset: base + 4,
        e_len: 0,
        g_offset: base + 4,
        g_len: 0,
        linear_offset: base + 4,
        linear_len: 4,
        equality_rhs_offset: base + 8,
        equality_rhs_len: 0,
        inequality_rhs_offset: base + 8,
        inequality_rhs_len: 0,
        r_offset: base + 8,
        r_len: 4,
    });
    layer.solver_plan.total_bytes += 12;
    layer.solver_region.byte_len += 12;
    layer.derivative_plan_index = Some(0);
    let mut layout = autodiff_layout();
    layout.reverse_tape.byte_len = required_reverse_tape_bytes(&module).unwrap();
    layout.tangent.byte_offset = layout.reverse_tape.byte_offset + layout.reverse_tape.byte_len;
    let mut cursor = layout.tangent.byte_offset + layout.tangent.byte_len;
    let mut region = |len: u32| {
        let result = AutodiffMemoryRegion {
            byte_offset: cursor,
            byte_len: len,
            alignment: 16,
        };
        cursor += len.div_ceil(16) * 16;
        result
    };
    let scratch = QpDerivativeScratchLayout {
        kkt_matrix: region(4),
        rhs: region(4),
        active_rows: region(0),
        active_index: region(0),
        ax: region(0),
        px: region(4),
        dp: region(4),
        dq: region(4),
        de: region(0),
        dg: region(0),
        dd: region(0),
        dh: region(0),
        dr: region(4),
    };
    layout.byte_len = cursor;
    layout.qp = Some(QpDerivativeLayout {
        scratch,
        plans: vec![QpDerivativePlan {
            executable_id: 0,
            layer_index: 0,
            active_tolerance: 1e-5,
            pivot_tolerance: 1e-7,
        }],
    });
    AutodiffBytecodeModule { module, layout }
}

#[test]
fn safe_loader_rejects_complete_qp_derivative_semantic_corruption() {
    let valid = CompiledArtifact::finalize_autodiff(inspected_autodiff_qp_module()).unwrap();
    let info = valid.validated().inspection();
    assert_eq!(info.profile(), BytecodeProfile::Autodiff);
    assert_eq!(
        info.workspace_requirements().byte_len,
        valid.view_autodiff().unwrap().layout.byte_len.to_native()
    );
    assert!(info.capabilities().qp_autodiff);
    for case in [
        "identity",
        "NaN pivot",
        "short KKT",
        "scratch overlap",
        "primal overlap",
        "retained overlap",
        "short tape",
    ] {
        let mut module = inspected_autodiff_qp_module();
        let qp = module.layout.qp.as_mut().unwrap();
        match case {
            "identity" => qp.plans[0].layer_index = 1,
            "NaN pivot" => qp.plans[0].pivot_tolerance = f32::NAN,
            "short KKT" => qp.scratch.kkt_matrix.byte_len = 0,
            "scratch overlap" => qp.scratch.rhs.byte_offset = qp.scratch.kkt_matrix.byte_offset,
            "primal overlap" => qp.scratch.kkt_matrix.byte_offset = 0,
            "retained overlap" => {
                qp_layer_mut(&mut module.module)
                    .solver_plan
                    .retained
                    .as_mut()
                    .unwrap()
                    .p_offset = 0;
            }
            "short tape" => module.layout.reverse_tape.byte_len -= 16,
            _ => unreachable!(),
        }
        let bytes = unchecked_test_archive(&module, BytecodeProfile::Autodiff);
        assert!(
            ValidatedArtifact::validate(&bytes).is_err(),
            "accepted derivative case {case}"
        );
        for result in [
            encode_autodiff_module(&module).map(|_| ()),
            CompiledArtifact::finalize_autodiff(module.clone()).map(|_| ()),
        ] {
            if case == "retained overlap" {
                assert_owned_semantics(
                    result,
                    ArtifactValidationKind::QpPlan,
                    Some((Some(0), Some(0))),
                    case,
                );
            } else {
                assert!(
                    matches!(result, Err(BytecodeError::Encode(_))),
                    "accepted or misclassified owned derivative case {case}"
                );
            }
        }
    }
}

#[test]
fn safe_loader_checks_encoded_qp_capacity_in_both_profiles() {
    let standard = CompiledArtifact::finalize(inspected_qp_module()).unwrap();
    let autodiff = CompiledArtifact::finalize_autodiff(inspected_autodiff_qp_module()).unwrap();
    for artifact in [&standard, &autodiff] {
        let checked = ValidatedArtifact::validate(artifact.as_bytes()).unwrap();
        assert_eq!(checked.qp_execution_capacity(), 1);
        assert_eq!(artifact.validated().qp_execution_capacity(), 1);
        assert_eq!(
            u32::from_le_bytes(artifact.as_bytes()[12..16].try_into().unwrap()),
            1
        );
        for encoded in [0u32, 2, u32::MAX] {
            let mut forged = artifact.to_bytes();
            forged[12..16].copy_from_slice(&encoded.to_le_bytes());
            assert!(matches!(
                crate::LoadedArtifact::from_bytes(&forged).validate(),
                Err(ArtifactLoadError::QpExecutionCapacityMismatch { encoded: actual, computed: 1 })
                    if actual == encoded
            ));
        }
    }
}
