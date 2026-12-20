use coker_bytecode::{
    ArtifactLoadError, ArtifactValidationKind, AutodiffBytecodeModule, BytecodeError,
    BytecodeModule, BytecodeProfile, CompiledArtifact, Executable, Layer, QpStateStorage,
    ValidatedArtifact,
};
use coker_compiler::typed_dag::{Builder, BuilderCapacities, OperationTag, TypedDag};
use coker_compiler::{
    compile_module_composition, compile_module_composition_profiled, compile_qp_program_profiled,
    ConstraintOutputMetadata, ConstraintSide, MathematicalProgramDeclaration, ModuleComposition,
    PrivateQpProgram,
};
use coker_qp::QpSolveStatus;
#[path = "support/allocation.rs"]
mod allocation;
#[path = "support/qp.rs"]
mod qp_support;
use allocation::counted;
use qp_support::{entry_calls, settings, workspace};

fn warm_qp(infeasible: bool) -> PrivateQpProgram {
    let mut builder = Builder::new(BuilderCapacities {
        nodes: if infeasible { 7 } else { 6 },
        operands: if infeasible { 8 } else { 6 },
        constants: 1,
        scalars: if infeasible { 8 } else { 7 },
        inputs: 2,
        outputs: if infeasible { 3 } else { 1 },
        calls: 0,
    });
    for (node, label) in [(0, "target"), (1, "x")] {
        builder
            .push_node(node, OperationTag::Value as u8, &[], &[1], None, None)
            .unwrap();
        builder.push_input(label.into(), node).unwrap();
    }
    builder
        .push_constant(&[if infeasible { 1.0 } else { -1.0 }], &[1])
        .unwrap();
    type NodeSpec = (
        u32,
        OperationTag,
        &'static [u32],
        &'static [u32],
        Option<u32>,
    );
    let nodes: &[NodeSpec] = if infeasible {
        &[
            (2, OperationTag::Dot, &[1, 1], &[], None),
            (3, OperationTag::Sub, &[1, 0], &[1], None),
            (4, OperationTag::Value, &[], &[1], Some(0)),
            (5, OperationTag::Add, &[0, 4], &[1], None),
            (6, OperationTag::Sub, &[5, 1], &[1], None),
        ]
    } else {
        &[
            (2, OperationTag::Value, &[], &[1], Some(0)),
            (3, OperationTag::Add, &[0, 2], &[1], None),
            (4, OperationTag::Sub, &[1, 3], &[1], None),
            (5, OperationTag::Dot, &[4, 4], &[], None),
        ]
    };
    for &(node, operation, operands, shape, constant) in nodes {
        builder
            .push_node(node, operation as u8, operands, shape, constant, None)
            .unwrap();
    }
    let cost = if infeasible { 2 } else { 5 };
    builder.push_output("cost".into(), cost).unwrap();
    let mut constraints = Vec::new();
    if infeasible {
        for (index, (label, node)) in [("at_most_target", 3), ("at_least_next_target", 6)]
            .into_iter()
            .enumerate()
        {
            builder.push_output(label.into(), node).unwrap();
            constraints.push(ConstraintOutputMetadata {
                label: label.into(),
                constraint_index: index as u32,
                row: 0,
                side: ConstraintSide::Upper,
            });
        }
    }
    PrivateQpProgram {
        settings: None,
        dag: builder.finish_tape().unwrap(),
        declaration: MathematicalProgramDeclaration {
            decision_inputs: vec![1],
            parameter_inputs: vec![0],
            cost_output: "cost".into(),
            constraint_metadata: constraints,
        },
        direct_output_nodes: vec![cost, 1],
    }
}

fn interval_affine_qp(lower_offset: f64) -> PrivateQpProgram {
    let mut qp = warm_qp(true);
    qp.dag.constant_scalars[0] = lower_offset;
    qp
}

fn public_qp_call() -> TypedDag {
    let mut entry = entry_calls(&[(1, 2)]);
    entry.dimensions[0].rank = 0;
    entry
}

#[test]
fn composed_qp_reuses_warm_state_without_workspace_allocation() {
    let artifact = compile_module_composition(
        &ModuleComposition {
            ordinary_programs: vec![public_qp_call()],
            qp_programs: vec![warm_qp(false)],
        },
        settings(),
    )
    .unwrap();
    let validated = coker_bytecode::ValidatedArtifact::validate(artifact.as_bytes()).unwrap();
    let qp_layer_index = validated
        .module()
        .program(1)
        .unwrap()
        .intermediate_layers()
        .iter()
        .position(|layer| matches!(layer, coker_bytecode::ArchivedLayer::Qp(_)))
        .unwrap();
    let mut workspace = workspace(&artifact);
    let mut module =
        coker_runtime::Module::from_validated(validated, workspace.as_mut_slice()).unwrap();
    let mut output = [0.0_f32; 2];

    let (first_diagnostics, first_allocations) = counted(|| {
        module
            .execute_with_diagnostics(&[3.0], &mut output)
            .unwrap()
    });
    assert!((output[0] - 0.0).abs() <= 2.0e-4 && (output[1] - 2.0).abs() <= 2.0e-4);
    assert_eq!(first_allocations, 0);
    assert_eq!(first_diagnostics.qp_status, QpSolveStatus::Solved);
    assert!(first_diagnostics.output_valid);
    assert!(module.output_valid());

    let (warm_x_after_first, warm_y_after_first) = module
        .test_support_qp_warm_state(1, qp_layer_index)
        .unwrap();
    assert!(warm_x_after_first.iter().any(|&value| value != 0.0));

    let ((second_diagnostics, second_allocations), observation) =
        coker_runtime::test_support::with_expected_embedded_warm_start(
            &warm_x_after_first,
            &warm_y_after_first,
            || {
                counted(|| {
                    module
                        .execute_with_diagnostics(&[3.0], &mut output)
                        .unwrap()
                })
            },
        );
    assert!((output[0] - 0.0).abs() <= 2.0e-4 && (output[1] - 2.0).abs() <= 2.0e-4);
    assert_eq!(second_allocations, 0);
    assert_eq!(second_diagnostics.qp_status, QpSolveStatus::Solved);
    assert!(second_diagnostics.output_valid);
    assert!(module.output_valid());
    assert_eq!(observation, (true, true, true));
}

#[test]
fn composed_infeasible_qp_reports_primal_infeasibility_without_workspace_allocation() {
    let qp_settings = settings();
    let iteration_budget = qp_settings.max_iterations as i32;
    let artifact = compile_module_composition(
        &ModuleComposition {
            ordinary_programs: vec![public_qp_call()],
            qp_programs: vec![warm_qp(true)],
        },
        qp_settings,
    )
    .unwrap();
    let validated = coker_bytecode::ValidatedArtifact::validate(artifact.as_bytes()).unwrap();
    let mut workspace = workspace(&artifact);
    let mut module =
        coker_runtime::Module::from_validated(validated, workspace.as_mut_slice()).unwrap();
    let mut output = [0.0_f32; 2];

    let (diagnostics, allocations) = counted(|| {
        module
            .execute_with_diagnostics(&[3.0], &mut output)
            .unwrap()
    });
    assert_eq!(diagnostics.qp_status, QpSolveStatus::PrimalInfeasible);
    assert_eq!(diagnostics.qp_iterations, iteration_budget);
    assert!(!diagnostics.output_valid);
    assert!(!module.output_valid());
    let certificate = diagnostics
        .qp_certificate
        .as_ref()
        .expect("infeasible QP exposes a Farkas certificate");
    assert!(certificate.valid);
    assert_eq!(allocations, 0);
}

fn compiled_interval_qp(
    profile: BytecodeProfile,
    composed: bool,
) -> (
    CompiledArtifact,
    coker_compiler::diagnostics::CompilerDiagnostics,
) {
    let qp = interval_affine_qp(-1.0);
    if composed {
        compile_module_composition_profiled(
            &ModuleComposition {
                ordinary_programs: vec![public_qp_call()],
                qp_programs: vec![qp],
            },
            settings(),
            profile,
        )
        .unwrap()
    } else {
        compile_qp_program_profiled(&qp, &[], settings(), profile).unwrap()
    }
}

fn finalize_changed_module(
    module: BytecodeModule,
    validated: ValidatedArtifact<'_>,
) -> Result<CompiledArtifact, BytecodeError> {
    match validated.autodiff_layout() {
        Some(layout) => CompiledArtifact::finalize_autodiff(AutodiffBytecodeModule {
            module,
            layout: rkyv::deserialize::<_, rkyv::rancor::Error>(layout).unwrap(),
        }),
        None => CompiledArtifact::finalize(module),
    }
}

#[test]
fn inequality_state_tail_matches_source_diagnostics_and_fits_beyond_call_frames() {
    for profile in [BytecodeProfile::Standard, BytecodeProfile::Autodiff] {
        for composed in [false, true] {
            let (artifact, diagnostics) = compiled_interval_qp(profile, composed);
            let validated = ValidatedArtifact::validate(artifact.as_bytes()).unwrap();
            let qp = validated.inspection().qps().next().unwrap();
            assert_eq!(validated.inspection().qps().count(), 1);
            assert_eq!(qp.layer.solver_plan.inequality_count(), 2);
            let state = &qp.layer.state_region;
            let required = QpStateStorage::required_byte_len(2).unwrap();
            assert_eq!(
                required as usize,
                core::mem::size_of::<QpStateStorage>() + 8
            );
            assert_eq!(state.byte_len.to_native(), required);
            assert_eq!(diagnostics.qp_state_bytes, required as usize);
            assert_eq!(diagnostics.dag_nodes, 7 + if composed { 2 } else { 0 });
            assert_eq!(diagnostics.qp_layers, 1);
            assert_eq!(diagnostics.qp_constraints, 2);
            assert_eq!(diagnostics.archive_bytes, artifact.as_bytes().len());

            let module = validated.module();
            let entry_slots = module.entry_program().unwrap().local_scalar_slots();
            let child_slots = if composed {
                module
                    .program(qp.executable_id)
                    .unwrap()
                    .local_scalar_slots()
            } else {
                assert_eq!(qp.executable_id, 0);
                0
            };
            let frame_bytes = (entry_slots + child_slots) * 4;
            let state_start = state.byte_offset.to_native();
            let state_end = state_start + required;
            assert!(state_start >= frame_bytes);
            assert!(state_end <= qp.layer.solver_region.byte_offset.to_native());
            assert!(state_end <= module.workspace.byte_len.to_native());
            assert_eq!(
                (state_start as usize + core::mem::size_of::<QpStateStorage>())
                    % core::mem::align_of::<f32>(),
                0,
            );
        }
    }
}

#[test]
fn real_qp_archives_reject_legacy_and_truncated_inequality_state_tails() {
    for profile in [BytecodeProfile::Standard, BytecodeProfile::Autodiff] {
        for composed in [false, true] {
            let (artifact, _) = compiled_interval_qp(profile, composed);
            let validated = artifact.validated();
            let qp = validated.inspection().qps().next().unwrap();
            let required = QpStateStorage::required_byte_len(2).unwrap();
            let field_offset = &qp.layer.state_region.byte_len as *const _ as usize
                - artifact.as_bytes().as_ptr() as usize;
            for short_len in [
                core::mem::size_of::<QpStateStorage>() as u32,
                required - 4,
                required - 1,
            ] {
                let mut bytes = artifact.to_bytes();
                bytes[field_offset..field_offset + 4].copy_from_slice(&short_len.to_le_bytes());
                // The changed scalar preserves archive structure, so exercise
                // mapped semantic admission independently of owned finalization.
                let payload_start = 16usize.next_multiple_of(validated.archive_alignment());
                let mapped = match profile {
                    BytecodeProfile::Standard => rkyv::access::<
                        coker_bytecode::ArchivedBytecodeModule,
                        rkyv::rancor::Error,
                    >(&bytes[payload_start..])
                    .unwrap(),
                    BytecodeProfile::Autodiff => {
                        &rkyv::access::<
                            coker_bytecode::ArchivedAutodiffBytecodeModule,
                            rkyv::rancor::Error,
                        >(&bytes[payload_start..])
                        .unwrap()
                        .module
                    }
                };
                assert!(
                    matches!(
                        mapped.validate_semantics(),
                        Err(BytecodeError::Decode(detail))
                            if detail.contains("state header and inequality row scales")
                    ),
                    "mapped {profile:?} composed={composed} admitted state length {short_len}",
                );
                assert!(
                    matches!(
                        ValidatedArtifact::validate(&bytes),
                        Err(ArtifactLoadError::Semantics {
                            kind: ArtifactValidationKind::QpPlan,
                            executable_id: Some(id),
                            layer_index: Some(index),
                            source: BytecodeError::Decode(detail),
                        }) if id == qp.executable_id
                            && index == qp.layer_index
                            && detail.contains("state header and inequality row scales")
                    ),
                    "accepted or misclassified {profile:?} composed={composed} state length {short_len}",
                );

                let mut owned =
                    rkyv::deserialize::<BytecodeModule, rkyv::rancor::Error>(validated.module())
                        .unwrap();
                let Executable::Program(program) =
                    &mut owned.executables[qp.executable_id as usize];
                let Layer::Qp(layer) = &mut program.intermediate_layers[qp.layer_index] else {
                    unreachable!()
                };
                layer.state_region.byte_len = short_len;
                assert!(owned.validate_semantics().is_err());
                assert!(
                    matches!(
                        finalize_changed_module(owned, validated),
                        Err(BytecodeError::Load(error))
                            if matches!(
                                error.as_ref(),
                                ArtifactLoadError::Semantics {
                                    kind: ArtifactValidationKind::QpPlan,
                                    executable_id: Some(id),
                                    layer_index: Some(index),
                                    source: BytecodeError::Decode(detail),
                                } if *id == qp.executable_id
                                    && *index == qp.layer_index
                                    && detail.contains("state header and inequality row scales")
                            )
                    ),
                    "owned finalization admitted {profile:?} composed={composed} state length {short_len}",
                );
            }
        }
    }
}

#[test]
fn real_qp_state_tails_reject_ordinary_call_frame_aliases_in_both_profiles() {
    for profile in [BytecodeProfile::Standard, BytecodeProfile::Autodiff] {
        for composed in [false, true] {
            let (artifact, _) = compiled_interval_qp(profile, composed);
            let validated = artifact.validated();
            let qp = validated.inspection().qps().next().unwrap();
            let module = validated.module();
            let entry = module.entry_program().unwrap();
            let child_slots = if composed {
                module
                    .program(qp.executable_id)
                    .unwrap()
                    .local_scalar_slots()
            } else {
                0
            };
            let state_end = qp.layer.state_region.byte_offset.to_native()
                + qp.layer.state_region.byte_len.to_native();
            // Grow only ordinary scalar frames across the retained row-scale tail.
            // Every QP region keeps its otherwise-valid capacity and placement.
            let aliased_entry_slots = state_end / 4 - child_slots;
            assert!(aliased_entry_slots > entry.local_scalar_slots());
            let field_offset = &entry.local_scalar_slots as *const _ as usize
                - artifact.as_bytes().as_ptr() as usize;
            let mut bytes = artifact.to_bytes();
            bytes[field_offset..field_offset + 4]
                .copy_from_slice(&aliased_entry_slots.to_le_bytes());
            assert!(
                matches!(
                    ValidatedArtifact::validate(&bytes),
                    Err(ArtifactLoadError::Semantics {
                        kind: ArtifactValidationKind::Ordinary,
                        source: BytecodeError::Decode(detail),
                        ..
                    }) if detail.contains("persistent QP state overlaps ordinary call frames")
                ),
                "archived {profile:?} composed={composed} admitted a frame covering its state tail",
            );
            let mut owned =
                rkyv::deserialize::<BytecodeModule, rkyv::rancor::Error>(module).unwrap();
            let Executable::Program(entry) = &mut owned.executables[0];
            entry.local_scalar_slots = aliased_entry_slots;
            assert!(
                matches!(
                    finalize_changed_module(owned, validated),
                    Err(BytecodeError::Load(error))
                        if matches!(
                            error.as_ref(),
                            ArtifactLoadError::Semantics {
                                kind: ArtifactValidationKind::Ordinary,
                                source: BytecodeError::Decode(detail),
                                ..
                            } if detail.contains("persistent QP state overlaps ordinary call frames")
                        )
                ),
                "owned {profile:?} composed={composed} admitted a frame covering its state tail",
            );
        }
    }
}
