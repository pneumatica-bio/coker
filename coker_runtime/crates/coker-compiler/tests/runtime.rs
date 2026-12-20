use coker_bytecode::{BytecodeModule, CompiledArtifact, EmbeddedQpSettings, Executable, Layer};
use coker_compiler::typed_dag::{Builder, BuilderCapacities, OperationTag, TypedDag};
use coker_compiler::{
    compile_module_composition, ConstraintOutputMetadata, ConstraintSide,
    MathematicalProgramDeclaration, ModuleComposition, PrivateQpProgram,
};
use coker_qp::QpSolveStatus;
use coker_runtime::{BindError, ExecuteError, InstanceState, Module, QpDiagnostic};
#[path = "support/allocation.rs"]
mod allocation;
#[path = "support/qp.rs"]
mod qp_support;
use allocation::{allocation_free, counted};
use qp_support::{entry_calls, qp, settings, workspace};

fn ordinary() -> TypedDag {
    let mut b = Builder::new(BuilderCapacities {
        nodes: 2,
        operands: 1,
        constants: 0,
        scalars: 2,
        inputs: 1,
        outputs: 1,
        calls: 0,
    });
    b.push_node(0, OperationTag::Value as u8, &[], &[1], None, None)
        .unwrap();
    b.push_input("x".into(), 0).unwrap();
    b.push_node(1, OperationTag::Sin as u8, &[0], &[1], None, None)
        .unwrap();
    b.push_output("sin_x".into(), 1).unwrap();
    b.finish_tape().unwrap()
}

fn mixed_equality_inequality_qp() -> PrivateQpProgram {
    // (x - target)^2 + (y - target)^2, x = 0, y <= 1.
    let mut b = Builder::new(BuilderCapacities {
        nodes: 10,
        operands: 12,
        constants: 1,
        scalars: 9,
        inputs: 3,
        outputs: 3,
        calls: 0,
    });
    for (node, label) in [(0, "target"), (1, "x"), (2, "y")] {
        b.push_node(node, OperationTag::Value as u8, &[], &[1], None, None)
            .unwrap();
        b.push_input(label.into(), node).unwrap();
    }
    for (node, operation, operands, shape) in [
        (3, OperationTag::Sub, [1, 0], &[1][..]),
        (4, OperationTag::Dot, [3, 3], &[][..]),
        (5, OperationTag::Sub, [2, 0], &[1][..]),
        (6, OperationTag::Dot, [5, 5], &[][..]),
        (7, OperationTag::Add, [4, 6], &[][..]),
    ] {
        b.push_node(node, operation as u8, &operands, shape, None, None)
            .unwrap();
    }
    b.push_constant(&[1.0], &[1]).unwrap();
    b.push_node(8, OperationTag::Value as u8, &[], &[1], Some(0), None)
        .unwrap();
    b.push_node(9, OperationTag::Sub as u8, &[2, 8], &[1], None, None)
        .unwrap();
    b.push_output("cost".into(), 7).unwrap();
    b.push_output("equality".into(), 1).unwrap();
    b.push_output("upper".into(), 9).unwrap();
    PrivateQpProgram {
        dag: b.finish_tape().unwrap(),
        declaration: MathematicalProgramDeclaration {
            decision_inputs: vec![1, 2],
            parameter_inputs: vec![0],
            cost_output: "cost".into(),
            constraint_metadata: vec![
                ConstraintOutputMetadata {
                    label: "equality".into(),
                    constraint_index: 0,
                    row: 0,
                    side: ConstraintSide::Equality,
                },
                ConstraintOutputMetadata {
                    label: "upper".into(),
                    constraint_index: 1,
                    row: 0,
                    side: ConstraintSide::Upper,
                },
            ],
        },
        direct_output_nodes: vec![7, 1, 2],
        settings: None,
    }
}

fn artifact(programs: Vec<PrivateQpProgram>, settings: EmbeddedQpSettings) -> CompiledArtifact {
    let calls: Vec<_> = (1..=programs.len()).map(|id| (id as u32, 2)).collect();
    qp_support::compile(programs, &calls, settings)
}

#[test]
fn ordinary_buffer_validation_and_allocation_free_calls() {
    let artifact = compile_module_composition(
        &ModuleComposition {
            ordinary_programs: vec![ordinary()],
            qp_programs: vec![],
        },
        settings(),
    )
    .unwrap();
    let mut bytes = workspace(&artifact);
    assert_eq!(artifact.validated().qp_execution_capacity(), 0);
    let mut module = Module::from_validated(artifact.validated(), bytes.as_mut_slice()).unwrap();
    assert_eq!(module.diagnostics_capacity(), 0);
    let mut output = [37.0];
    assert!(matches!(
        module.execute(&[], &mut output),
        Err(ExecuteError::InputLength { .. })
    ));
    assert_eq!(output, [37.0]);
    assert!(!module.output_valid());
    assert!(matches!(
        module.execute(&[0.5], &mut []),
        Err(ExecuteError::OutputLength { .. })
    ));
    let ((plain, diagnostic, reset), count) = counted(|| {
        let plain = module.execute(&[0.5], &mut output);
        let diagnostic = module.execute_diagnosed(&[0.5], &mut output, &mut []);
        let reset = module.reset();
        (plain, diagnostic, reset)
    });
    plain.unwrap();
    assert!(diagnostic.unwrap().output_valid);
    reset.unwrap();
    assert_eq!(count, 0);
    assert!(!module.output_valid());
    module.execute(&[0.5], &mut output).unwrap();
    assert!((output[0] - 0.5_f32.sin()).abs() < 1e-6);
}

#[test]
fn binding_rejects_small_misaligned_and_changed_workspace() {
    let artifact = artifact(vec![qp(false, false)], settings());
    let mut bytes = workspace(&artifact);
    assert!(matches!(
        Module::from_validated(artifact.validated(), &mut bytes[..1]),
        Err(BindError::WorkspaceTooSmall { .. })
    ));
    let required = bytes.len();
    bytes.resize(required + 1, 0);
    assert!(matches!(
        Module::from_validated(artifact.validated(), &mut bytes[1..]),
        Err(BindError::WorkspaceMisaligned { .. })
    ));
    let mut original = workspace(&artifact);
    let mut other = workspace(&artifact);
    let mut state = InstanceState::bind(artifact.validated(), original.as_mut_slice()).unwrap();
    // SAFETY: both live allocations are held for the test; rejection occurs before execution.
    assert!(matches!(
        unsafe { state.reborrow(artifact.validated(), other.as_mut_slice()) },
        Err(BindError::InstanceIdentity)
    ));
}

#[test]
fn reborrow_preserves_warm_state_reset_and_instance_isolation() {
    let artifact = artifact(vec![qp(true, false)], settings());
    let mut first_workspace = workspace(&artifact);
    let mut second_workspace = workspace(&artifact);
    let mut first =
        InstanceState::bind(artifact.validated(), first_workspace.as_mut_slice()).unwrap();
    let mut second =
        InstanceState::bind(artifact.validated(), second_workspace.as_mut_slice()).unwrap();
    let mut output = [0.0; 2];
    let mut records = [QpDiagnostic::default(); 1];
    let (warm_primal, warm_dual) = {
        // SAFETY: fixed owned artifact/workspace and serialized reborrows.
        let mut module =
            unsafe { first.reborrow(artifact.validated(), first_workspace.as_mut_slice()) }
                .unwrap();
        let report =
            allocation_free(|| module.execute_diagnosed(&[3.0], &mut output, &mut records))
                .unwrap();
        assert!(report.output_valid);
        module
            .test_support_qp_warm_state(records[0].executable_id, records[0].layer_index)
            .unwrap()
    };
    assert!(warm_primal.iter().any(|v| *v != 0.0));
    assert!(first.output_valid());
    let workspace_before_invalidation = first_workspace.to_vec();
    allocation_free(|| first.invalidate_results());
    assert!(!first.output_valid());
    assert_eq!(first_workspace.as_slice(), workspace_before_invalidation);
    let ((result, allocations), observation) =
        coker_runtime::test_support::with_expected_embedded_warm_start(
            &warm_primal,
            &warm_dual,
            || {
                let mut module =
                    unsafe { first.reborrow(artifact.validated(), first_workspace.as_mut_slice()) }
                        .unwrap();
                counted(|| module.execute_diagnosed(&[3.0], &mut output, &mut records))
            },
        );
    assert!(result.unwrap().output_valid);
    assert_eq!(allocations, 0);
    assert_eq!(observation, (true, true, true));
    {
        let mut module =
            unsafe { first.reborrow(artifact.validated(), first_workspace.as_mut_slice()) }
                .unwrap();
        let mut ticks = 0;
        let mut clock = || {
            ticks += 1;
            ticks
        };
        let ((plain, profiled), allocations) = counted(|| {
            let plain = module.execute(&[3.0], &mut output);
            let profiled =
                module.execute_profiled_diagnosed(&[3.0], &mut output, &mut records, &mut clock);
            (plain, profiled)
        });
        plain.unwrap();
        let report = profiled.unwrap();
        assert!(report.output_valid);
        assert_eq!(report.qp_count, 1);
        assert!(report.qp_numeric_update > 0 && report.qp_solve > 0);
        assert_eq!(allocations, 0);
    }
    let isolated_before = second_workspace.to_vec();
    {
        let mut module =
            unsafe { first.reborrow(artifact.validated(), first_workspace.as_mut_slice()) }
                .unwrap();
        allocation_free(|| module.reset()).unwrap();
        assert!(!module.output_valid());
        let cold = module
            .test_support_qp_warm_state(records[0].executable_id, records[0].layer_index)
            .unwrap();
        assert!(cold.0.iter().chain(cold.1.iter()).all(|v| *v == 0.0));
    }
    assert!(!first.output_valid());
    assert_eq!(second_workspace.as_slice(), isolated_before);
    let first_report = {
        let mut module =
            unsafe { first.reborrow(artifact.validated(), first_workspace.as_mut_slice()) }
                .unwrap();
        module
            .execute_diagnosed(&[3.0], &mut output, &mut records)
            .unwrap()
    };
    let reset_output = output;
    let second_report = {
        let mut module =
            unsafe { second.reborrow(artifact.validated(), second_workspace.as_mut_slice()) }
                .unwrap();
        module
            .execute_diagnosed(&[3.0], &mut output, &mut records)
            .unwrap()
    };
    assert_eq!(output, reset_output);
    assert_eq!(first_report.qp_iterations, second_report.qp_iterations);
    assert_eq!(
        first_report.qp_primal_residual,
        second_report.qp_primal_residual
    );
    assert_eq!(
        first_report.qp_dual_residual,
        second_report.qp_dual_residual
    );
}

#[test]
fn all_qp_reports_prevent_later_success_masking_failure() {
    let artifact = artifact(vec![qp(true, true), qp(false, false)], settings());
    let mut bytes = workspace(&artifact);
    let mut module = Module::from_validated(artifact.validated(), bytes.as_mut_slice()).unwrap();
    assert_eq!(artifact.validated().qp_execution_capacity(), 2);
    assert_eq!(module.diagnostics_capacity(), 2);
    let mut output = [91.0; 4];
    let mut records = [QpDiagnostic::default(); 2];
    assert!(matches!(
        module.execute_diagnosed(&[3.0], &mut output, &mut records[..1]),
        Err(ExecuteError::DiagnosticsLength {
            expected: 2,
            actual: 1
        })
    ));
    assert_eq!(output, [91.0; 4]);
    let report =
        allocation_free(|| module.execute_diagnosed(&[3.0], &mut output, &mut records)).unwrap();
    assert_eq!(report.qp_count, 2);
    assert_eq!(report.failed_qps, 1);
    assert!(!report.output_valid);
    assert_eq!(report.qp_status, QpSolveStatus::PrimalInfeasible);
    assert_eq!(records[0].status, QpSolveStatus::PrimalInfeasible);
    assert_eq!(records[1].status, QpSolveStatus::Solved);
    assert_ne!(records[0].executable_id, records[1].executable_id);
    assert!(!records[0].output_valid);
    assert!(records[0].certificate.unwrap().valid);
    assert!(records[1].output_valid);
    output.fill(91.0);
    assert!(matches!(
        module.execute(&[3.0], &mut output),
        Err(ExecuteError::QpOutcome { failure })
            if failure.first_failure.status == QpSolveStatus::PrimalInfeasible
    ));
    assert_eq!(output, [91.0; 4]);
    assert!(!module.output_valid());
}

#[test]
fn real_terminal_statuses_label_diagnostic_iterates() {
    for (qp_settings, input, expected) in qp_support::terminal_failures() {
        let artifact = artifact(vec![qp(true, false)], qp_settings);
        let mut bytes = workspace(&artifact);
        let mut module =
            Module::from_validated(artifact.validated(), bytes.as_mut_slice()).unwrap();
        let mut output = [0.0; 2];
        let mut records = [QpDiagnostic::default(); 1];
        let report =
            allocation_free(|| module.execute_diagnosed(&[input], &mut output, &mut records))
                .unwrap();
        assert_eq!(report.qp_status, expected);
        assert_eq!(records[0].status, expected);
        assert!(!report.output_valid);
        assert!(!records[0].output_valid);
        output.fill(73.0);
        assert!(
            matches!(module.execute(&[input], &mut output), Err(ExecuteError::QpOutcome { failure }) if failure.first_failure.status == expected)
        );
        assert_eq!(output, [73.0; 2]);
        module.reset().unwrap();
        assert!(!module.output_valid());
    }
}

#[test]
fn safe_qp_output_in_scalar_frame_preserves_solve_reset_and_reports() {
    let compiled = artifact(vec![qp(false, false)], settings());
    let mut owned =
        rkyv::deserialize::<BytecodeModule, rkyv::rancor::Error>(compiled.validated().module())
            .unwrap();
    // Place the result over entry-frame slots, including its public input.
    // This is a legitimate archived layout; tests never construct overlapping
    // Rust slices. Safe binding owns the one whole workspace borrow.
    assert!(owned.entry_program().unwrap().local_scalar_slots >= 2);
    let mut found = false;
    for executable in &mut owned.executables {
        let Executable::Program(program) = executable;
        for layer in &mut program.intermediate_layers {
            if let Layer::Qp(qp) = layer {
                assert_eq!(qp.output_region.byte_len, 8);
                assert!(qp.state_region.byte_offset >= 8);
                assert!(qp.solver_region.byte_offset >= 8);
                qp.output_region.byte_offset = 0;
                found = true;
            }
        }
    }
    assert!(found);
    let artifact = CompiledArtifact::finalize(owned).unwrap();
    assert_eq!(artifact.validated().qp_execution_capacity(), 1);
    let mut bytes = workspace(&artifact);
    let mut module =
        allocation_free(|| Module::from_validated(artifact.validated(), bytes.as_mut_slice()))
            .unwrap();
    assert_eq!(module.diagnostics_capacity(), 1);
    let mut output = [73.0; 2];
    let mut records = [QpDiagnostic::default(); 2];
    let (short, allocations) = counted(|| module.execute_diagnosed(&[3.0], &mut output, &mut []));
    assert!(matches!(
        short,
        Err(ExecuteError::DiagnosticsLength {
            expected: 1,
            actual: 0
        })
    ));
    assert_eq!(allocations, 0);
    assert_eq!(output, [73.0; 2]);
    for target in [3.0, -2.0] {
        let report =
            allocation_free(|| module.execute_diagnosed(&[target], &mut output, &mut records))
                .unwrap();
        assert_eq!(report.qp_count, 1);
        assert!(report.output_valid && module.output_valid());
        assert_eq!(records[0].status, QpSolveStatus::Solved);
        assert!(records[0].output_valid);
        assert_eq!(records[1], QpDiagnostic::default());
        assert!(output[0].abs() < 2e-4, "{output:?}");
        assert!((output[1] - target).abs() < 2e-4, "{output:?}");
        allocation_free(|| module.reset()).unwrap();
        assert!(!module.output_valid());
    }
    // Invalid numeric input takes the early result-write path, too.
    let report =
        allocation_free(|| module.execute_diagnosed(&[f32::NAN], &mut output, &mut records))
            .unwrap();
    assert_eq!(report.qp_count, 1);
    assert_eq!(records[0].status, QpSolveStatus::InvalidInput);
    assert!(!report.output_valid && !module.output_valid());
    assert!(output.iter().all(|value| value.is_nan()));
}

#[test]
fn actual_qp_entry_capture_selects_layer_and_canonical_duals() {
    use coker_runtime::test_support::{with_embedded_qp_entry, EmbeddedQpEntryCaptureError};

    let artifact = compile_module_composition(
        &ModuleComposition {
            ordinary_programs: vec![entry_calls(&[(1, 2), (2, 3)])],
            qp_programs: vec![qp(false, false), mixed_equality_inequality_qp()],
        },
        settings(),
    )
    .unwrap();
    let archived = artifact.validated().module();
    let entry_slots = archived.entry_program().unwrap().local_scalar_slots();
    assert!(
        archived.program(2).unwrap().local_scalar_slots()
            > archived.program(1).unwrap().local_scalar_slots()
    );
    let largest_private_slots = archived
        .programs()
        .skip(1)
        .map(|(_, program)| program.local_scalar_slots())
        .max()
        .unwrap();
    let call_frame_bytes = (entry_slots + largest_private_slots) * 4;
    for qp in artifact.validated().inspection().qps() {
        assert!(qp.layer.state_region.byte_offset.to_native() >= call_frame_bytes);
        assert!(qp.layer.solver_region.byte_offset.to_native() >= call_frame_bytes);
    }
    let selected = artifact.validated().inspection().qps().nth(1).unwrap();
    let address = selected.layer as *const _ as usize;
    assert_eq!(selected.layer.solver_plan.equality_count(), 1);
    assert_eq!(selected.layer.solver_plan.inequality_count(), 1);
    let mut bytes = workspace(&artifact);
    let mut module = Module::from_validated(artifact.validated(), bytes.as_mut_slice()).unwrap();
    let mut output = [0.0; 5];
    let mut records = [QpDiagnostic::default(); 2];
    let (result, cold) = with_embedded_qp_entry(address, || {
        module.execute_diagnosed(&[3.0], &mut output, &mut records)
    });
    assert!(result.unwrap().output_valid);
    let cold = cold.unwrap();
    assert_eq!(cold.primal, [0.0, 0.0]);
    // Equality y is zero; inequality z is 1 / initial slack = 1.
    // Neither the untouched arena nor combined y's inequality tail is canonical.
    assert_eq!(cold.dual, [0.0, 1.0]);
    assert!(!cold.warm_initialized);
    assert!((output[3]).abs() < 2e-2);
    assert!((output[4] - 1.0).abs() < 2e-2);
    let retained = module
        .test_support_qp_warm_state(selected.executable_id, selected.layer_index)
        .unwrap();
    assert!((retained.1[0] - 6.0).abs() < 2e-2);
    // Stationarity at y = 1, target = 3 requires inequality z = 4.
    assert!((retained.1[1] - 4.0).abs() < 2e-2);
    let (result, warm) = with_embedded_qp_entry(address, || {
        module.execute_diagnosed(&[-2.0], &mut output, &mut records)
    });
    assert!(result.unwrap().output_valid);
    let warm = warm.unwrap();
    assert_eq!(warm.primal, retained.0);
    assert_eq!(warm.dual, retained.1);
    assert!(warm.warm_initialized);
    assert!((output[4] + 2.0).abs() < 2e-2);
    assert!((warm.primal[1] - output[4]).abs() > 0.5);

    let ((result, allocations), absent) =
        with_embedded_qp_entry(address, || counted(|| module.execute(&[], &mut output)));
    assert!(matches!(result, Err(ExecuteError::InputLength { .. })));
    assert_eq!(allocations, 0);
    assert_eq!(
        absent,
        Err(EmbeddedQpEntryCaptureError::SelectedLayerNotExecuted {
            layer_address: address,
        })
    );
    let ((result, allocations), unmatched) =
        with_embedded_qp_entry(0, || counted(|| module.execute(&[3.0], &mut output)));
    result.unwrap();
    assert_eq!(allocations, 0);
    assert_eq!(
        unmatched,
        Err(EmbeddedQpEntryCaptureError::SelectedLayerNotExecuted { layer_address: 0 })
    );
}

#[test]
fn actual_qp_entry_capture_keeps_first_repeated_public_entry() {
    use coker_runtime::test_support::with_embedded_qp_entry;

    let artifact = compile_module_composition(
        &ModuleComposition {
            ordinary_programs: vec![entry_calls(&[(1, 2), (1, 2)])],
            qp_programs: vec![qp(true, false)],
        },
        settings(),
    )
    .unwrap();
    assert_eq!(artifact.validated().qp_execution_capacity(), 2);
    let selected = artifact.validated().inspection().qps().next().unwrap();
    let address = selected.layer as *const _ as usize;
    let mut bytes = workspace(&artifact);
    let mut module = Module::from_validated(artifact.validated(), bytes.as_mut_slice()).unwrap();
    let mut output = [0.0; 4];
    let mut records = [QpDiagnostic::default(); 2];
    let (result, first) = with_embedded_qp_entry(address, || {
        module.execute_diagnosed(&[3.0], &mut output, &mut records)
    });
    assert!(result.unwrap().output_valid);
    assert_eq!(records[0].executable_id, records[1].executable_id);
    assert_eq!(records[0].layer_index, records[1].layer_index);
    let first = first.unwrap();
    assert_eq!(first.primal, [0.0]);
    // Both rows have normalized RHS magnitude one, hence initial z = [1, 1].
    assert_eq!(first.dual, [1.0, 1.0]);
    assert!(!first.warm_initialized);
    let mut retained = module
        .test_support_qp_warm_state(selected.executable_id, selected.layer_index)
        .unwrap();
    // Re-express the retained multipliers for bounds changing [2, 3] to [-3, -2].
    retained.1[0] *= (1.0f32 / 3.0) / (1.0f32 / 2.0);
    retained.1[1] *= (1.0f32 / 2.0) / (1.0f32 / 3.0);
    let (result, next) = with_embedded_qp_entry(address, || {
        module.execute_diagnosed(&[-2.0], &mut output, &mut records)
    });
    assert!(result.unwrap().output_valid);
    let next = next.unwrap();
    assert!(next.warm_initialized);
    assert_eq!(next.primal, retained.0);
    assert_eq!(next.dual, retained.1);
    assert!((output[1] + 2.0).abs() < 2e-2);
    assert!((next.primal[0] - output[1]).abs() > 4.0);
}

#[test]
fn actual_qp_entry_scopes_restore_nested_and_panicking_observers() {
    use coker_runtime::test_support::{with_embedded_qp_entry, with_expected_embedded_warm_start};
    use std::panic::{catch_unwind, AssertUnwindSafe};

    let artifact = artifact(vec![qp(true, false)], settings());
    let selected = artifact.validated().inspection().qps().next().unwrap();
    let address = selected.layer as *const _ as usize;
    let mut outer_bytes = workspace(&artifact);
    let mut inner_bytes = workspace(&artifact);
    let mut outer_module =
        Module::from_validated(artifact.validated(), outer_bytes.as_mut_slice()).unwrap();
    let mut inner_module =
        Module::from_validated(artifact.validated(), inner_bytes.as_mut_slice()).unwrap();
    let mut outer_output = [0.0; 2];
    let mut inner_output = [0.0; 2];
    outer_module.execute(&[3.0], &mut outer_output).unwrap();
    let mut retained = outer_module
        .test_support_qp_warm_state(selected.executable_id, selected.layer_index)
        .unwrap();
    // Observer nesting must preserve the next solve's normalized warm entry.
    retained.1[0] *= (1.0f32 / 3.0) / (1.0f32 / 4.0);
    retained.1[1] *= (1.0f32 / 2.0) / (1.0f32 / 3.0);
    let (result, outer) = with_embedded_qp_entry(address, || {
        let (result, inner) =
            with_embedded_qp_entry(address, || inner_module.execute(&[-2.0], &mut inner_output));
        result.unwrap();
        let inner = inner.unwrap();
        assert!(!inner.warm_initialized);
        assert_eq!(inner.primal, [0.0]);
        assert!(catch_unwind(AssertUnwindSafe(|| {
            let _ = with_embedded_qp_entry(0, || panic!("unwind nested capture"));
        }))
        .is_err());
        outer_module.execute(&[4.0], &mut outer_output)
    });
    result.unwrap();
    let outer = outer.unwrap();
    assert!(outer.warm_initialized);
    assert_eq!(outer.primal, retained.0);
    assert_eq!(outer.dual, retained.1);

    let retained = outer_module
        .test_support_qp_warm_state(selected.executable_id, selected.layer_index)
        .unwrap();
    let ((result, allocations), comparison) =
        with_expected_embedded_warm_start(&retained.0, &retained.1, || {
            let ((), empty) = with_expected_embedded_warm_start(&[], &[], || {});
            assert_eq!(empty, (false, false, false));
            assert!(catch_unwind(AssertUnwindSafe(|| {
                with_expected_embedded_warm_start(&[], &[], || panic!("unwind comparison"));
            }))
            .is_err());
            counted(|| outer_module.execute(&[4.0], &mut outer_output))
        });
    result.unwrap();
    assert_eq!(comparison, (true, true, true));
    assert_eq!(allocations, 0);
    assert!(catch_unwind(AssertUnwindSafe(|| {
        let _ = with_embedded_qp_entry(address, || panic!("unwind outer capture"));
    }))
    .is_err());
    // Both observer kinds have left their scopes; normal execution remains heap-free.
    allocation_free(|| outer_module.execute(&[4.0], &mut outer_output)).unwrap();
}
