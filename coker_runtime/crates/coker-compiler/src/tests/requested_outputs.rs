use super::*;

fn complete_requested_qp_fixture() -> (PrivateQpProgram, Vec<TypedDag>) {
    let (mut dag, mut declaration) = parameterized_square_fixture();
    let parameter_scalar = dag
        .append_shaped_operation(OperationTag::Neg, &[0], &[])
        .unwrap();
    dag.mappings[parameter_scalar as usize] =
        Some(crate::typed_dag::StaticMapping::Select { indices: vec![0] });
    let cost = dag
        .append_scalar_operation(OperationTag::Add, &[3, parameter_scalar])
        .unwrap();
    dag.outputs[0].node = cost;
    declaration.cost_output = dag.outputs[0].label.clone();
    let norm = dag
        .append_scalar_operation(OperationTag::Dot, &[1, 1])
        .unwrap();
    let nonlinear = dag
        .append_shaped_operation(OperationTag::Sin, &[1], &[2])
        .unwrap();
    let tensor = dag
        .append_shaped_operation(OperationTag::Neg, &[1], &[1, 2])
        .unwrap();
    dag.mappings[tensor as usize] = Some(crate::typed_dag::StaticMapping::Select {
        indices: vec![1, 0],
    });
    let scalar = dag
        .append_shaped_operation(OperationTag::Neg, &[1], &[])
        .unwrap();
    dag.mappings[scalar as usize] =
        Some(crate::typed_dag::StaticMapping::Select { indices: vec![0] });
    let call = dag
        .append_shaped_operation(OperationTag::Evaluate, &[1], &[2])
        .unwrap();
    dag.function_references[call as usize] = 1;
    let literal = dag.append_scalar_constant(7.0);
    let exp = dag_fixture(
        &[
            (OperationTag::Value, &[], &[2]),
            (OperationTag::Exp, &[0], &[2]),
        ],
        &[(0, "argument")],
        &[(1, "exp")],
    );
    let mut nested = composition_call(0, 2);
    nested.dimensions[0] = Dimension { start: 0, rank: 1 };
    (
        PrivateQpProgram {
            dag,
            declaration,
            direct_output_nodes: vec![
                norm, 1, cost, scalar, tensor, nonlinear, call, norm, 0, literal,
            ],
            settings: None,
        },
        vec![exp, nested],
    )
}

fn complete_requested_expected() -> [f32; 15] {
    [
        5.0,
        2.0,
        -1.0,
        2.0,
        2.0,
        -1.0,
        2.0,
        2.0_f32.sin(),
        (-1.0_f32).sin(),
        2.0_f32.exp(),
        (-1.0_f32).exp(),
        5.0,
        2.0,
        -1.0,
        7.0,
    ]
}

fn assert_close_values(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (&actual, &expected) in actual.iter().zip(expected) {
        assert!((actual - expected).abs() < 2.0e-3, "{actual} != {expected}");
    }
}

fn complete_requested_composition(
    qp: &PrivateQpProgram,
    callees: &[TypedDag],
) -> ModuleComposition {
    let mut outer_qp = qp.clone();
    for reference in &mut outer_qp.dag.function_references {
        *reference = reference.saturating_add(1);
    }
    let mut entry = composition_call(3, 15);
    entry.shape_scalars.push(2);
    entry.dimensions[0] = Dimension { start: 1, rank: 1 };
    let mut ordinary = vec![entry];
    for mut callee in callees.iter().cloned() {
        for reference in &mut callee.function_references {
            *reference = reference.saturating_add(1);
        }
        ordinary.push(callee);
    }
    ModuleComposition {
        ordinary_programs: ordinary,
        qp_programs: vec![outer_qp],
    }
}

#[test]
fn requested_qp_outputs_compile_direct_and_composed_with_nested_calls() {
    let (qp, callees) = complete_requested_qp_fixture();
    let (direct, _) = crate::compile_qp_program_profiled(
        &qp,
        &callees,
        settings(),
        coker_bytecode::BytecodeProfile::Standard,
    )
    .unwrap();
    let composed =
        compile_module_composition(&complete_requested_composition(&qp, &callees), settings())
            .unwrap();
    for artifact in [direct, composed] {
        let mut workspace =
            runtime_workspace(artifact.view().unwrap().workspace.byte_len.to_native());
        let mut runtime = unsafe {
            coker_runtime::ModuleBuilder::from_bytes(artifact.as_bytes())
                .bind_workspace(workspace.as_mut_slice())
                .build()
                .unwrap()
        };
        let mut output = [0.0; 15];
        runtime.execute(&[2.0, -1.0], &mut output).unwrap();
        assert_close_values(&output, &complete_requested_expected());
    }
}

#[cfg(feature = "autodiff")]
#[test]
fn requested_qp_outputs_differentiate_postsolve_numeric_and_nested_calls() {
    let (qp, callees) = complete_requested_qp_fixture();
    let (direct, _) =
        crate::compile_qp_program_profiled(&qp, &callees, settings(), BytecodeProfile::Autodiff)
            .unwrap();
    let composed = compile_module_composition_with_profile(
        &complete_requested_composition(&qp, &callees),
        settings(),
        BytecodeProfile::Autodiff,
    )
    .unwrap();
    for artifact in [direct, composed] {
        let mut workspace = runtime_workspace(
            artifact
                .view_autodiff()
                .unwrap()
                .layout
                .byte_len
                .to_native(),
        );
        let mut runtime = unsafe {
            coker_runtime::ModuleBuilder::from_autodiff_bytes(artifact.as_bytes())
                .bind_workspace(workspace.as_mut_slice())
                .build()
                .unwrap()
        };
        let mut output = [0.0; 15];
        let mut tangent = [0.0; 15];
        runtime
            .jvp(&[2.0, -1.0], &[0.25, -0.5], &mut output, &mut tangent)
            .unwrap();
        assert_close_values(&output, &complete_requested_expected());
        assert_close_values(
            &tangent,
            &[
                2.0,
                0.25,
                -0.5,
                0.25,
                0.25,
                -0.5,
                0.25,
                0.25 * 2.0_f32.cos(),
                -0.5 * (-1.0_f32).cos(),
                0.25 * 2.0_f32.exp(),
                -0.5 * (-1.0_f32).exp(),
                2.0,
                0.25,
                -0.5,
                0.0,
            ],
        );
        runtime.retain_primal(&[2.0, -1.0], &mut output).unwrap();
        let mut adjoint = [0.0; 2];
        runtime.vjp_cached_primal(&[1.0; 15], &mut adjoint).unwrap();
        assert_close_values(
            &adjoint,
            &[
                13.0 + 2.0_f32.cos() + 2.0_f32.exp(),
                -1.0 + (-1.0_f32).cos() + (-1.0_f32).exp(),
            ],
        );
    }
}

#[test]
fn standalone_empty_and_parameter_only_requests_keep_qp_solve() {
    let (dag, declaration) = parameterized_square_fixture();
    for requested in [Vec::new(), vec![0]] {
        let output_width = if requested.is_empty() { 0 } else { 2 };
        let qp = PrivateQpProgram {
            dag: dag.clone(),
            declaration: declaration.clone(),
            direct_output_nodes: requested,
            settings: Some(settings()),
        };
        let (artifact, _) = crate::compile_qp_program_profiled(
            &qp,
            &[],
            settings(),
            coker_bytecode::BytecodeProfile::Standard,
        )
        .unwrap();
        let mut workspace =
            runtime_workspace(artifact.view().unwrap().workspace.byte_len.to_native());
        let mut runtime = unsafe {
            coker_runtime::ModuleBuilder::from_bytes(artifact.as_bytes())
                .bind_workspace(workspace.as_mut_slice())
                .build()
                .unwrap()
        };
        let mut output = vec![0.0; output_width];
        let mut records = [coker_runtime::QpDiagnostic::default(); 1];
        let report = runtime
            .execute_diagnosed(&[2.0, -1.0], &mut output, &mut records)
            .unwrap();
        assert_eq!(report.qp_count, 1);
        assert!(report.output_valid);
        if output_width != 0 {
            assert_close_values(&output, &[2.0, -1.0]);
        }
    }
    let mut qp = composition_qp();
    qp.direct_output_nodes.clear();
    assert!(matches!(
        compile_module_composition(
            &ModuleComposition {
                ordinary_programs: vec![composition_call(1, 1)],
                qp_programs: vec![qp],
            },
            settings()
        ),
        Err(crate::CompileError::InvalidQpSource { .. })
    ));
}

#[test]
fn requested_qp_parameter_abi_retains_reordered_unused_inputs() {
    let (mut dag, mut declaration) = parameterized_square_fixture();
    let unused = dag
        .append_scalar_operation(OperationTag::Value, &[])
        .unwrap();
    dag.inputs.push(LabelledNode {
        node: unused,
        label: "unused".into(),
    });
    declaration.parameter_inputs = vec![unused, 0];
    let qp = PrivateQpProgram {
        dag,
        declaration,
        direct_output_nodes: vec![unused, 1, 3],
        settings: None,
    };
    let (artifact, _) = crate::compile_qp_program_profiled(
        &qp,
        &[],
        settings(),
        coker_bytecode::BytecodeProfile::Standard,
    )
    .unwrap();
    let mut workspace = runtime_workspace(artifact.view().unwrap().workspace.byte_len.to_native());
    let mut runtime = unsafe {
        coker_runtime::ModuleBuilder::from_bytes(artifact.as_bytes())
            .bind_workspace(workspace.as_mut_slice())
            .build()
            .unwrap()
    };
    let mut output = [0.0; 4];
    runtime.execute(&[99.0, 2.0, -1.0], &mut output).unwrap();
    assert_close_values(&output, &[99.0, 2.0, -1.0, 0.0]);
}

#[test]
fn per_qp_settings_override_fallback_in_direct_and_composed_archives() {
    let declared = EmbeddedQpSettings {
        termination_tolerance: 2.0e-5,
        max_iterations: 127,
        pmm_enabled: false,
        pmm_delta: 3.0e-4,
        pmm_rho: 0.2,
        pmm_delta_min: 2.0e-6,
        pmm_rho_min: 3.0e-6,
        ldl_pivot_tolerance: 4.0e-9,
        warm_start: false,
    };
    let mut qp = composition_qp();
    qp.settings = Some(declared.clone());
    let (direct, _) = crate::compile_qp_program_profiled(
        &qp,
        &[],
        settings(),
        coker_bytecode::BytecodeProfile::Standard,
    )
    .unwrap();
    let override_settings = settings();
    let (explicit, _) = crate::compile_qp_program_with_settings_profiled(
        &qp,
        &[],
        override_settings.clone(),
        coker_bytecode::BytecodeProfile::Standard,
    )
    .unwrap();
    let composed = compile_module_composition(
        &ModuleComposition {
            ordinary_programs: vec![composition_call(1, 1)],
            qp_programs: vec![qp],
        },
        settings(),
    )
    .unwrap();
    for (artifact, expected) in [
        (direct, &declared),
        (composed, &declared),
        (explicit, &override_settings),
    ] {
        let view = artifact.view().unwrap();
        let layer = view
            .executables
            .iter()
            .find_map(|executable| {
                let coker_bytecode::ArchivedExecutable::Program(program) = executable;
                program.intermediate_layers.iter().find_map(|layer| {
                    if let coker_bytecode::ArchivedLayer::Qp(layer) = layer {
                        Some(layer)
                    } else {
                        None
                    }
                })
            })
            .unwrap();
        for parameters in [&layer.parameters, &layer.solver_plan.parameters] {
            let actual = EmbeddedQpSettings {
                termination_tolerance: parameters.termination_tolerance.to_native(),
                max_iterations: parameters.max_iterations.to_native(),
                pmm_enabled: parameters.pmm_enabled,
                pmm_delta: parameters.pmm_delta.to_native(),
                pmm_rho: parameters.pmm_rho.to_native(),
                pmm_delta_min: parameters.pmm_delta_min.to_native(),
                pmm_rho_min: parameters.pmm_rho_min.to_native(),
                ldl_pivot_tolerance: parameters.ldl_pivot_tolerance.to_native(),
                warm_start: parameters.warm_start,
            };
            assert_eq!(&actual, expected);
        }
    }
}

#[test]
fn qp_objective_calls_are_rejected() {
    for input in [0, 1] {
        let (mut dag, declaration) = parameterized_square_fixture();
        let call = dag
            .append_shaped_operation(OperationTag::Evaluate, &[input], &[])
            .unwrap();
        dag.function_references[call as usize] = 0;
        dag.outputs[0].node = call;
        assert!(matches!(
            compile_mathematical_program(&dag, &declaration, settings()),
            Err(crate::CompileError::InvalidQpSource { .. })
        ));
    }
}
