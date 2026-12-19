use super::*;

#[cfg(feature = "autodiff")]
#[test]
fn autodiff_layout_omits_qp_metadata_without_qp_layers() {
    let artifact = compile_module_composition_with_profile(
        &ModuleComposition {
            ordinary_programs: vec![composition_dag(
                vec![OperationTag::Value],
                vec![],
                vec![0],
                vec![u32::MAX],
                &[(0, "input")],
                &[(0, "output")],
            )],
            qp_programs: Vec::new(),
        },
        settings(),
        BytecodeProfile::Autodiff,
    )
    .expect("compile ordinary autodiff module");
    let module = artifact
        .view_autodiff()
        .expect("validated autodiff artifact");
    assert!(module.layout.qp.as_ref().is_none());
}

#[cfg(feature = "autodiff")]
#[test]
fn autodiff_layout_includes_one_plan_per_qp_layer() {
    let artifact = compile_module_composition_with_profile(
        &ModuleComposition {
            ordinary_programs: vec![composition_call(1, 1)],
            qp_programs: vec![composition_qp()],
        },
        settings(),
        BytecodeProfile::Autodiff,
    )
    .expect("compile QP autodiff module");
    let module = artifact
        .view_autodiff()
        .expect("validated autodiff artifact");
    let qp = module.layout.qp.as_ref().expect("QP derivative metadata");
    let qp_layer = module
        .module
        .executables
        .iter()
        .flat_map(|executable| match executable {
            coker_bytecode::ArchivedExecutable::Program(program) => {
                program.intermediate_layers.iter()
            }
        })
        .find_map(|layer| match layer {
            coker_bytecode::ArchivedLayer::Qp(layer) => Some(layer),
            _ => None,
        })
        .expect("QP layer");
    assert!(qp_layer.solver_plan.retained.as_ref().is_some());
    let qp_layers = module
        .module
        .executables
        .iter()
        .map(|executable| match executable {
            coker_bytecode::ArchivedExecutable::Program(program) => program,
        })
        .flat_map(|program| program.intermediate_layers.iter())
        .filter(|layer| matches!(layer, coker_bytecode::ArchivedLayer::Qp(_)))
        .count();
    assert_eq!(qp.plans.len(), qp_layers);
}
#[test]
fn module_composition_emits_public_entry_and_private_qp() {
    let artifact = compile_module_composition(
        &ModuleComposition {
            ordinary_programs: vec![composition_call(1, 1)],
            qp_programs: vec![composition_qp()],
        },
        settings(),
    )
    .unwrap();
    let module = artifact.view().unwrap();
    assert_eq!(module.programs().count(), 2);
    let (_, private) = module.programs().nth(1).unwrap();
    let qp_layer = qp_layer(private);
    assert_eq!(qp_layer.public_output_bindings.len(), 1);
    assert!(qp_layer.solver_plan.retained.as_ref().is_none());
    assert_eq!(
        private.output_specs()[0].workspace_offset.to_native(),
        qp_layer.public_output_bindings[0]
            .destination_offset
            .to_native()
    );
    assert_eq!(
        qp_layer.public_output_bindings[0].source_offset.to_native(),
        1
    );
    assert!(module
        .entry_program()
        .unwrap()
        .intermediate_layers()
        .iter()
        .any(|l| matches!(l, coker_bytecode::ArchivedLayer::Evaluate(_))));
}

#[test]
fn module_composition_executes_private_qp_call() {
    let artifact = compile_module_composition(
        &ModuleComposition {
            ordinary_programs: vec![composition_call(1, 1)],
            qp_programs: vec![composition_qp()],
        },
        settings(),
    )
    .unwrap();
    let mut workspace = runtime_workspace(artifact.view().unwrap().workspace.byte_len.to_native());
    let mut module = unsafe {
        coker_runtime::ModuleBuilder::from_bytes(artifact.as_bytes())
            .bind_workspace(workspace.as_mut_slice())
            .build()
    }
    .unwrap();
    let mut output = [0.0_f32];
    module.execute(&[2.0], &mut output).unwrap();
    assert!(output[0].abs() < 5.0e-4);
}
#[cfg(feature = "autodiff")]
#[test]
fn autodiff_vjp_propagates_public_qp_output_cotangents() {
    let (dag, declaration) = parameterized_square_fixture();
    let mut call = composition_call(1, 2);
    call.dimensions[0] = Dimension { rank: 1, start: 0 };
    let artifact = compile_module_composition_with_profile(
        &ModuleComposition {
            ordinary_programs: vec![call],
            qp_programs: vec![PrivateQpProgram {
                dag,
                declaration,
                direct_output_nodes: vec![1],
                settings: None,
            }],
        },
        settings(),
        BytecodeProfile::Autodiff,
    )
    .unwrap();
    let mut workspace = runtime_workspace(
        artifact
            .view_autodiff()
            .unwrap()
            .layout
            .byte_len
            .to_native(),
    );
    let mut module = unsafe {
        coker_runtime::ModuleBuilder::from_autodiff_bytes(artifact.as_bytes())
            .bind_workspace(workspace.as_mut_slice())
            .build()
    }
    .unwrap();
    let mut output = [0.0_f32; 2];
    module.retain_primal(&[2.0, -1.0], &mut output).unwrap();
    let mut input_cotangent = [0.0_f32; 2];
    module
        .vjp_cached_primal(&[1.0, 1.0], &mut input_cotangent)
        .unwrap();
    assert_eq!(output, [2.0, -1.0]);
    for value in input_cotangent {
        assert!((value - 1.0).abs() < 5.0e-4);
    }
}

#[test]
fn module_composition_emits_multi_output_evaluate_bindings() {
    let mut qp = composition_qp();
    qp.direct_output_nodes = vec![0, 0];
    let artifact = compile_module_composition(
        &ModuleComposition {
            ordinary_programs: vec![composition_call(1, 2)],
            qp_programs: vec![qp],
        },
        settings(),
    )
    .unwrap();
    let entry = artifact.view().unwrap().entry_program().unwrap();
    let call = entry
        .intermediate_layers()
        .iter()
        .find_map(|l| {
            if let coker_bytecode::ArchivedLayer::Evaluate(x) = l {
                Some(x)
            } else {
                None
            }
        })
        .unwrap();
    assert_eq!(call.output_bindings.len(), 2);
}

#[test]
fn module_composition_copies_repeated_qp_outputs_to_public_entry() {
    let mut entry = composition_dag(
        vec![
            OperationTag::Value,
            OperationTag::Evaluate,
            OperationTag::Value,
            OperationTag::Evaluate,
        ],
        vec![0, 0, 1, 2],
        vec![0, 1, 0, 1],
        vec![u32::MAX, 1, u32::MAX, 2],
        &[(0, "input")],
        &[(1, "left"), (3, "right")],
    );
    entry.dimensions[1] = Dimension { rank: 1, start: 0 };
    entry.dimensions[3] = Dimension { rank: 1, start: 0 };
    entry.shape_scalars = vec![2];
    let mut left = composition_qp();
    left.direct_output_nodes = vec![3, 0];
    let mut right = composition_qp();
    right.direct_output_nodes = vec![3, 0];
    let artifact = compile_module_composition(
        &ModuleComposition {
            ordinary_programs: vec![entry],
            qp_programs: vec![left, right],
        },
        settings(),
    )
    .unwrap();
    let mut workspace = runtime_workspace(artifact.view().unwrap().workspace.byte_len.to_native());
    let mut module = unsafe {
        coker_runtime::ModuleBuilder::from_bytes(artifact.as_bytes())
            .bind_workspace(workspace.as_mut_slice())
            .build()
    }
    .unwrap();
    let mut output = [0.0_f32; 4];
    module.execute(&[2.0], &mut output).unwrap();
    assert_eq!(output, [2.0, 0.0, 2.0, 0.0]);
    module.execute(&[-1.0], &mut output).unwrap();
    assert_eq!(output, [-1.0, 0.0, -1.0, 0.0]);
}

fn affine_parameterized_square_fixture(offset: f64) -> (TypedDag, MathematicalProgramDeclaration) {
    let dag = dag_with_constants(
        &[
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Add, &[0, 2], &[1]),
            (OperationTag::Sub, &[1, 3], &[1]),
            (OperationTag::Dot, &[4, 4], &[]),
        ],
        &[(0, "target"), (1, "x")],
        &[(5, "cost")],
        &[(2, &[offset], &[1])],
    );
    (
        dag,
        MathematicalProgramDeclaration {
            decision_inputs: vec![1],
            parameter_inputs: vec![0],
            cost_output: "cost".into(),
            constraint_metadata: Vec::new(),
        },
    )
}
#[test]
fn module_composition_executes_two_parameterized_private_qps_repeatedly() {
    let mut entry = composition_dag(
        vec![
            OperationTag::Value,
            OperationTag::Evaluate,
            OperationTag::Value,
            OperationTag::Evaluate,
        ],
        vec![0, 0, 1, 2],
        vec![0, 1, 0, 1],
        vec![u32::MAX, 1, u32::MAX, 2],
        &[(0, "target")],
        &[(1, "left"), (3, "right")],
    );
    entry.dimensions[0] = Dimension { rank: 0, start: 0 };
    entry.dimensions[1] = Dimension { rank: 1, start: 0 };
    entry.dimensions[3] = Dimension { rank: 1, start: 0 };
    entry.shape_scalars = vec![2];
    let (left_dag, left_declaration) = affine_parameterized_square_fixture(-1.0);
    let (right_dag, right_declaration) = affine_parameterized_square_fixture(2.0);
    let left_qp = PrivateQpProgram {
        dag: left_dag,
        declaration: left_declaration,
        direct_output_nodes: vec![5, 1],
        settings: None,
    };
    let right_qp = PrivateQpProgram {
        dag: right_dag,
        declaration: right_declaration,
        direct_output_nodes: vec![5, 1],
        settings: None,
    };
    let artifact = compile_module_composition(
        &ModuleComposition {
            ordinary_programs: vec![entry],
            qp_programs: vec![left_qp, right_qp],
        },
        settings(),
    )
    .unwrap();
    let view = artifact.view().unwrap();
    for (private_index, expected_q) in [(1, 2.0), (2, -4.0)] {
        let (_, private) = view.programs().nth(private_index).unwrap();
        assert_eq!(
            qp_layer(private)
                .coefficients
                .q
                .iter()
                .map(|value| value.to_native())
                .collect::<Vec<_>>(),
            vec![expected_q]
        );
    }
    let mut workspace = runtime_workspace(view.workspace.byte_len.to_native());
    let mut module = unsafe {
        coker_runtime::ModuleBuilder::from_bytes(artifact.as_bytes())
            .bind_workspace(workspace.as_mut_slice())
            .build()
    }
    .unwrap();
    let mut output = [0.0_f32; 4];
    for (target, expected) in [(3.0, [0.0, 2.0, 0.0, 5.0]), (-1.0, [0.0, -2.0, 0.0, 1.0])] {
        module.execute(&[target], &mut output).unwrap();
        for (actual, expected) in output.iter().zip(expected) {
            assert!(
                (*actual - expected).abs() <= 5.0e-4,
                "{actual} differs from {expected}"
            );
        }
    }
}
