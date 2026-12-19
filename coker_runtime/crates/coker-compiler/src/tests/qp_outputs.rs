use super::*;
use crate::symbolic_qp::{ConstraintOutputMetadata, ConstraintSide};

fn constrained_parameterized_vector_qp_fixture() -> (TypedDag, MathematicalProgramDeclaration) {
    let dag = dag_with_constants(
        &[
            (OperationTag::Value, &[], &[2]),
            (OperationTag::Value, &[], &[2]),
            (OperationTag::Sub, &[1, 0], &[2]),
            (OperationTag::Dot, &[2, 2], &[]),
            (OperationTag::Value, &[], &[2]),
            (OperationTag::Value, &[], &[2]),
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Dot, &[1, 4], &[]),
            (OperationTag::Dot, &[1, 5], &[]),
            (OperationTag::Dot, &[0, 4], &[]),
            (OperationTag::Dot, &[0, 5], &[]),
            (OperationTag::Mul, &[7, 9], &[]),
            (OperationTag::Mul, &[8, 10], &[]),
            (OperationTag::Add, &[11, 6], &[]),
            (OperationTag::Sub, &[6, 11], &[]),
            (OperationTag::Add, &[12, 6], &[]),
            (OperationTag::Sub, &[6, 12], &[]),
        ],
        &[(0, "target"), (1, "x")],
        &[
            (3, "cost"),
            (13, "x0_lower"),
            (14, "x0_upper"),
            (15, "x1_lower"),
            (16, "x1_upper"),
        ],
        &[
            (4, &[1.0, 0.0], &[2]),
            (5, &[0.0, 1.0], &[2]),
            (6, &[-1.0], &[1]),
        ],
    );
    (
        dag,
        MathematicalProgramDeclaration {
            decision_inputs: vec![1],
            parameter_inputs: vec![0],
            cost_output: "cost".into(),
            constraint_metadata: [
                ("x0_lower", 0),
                ("x0_upper", 0),
                ("x1_lower", 1),
                ("x1_upper", 1),
            ]
            .into_iter()
            .map(|(label, constraint_index)| ConstraintOutputMetadata {
                label: label.into(),
                constraint_index,
                row: 0,
                side: ConstraintSide::Upper,
            })
            .collect(),
        },
    )
}

#[test]
fn vector_qp_output_binding_preserves_full_decision_width() {
    let (dag, declaration) = parameterized_square_fixture();
    let qp = PrivateQpProgram {
        dag,
        declaration,
        direct_output_nodes: vec![1],
        settings: None,
    };
    let mut entry = composition_call(1, 2);
    entry.dimensions[0] = Dimension { rank: 1, start: 0 };
    entry.shape_scalars = vec![2];

    let artifact = compile_module_composition(
        &ModuleComposition {
            ordinary_programs: vec![entry],
            qp_programs: vec![qp],
        },
        settings(),
    )
    .expect("compile vector-output QP");
    let module = artifact.view().expect("validated artifact");
    let (_, private) = module.programs().nth(1).expect("private QP");
    let qp_layer = qp_layer(private);
    assert_eq!(private.output_specs()[0].length.to_native(), 2);
    assert_eq!(qp_layer.public_output_bindings.len(), 2);
    assert_eq!(
        qp_layer
            .public_output_bindings
            .iter()
            .map(|binding| binding.source_offset.to_native())
            .collect::<Vec<_>>(),
        vec![1, 2]
    );

    let mut workspace = runtime_workspace(module.workspace.byte_len.to_native());
    let mut runtime = unsafe {
        coker_runtime::ModuleBuilder::from_bytes(artifact.as_bytes())
            .bind_workspace(workspace.as_mut_slice())
            .build()
    }
    .expect("bound module");
    let mut output = [0.0_f32; 2];
    runtime
        .execute(&[3.0, -1.0], &mut output)
        .expect("execute vector-output QP");
    assert!((output[0] - 3.0).abs() <= 5.0e-4);
    assert!((output[1] + 1.0).abs() <= 5.0e-4);
}
#[test]
fn compiled_vector_qp_matches_direct_solution_and_hard_rows() {
    let (dag, declaration) = constrained_parameterized_vector_qp_fixture();
    let direct_artifact =
        compile_mathematical_program(&dag, &declaration, settings()).expect("compile direct QP");
    let direct_module = direct_artifact.view().expect("validate direct artifact");
    let mut direct_workspace = runtime_workspace(direct_module.workspace.byte_len.to_native());
    let mut direct_runtime = unsafe {
        coker_runtime::ModuleBuilder::from_bytes(direct_artifact.as_bytes())
            .bind_workspace(direct_workspace.as_mut_slice())
            .build()
    }
    .expect("bind direct QP");
    let direct_qp_layer = qp_layer(direct_module.entry_program().unwrap());
    assert!(
        direct_qp_layer
            .coefficients
            .h
            .iter()
            .all(|value| value.to_native().is_finite()),
        "canonical G RHS must be finite"
    );

    let mut entry = composition_call(1, 2);
    entry.dimensions[0] = Dimension { rank: 1, start: 0 };
    entry.shape_scalars = vec![2];

    let compiled_artifact = compile_module_composition(
        &ModuleComposition {
            ordinary_programs: vec![entry],
            qp_programs: vec![PrivateQpProgram {
                dag,
                declaration,
                direct_output_nodes: vec![1],
                settings: None,
            }],
        },
        settings(),
    )
    .expect("compile composed QP");
    let compiled_module = compiled_artifact
        .view()
        .expect("validate composed artifact");
    let mut compiled_workspace = runtime_workspace(compiled_module.workspace.byte_len.to_native());
    let mut compiled_runtime = unsafe {
        coker_runtime::ModuleBuilder::from_bytes(compiled_artifact.as_bytes())
            .bind_workspace(compiled_workspace.as_mut_slice())
            .build()
    }
    .expect("bind composed QP");

    let target = [0.5_f32, -0.25];
    let mut direct_output = [0.0_f32; 3];
    direct_runtime
        .execute(&target, &mut direct_output)
        .expect("execute direct QP");
    let mut compiled_output = [0.0_f32; 2];
    compiled_runtime
        .execute(&target, &mut compiled_output)
        .expect("execute composed QP");

    for (compiled, direct) in compiled_output.iter().zip(&direct_output[1..]) {
        assert!(
            (compiled - direct).abs() < 1.0e-4,
            "composed decision {compiled} differs from direct decision {direct}"
        );
    }
    for (&coefficient, &value) in target.iter().zip(&compiled_output) {
        let row_value = coefficient * value;
        assert!(
            (-1.0 - 1.0e-4..=1.0 + 1.0e-4).contains(&row_value),
            "accepted QP row {row_value} violates its finite hard bounds"
        );
    }
}
#[test]
fn compiled_single_lower_bound_solves_from_archive() {
    let dag = dag_with_constants(
        &[
            (OperationTag::Value, &[], &[2]),
            (OperationTag::Value, &[], &[2]),
            (OperationTag::Sub, &[1, 0], &[2]),
            (OperationTag::Dot, &[2, 2], &[]),
            (OperationTag::Value, &[], &[2]),
            (OperationTag::Dot, &[1, 4], &[]),
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Sub, &[6, 5], &[]),
        ],
        &[(0, "target"), (1, "x")],
        &[(3, "cost"), (7, "bound")],
        &[(4, &[1.0, 0.0], &[2]), (6, &[1.5], &[1])],
    );
    let declaration = MathematicalProgramDeclaration {
        decision_inputs: vec![1],
        parameter_inputs: vec![0],
        cost_output: "cost".into(),
        constraint_metadata: vec![ConstraintOutputMetadata {
            label: "bound".into(),
            constraint_index: 0,
            row: 0,
            side: ConstraintSide::Upper,
        }],
    };
    let artifact = compile_mathematical_program(&dag, &declaration, settings()).unwrap();
    let module = artifact.view().unwrap();
    let mut workspace = runtime_workspace(module.workspace.byte_len.to_native());
    let mut runtime = unsafe {
        coker_runtime::ModuleBuilder::from_bytes(artifact.as_bytes())
            .bind_workspace(workspace.as_mut_slice())
            .build()
            .unwrap()
    };
    let mut output = [0.0; 3];
    runtime.execute(&[0.0, -1.0], &mut output).unwrap();
    assert!((output[0] - 2.25).abs() < 1.0e-3);
    assert!((output[1] - 1.5).abs() < 1.0e-3);
}

#[cfg(feature = "autodiff")]
#[test]
fn compiled_qp_jvp_dispatch_matches_analytic_derivative() {
    let (dag, declaration) = constrained_parameterized_vector_qp_fixture();
    let artifact = crate::compile_module_composition_with_profile(
        &ModuleComposition {
            ordinary_programs: {
                let mut entry = composition_call(1, 2);
                entry.dimensions[0] = Dimension { rank: 1, start: 0 };
                entry.shape_scalars = vec![2];
                vec![entry]
            },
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
    .expect("compile autodiff QP");
    let view = artifact
        .view_autodiff()
        .expect("validate autodiff QP artifact");
    let mut workspace = runtime_workspace(view.layout.byte_len.to_native());
    let mut runtime = unsafe {
        coker_runtime::ModuleBuilder::from_autodiff_bytes(artifact.as_bytes())
            .bind_workspace(workspace.as_mut_slice())
            .build()
    }
    .expect("bind autodiff QP");
    let mut output = [0.0_f32; 2];
    let mut tangent = [0.0_f32; 2];
    runtime
        .jvp(&[2.0, -0.25], &[1.0, 0.0], &mut output, &mut tangent)
        .expect("execute QP JVP");
    assert!((output[0] - 0.5).abs() < 2.0e-4);
    assert!((output[1] + 0.25).abs() < 2.0e-4);
    assert!((tangent[0] + 0.25).abs() < 2.0e-4);
    // The second decision is unconstrained and its target tangent is zero.
    assert!(tangent[1].abs() < 2.0e-4);
}
