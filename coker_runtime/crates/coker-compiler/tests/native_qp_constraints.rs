use coker_bytecode::{CompiledArtifact, EmbeddedQpSettings};
use coker_compiler::typed_dag::{Builder, BuilderCapacities, OperationTag, TypedDag};
use coker_compiler::{
    canonicalise_qp, compile_mathematical_program_profiled, compile_module_composition,
    CanonicalQp, ConstraintSourceSide, ModuleComposition, QpBoundSource, QpConstraintSource,
};
use coker_runtime::Module;
#[path = "support/artifact.rs"]
mod artifact_support;
use artifact_support::{execute, qp_layer, workspace};

fn source(shape: &[u32]) -> (TypedDag, u32) {
    let mut builder = Builder::new(BuilderCapacities {
        nodes: 3,
        operands: 0,
        constants: 0,
        scalars: shape.len(),
        inputs: 3,
        outputs: 0,
        calls: 0,
    });
    for (node, label, node_shape) in [
        (0, "decision", shape),
        (1, "p", &[][..]),
        (2, "unused", &[][..]),
    ] {
        builder
            .push_node(node, OperationTag::Value as u8, &[], node_shape, None, None)
            .unwrap();
        builder.push_input(label.into(), node).unwrap();
    }
    let mut dag = builder.finish_tape().unwrap();
    let flat = dag.append_flatten(0).unwrap();
    let cost = dag
        .append_scalar_operation(OperationTag::Dot, &[flat, flat])
        .unwrap();
    (dag, cost)
}

fn canonical(dag: TypedDag, cost: u32, constraints: Vec<QpConstraintSource>) -> CanonicalQp {
    canonicalise_qp(dag, vec![0], vec![2, 1], cost, constraints).unwrap()
}

fn bounded(residual: u32, lower: &[f64], upper: &[f64]) -> QpConstraintSource {
    QpConstraintSource::Bounded {
        residual,
        lower: QpBoundSource::Literal(lower.to_vec()),
        upper: QpBoundSource::Literal(upper.to_vec()),
    }
}

fn residuals(qp: &CanonicalQp, inputs: &[f32]) -> Vec<f32> {
    let artifact = compile_module_composition(
        &ModuleComposition {
            ordinary_programs: vec![qp.dag.clone()],
            qp_programs: Vec::new(),
        },
        EmbeddedQpSettings::default(),
    )
    .unwrap();
    execute(&artifact, inputs, qp.rows.len() + 1)
}

fn compile(qp: &CanonicalQp) -> CompiledArtifact {
    compile_mathematical_program_profiled(&qp.dag, &qp.declaration, EmbeddedQpSettings::default())
        .unwrap()
        .0
}

#[test]
fn mixed_tensor_rows_have_correct_c_order_signs_offsets_and_stable_role_partition() {
    let (dag, cost) = source(&[2, 2]);
    let original = dag.clone();
    let qp = canonical(
        dag,
        cost,
        vec![
            bounded(
                0,
                &[1.0, -2.0, f64::NEG_INFINITY, 4.0],
                &[1.0, 8.0, 9.0, f64::INFINITY],
            ),
            bounded(0, &[-10.0], &[10.0]),
        ],
    );
    assert_eq!(qp.constraint_row_offsets, [0, 5, 13]);
    let origins = qp
        .rows
        .iter()
        .map(|row| (row.constraint_index, row.row, row.side))
        .collect::<Vec<_>>();
    assert_eq!(
        &origins[..5],
        &[
            (0, 0, ConstraintSourceSide::Equality),
            (0, 1, ConstraintSourceSide::Lower),
            (0, 3, ConstraintSourceSide::Lower),
            (0, 1, ConstraintSourceSide::Upper),
            (0, 2, ConstraintSourceSide::Upper)
        ]
    );
    assert_eq!(
        residuals(&qp, &[1.0, 3.0, 5.0, 7.0, 0.0, 0.0]),
        [84.0, 0.0, -5.0, -3.0, -5.0, -4.0, -11.0, -13.0, -15.0, -17.0, -9.0, -7.0, -5.0, -3.0]
    );
    let symbolic = qp.declaration.symbolic_module(&qp.dag).unwrap();
    let labels = symbolic
        .outputs
        .iter()
        .skip(1)
        .map(|row| row.label.as_str())
        .collect::<Vec<_>>();
    assert_eq!(
        labels,
        qp.rows
            .iter()
            .map(|row| row.label.as_str())
            .collect::<Vec<_>>()
    );
    // Original nodes and packed source operand/constant storage are untouched.
    assert_eq!(
        &qp.dag.operations[..original.operations.len()],
        original.operations
    );
    assert_eq!(
        &qp.dag.operand_indices[..original.operand_indices.len()],
        original.operand_indices
    );
    assert_eq!(
        &qp.dag.dimensions[..original.dimensions.len()],
        original.dimensions
    );
    assert_eq!(
        &qp.dag.mappings[..original.mappings.len()],
        original.mappings
    );
    assert_eq!(qp.declaration.parameter_inputs, [2, 1]);
}

#[test]
fn static_canonical_coefficients_preserve_lower_then_upper_physical_order() {
    let (dag, cost) = source(&[2]);
    let qp = canonical(
        dag,
        cost,
        vec![
            bounded(0, &[-2.0, -3.0], &[4.0, 5.0]),
            bounded(0, &[1.0, 2.0], &[1.0, 2.0]),
        ],
    );
    let layer = qp_layer(&compile(&qp));
    assert_eq!(layer.e_pattern.indptr, [0, 1, 2]);
    assert_eq!(layer.e_pattern.indices, [0, 1]);
    assert_eq!(layer.coefficients.e, [1.0, 1.0]);
    assert_eq!(layer.coefficients.d, [1.0, 2.0]);
    assert_eq!(layer.g_pattern.indptr, [0, 2, 4]);
    assert_eq!(layer.g_pattern.indices, [0, 2, 1, 3]);
    assert_eq!(layer.coefficients.g, [-1.0, 1.0, -1.0, 1.0]);
    assert_eq!(layer.coefficients.h, [2.0, 3.0, 4.0, 5.0]);
    assert_eq!(layer.coefficients.q, [0.0, 0.0]);
    assert_eq!(layer.coefficients.p, [2.0, 2.0]);
    let symbolic = qp.declaration.symbolic_module(&qp.dag).unwrap();
    let order = symbolic
        .outputs
        .iter()
        .skip(1)
        .map(|row| row.label.as_str())
        .collect::<Vec<_>>();
    assert_eq!(
        order,
        qp.rows[4..]
            .iter()
            .chain(&qp.rows[..4])
            .map(|row| row.label.as_str())
            .collect::<Vec<_>>()
    );
}

#[test]
fn arbitrary_rank_scalar_bounds_and_equal_flat_width_symbolic_bounds_use_c_order() {
    let (mut dag, cost) = source(&[2, 1, 2]);
    let bound = dag.append_vector_constant(&[10.0, 20.0, 30.0, 40.0]);
    let qp = canonical(
        dag,
        cost,
        vec![QpConstraintSource::Bounded {
            residual: 0,
            lower: QpBoundSource::Literal(vec![-1.0]),
            upper: QpBoundSource::Node(bound),
        }],
    );
    assert_eq!(
        residuals(&qp, &[2.0, 3.0, 5.0, 7.0, 0.0, 0.0]),
        [87.0, -3.0, -4.0, -6.0, -8.0, -8.0, -17.0, -25.0, -33.0]
    );
}

#[test]
fn integer_valued_bound_is_numeric_data_and_scalar_decision_is_supported() {
    let (dag, cost) = source(&[]);
    let qp = canonical(dag, cost, vec![bounded(0, &[1.0], &[2.0])]);
    assert_eq!(residuals(&qp, &[1.5, 100.0, 200.0]), [2.25, -0.5, -0.5]);
    let solved = execute(&compile(&qp), &[200.0, 100.0], 2);
    assert!((solved[1] - 1.0).abs() < 2e-4);
}

#[test]
fn comparisons_are_exact_equalities_strict_zero_and_nonstrict_epsilon() {
    let (mut dag, cost) = source(&[]);
    let zero = dag.append_scalar_constant(0.0);
    let qp = canonical(
        dag,
        cost,
        vec![
            QpConstraintSource::Comparison {
                lhs: 0,
                rhs: zero,
                equality: true,
                strict: false,
            },
            QpConstraintSource::Comparison {
                lhs: 0,
                rhs: zero,
                equality: false,
                strict: true,
            },
            QpConstraintSource::Comparison {
                lhs: 0,
                rhs: zero,
                equality: false,
                strict: false,
            },
        ],
    );
    let values = residuals(&qp, &[0.0, 0.0, 0.0]);
    assert_eq!(values[..3], [0.0, 0.0, 0.0]);
    assert!((values[3] + 1e-9).abs() < 1e-15);
    assert_eq!(residuals(&qp, &[2.0, 0.0, 0.0])[1..3], [-2.0, 2.0]);
    assert_eq!(
        qp.rows.iter().map(|row| row.side).collect::<Vec<_>>(),
        [
            ConstraintSourceSide::Equality,
            ConstraintSourceSide::Lower,
            ConstraintSourceSide::Lower
        ]
    );
}

#[test]
fn literal_comparison_infinities_obey_direction_without_inf_arithmetic() {
    for (value, literal_on_left, valid) in [
        (f64::INFINITY, false, true),
        (f64::NEG_INFINITY, true, true),
        (f64::INFINITY, true, false),
        (f64::NEG_INFINITY, false, false),
        (f64::NAN, true, false),
    ] {
        let (mut dag, cost) = source(&[]);
        let literal = dag.append_scalar_constant(value);
        let result = canonicalise_qp(
            dag,
            vec![0],
            vec![1, 2],
            cost,
            vec![QpConstraintSource::Comparison {
                lhs: if literal_on_left { literal } else { 0 },
                rhs: if literal_on_left { 0 } else { literal },
                equality: false,
                strict: false,
            }],
        );
        if valid {
            let qp = result.unwrap();
            assert!(qp.rows.is_empty());
            assert_eq!(residuals(&qp, &[3.0, 0.0, 0.0]), [9.0]);
        } else {
            assert!(matches!(
                result,
                Err(coker_compiler::CompileError::InvalidQpSource { .. })
            ));
        }
    }
    let (mut dag, cost) = source(&[]);
    let infinity = dag.append_scalar_constant(f64::INFINITY);
    assert!(canonicalise_qp(
        dag,
        vec![0],
        vec![1, 2],
        cost,
        vec![QpConstraintSource::Comparison {
            lhs: 0,
            rhs: infinity,
            equality: true,
            strict: false,
        }]
    )
    .is_err());
}

#[test]
fn symbolic_identity_is_exact_but_distinct_algebraically_equal_bounds_stay_inequalities() {
    let (mut dag, cost) = source(&[]);
    let zero = dag.append_scalar_constant(0.0);
    let other = dag
        .append_scalar_operation(OperationTag::Add, &[1, zero])
        .unwrap();
    let qp = canonical(
        dag,
        cost,
        vec![
            QpConstraintSource::Bounded {
                residual: 0,
                lower: QpBoundSource::Node(1),
                upper: QpBoundSource::Node(1),
            },
            QpConstraintSource::Bounded {
                residual: 0,
                lower: QpBoundSource::Node(1),
                upper: QpBoundSource::Node(other),
            },
        ],
    );
    assert_eq!(
        qp.rows.iter().map(|row| row.side).collect::<Vec<_>>(),
        [
            ConstraintSourceSide::Equality,
            ConstraintSourceSide::Lower,
            ConstraintSourceSide::Upper
        ]
    );
    assert_eq!(residuals(&qp, &[5.0, 2.0, 0.0]), [25.0, 3.0, -3.0, 3.0]);
}

#[test]
fn nonlinear_parameter_bound_changes_the_actual_native_solution() {
    let (mut dag, cost) = source(&[]);
    let nonlinear = dag
        .append_scalar_operation(OperationTag::Exp, &[1])
        .unwrap();
    let qp = canonical(
        dag,
        cost,
        vec![QpConstraintSource::Bounded {
            residual: 0,
            lower: QpBoundSource::Node(nonlinear),
            upper: QpBoundSource::Literal(vec![f64::INFINITY]),
        }],
    );
    let artifact = compile(&qp);
    for (p, expected) in [(0.0, 1.0), (2.0_f32.ln(), 2.0)] {
        // Explicit declaration order is unused parameter first, then p.
        let solved = execute(&artifact, &[123.0, p], 2);
        assert!((solved[1] - expected).abs() < 3e-4, "{solved:?}");
        assert!((solved[0] - expected * expected).abs() < 1e-3, "{solved:?}");
    }
}

#[test]
fn invalid_literal_bounds_and_bound_widths_are_rejected() {
    for (lower, upper) in [
        (vec![f64::NAN], vec![2.0]),
        (vec![0.0], vec![f64::NAN]),
        (vec![f64::INFINITY], vec![f64::INFINITY]),
        (vec![f64::NEG_INFINITY], vec![f64::NEG_INFINITY]),
        (vec![3.0], vec![2.0]),
        (vec![], vec![2.0]),
        (vec![0.0, 1.0, 2.0], vec![4.0]),
    ] {
        let (dag, cost) = source(&[2]);
        assert!(matches!(
            canonicalise_qp(
                dag,
                vec![0],
                vec![1, 2],
                cost,
                vec![bounded(0, &lower, &upper)],
            ),
            Err(coker_compiler::CompileError::InvalidQpSource { .. })
        ));
    }
    let (dag, cost) = source(&[2]);
    let qp = canonical(
        dag,
        cost,
        vec![bounded(0, &[f64::NEG_INFINITY], &[f64::INFINITY])],
    );
    assert!(qp.rows.is_empty());
    assert_eq!(qp.constraint_row_offsets, [0, 0]);
}

#[test]
fn decision_dependent_bounds_are_rejected_before_same_node_or_cancellation() {
    for cancel in [false, true] {
        let (mut dag, cost) = source(&[]);
        let bound = if cancel {
            dag.append_scalar_operation(OperationTag::Sub, &[0, 0])
                .unwrap()
        } else {
            0
        };
        assert!(matches!(
            canonicalise_qp(
                dag,
                vec![0],
                vec![1, 2],
                cost,
                vec![QpConstraintSource::Bounded {
                    residual: 0,
                    lower: QpBoundSource::Node(bound),
                    upper: QpBoundSource::Node(bound),
                }],
            ),
            Err(coker_compiler::CompileError::InvalidQpSource { .. })
        ));
    }
}

#[test]
fn malformed_cost_classifications_indices_shapes_and_nonquadratic_sources_reject() {
    let (dag, cost) = source(&[2]);
    for (decisions, parameters) in [
        (vec![0, 0], vec![1, 2]),
        (vec![0], vec![1, 1, 2]),
        (vec![0], vec![1]),
        (vec![0, 1], vec![1, 2]),
        (vec![cost], vec![1, 2]),
    ] {
        assert!(canonicalise_qp(dag.clone(), decisions, parameters, cost, vec![]).is_err());
    }
    assert!(canonicalise_qp(dag.clone(), vec![0], vec![1, 2], 0, vec![]).is_err());
    assert!(canonicalise_qp(dag.clone(), vec![0], vec![1, 2], u32::MAX, vec![]).is_err());
    assert!(canonicalise_qp(
        dag.clone(),
        vec![0],
        vec![1, 2],
        cost,
        vec![bounded(u32::MAX, &[0.0], &[1.0])],
    )
    .is_err());
    let mut malformed = dag.clone();
    malformed.dimensions[0].start = u32::MAX;
    assert!(canonicalise_qp(malformed, vec![0], vec![1, 2], cost, vec![]).is_err());
    let mut malformed = dag;
    malformed.operand_indices[0] = u32::MAX;
    assert!(canonicalise_qp(malformed, vec![0], vec![1, 2], cost, vec![]).is_err());
    let (mut dag, _) = source(&[]);
    let square = dag
        .append_scalar_operation(OperationTag::Mul, &[0, 0])
        .unwrap();
    let cubic = dag
        .append_scalar_operation(OperationTag::Mul, &[square, 0])
        .unwrap();
    assert!(canonicalise_qp(dag.clone(), vec![0], vec![1, 2], cubic, vec![]).is_err());
    assert!(canonicalise_qp(
        dag,
        vec![0],
        vec![1, 2],
        square,
        vec![bounded(square, &[0.0], &[1.0])]
    )
    .is_err());
}

#[test]
fn declared_unused_decision_coordinates_remain_in_the_canonical_problem() {
    let (mut dag, _) = source(&[2]);
    let component = dag
        .append_shaped_operation(OperationTag::Neg, &[0], &[])
        .unwrap();
    dag.mappings[component as usize] =
        Some(coker_compiler::typed_dag::StaticMapping::Select { indices: vec![0] });
    let cost = dag
        .append_scalar_operation(OperationTag::Mul, &[component, component])
        .unwrap();
    let qp = canonical(dag, cost, vec![]);
    let artifact = compile(&qp);
    let solution = execute(&artifact, &[0.0, 0.0], 3);
    assert!(solution.iter().all(|value| value.abs() < 1e-6));
}

#[test]
fn unused_declared_inputs_and_reordered_decisions_keep_the_public_vector_layout() {
    let (mut dag, _) = source(&[]);
    let delta = dag
        .append_scalar_operation(OperationTag::Sub, &[0, 1])
        .unwrap();
    let cost = dag
        .append_scalar_operation(OperationTag::Mul, &[delta, delta])
        .unwrap();
    let qp = canonicalise_qp(dag, vec![2, 0], vec![1], cost, vec![]).unwrap();
    assert_eq!(qp.declaration.decision_inputs, [2, 0]);
    assert_eq!(
        qp.dag
            .inputs
            .iter()
            .map(|input| input.node)
            .collect::<Vec<_>>(),
        [0, 1, 2]
    );
    let solution = execute(&compile(&qp), &[3.0], 3);
    assert!(solution[1].is_finite());
    assert!((solution[2] - 3.0).abs() < 2e-4, "{solution:?}");
}

#[test]
fn comparison_affine_decisions_on_both_sides_and_scalar_tensor_broadcast_are_native() {
    let (mut dag, cost) = source(&[2, 1]);
    let first = dag
        .append_shaped_operation(OperationTag::Neg, &[0], &[])
        .unwrap();
    dag.mappings[first as usize] =
        Some(coker_compiler::typed_dag::StaticMapping::Select { indices: vec![0] });
    let second = dag
        .append_shaped_operation(OperationTag::Neg, &[0], &[])
        .unwrap();
    dag.mappings[second as usize] =
        Some(coker_compiler::typed_dag::StaticMapping::Select { indices: vec![1] });
    let qp = canonical(
        dag,
        cost,
        vec![
            QpConstraintSource::Comparison {
                lhs: first,
                rhs: second,
                equality: true,
                strict: false,
            },
            QpConstraintSource::Comparison {
                lhs: 0,
                rhs: 1,
                equality: false,
                strict: true,
            },
        ],
    );
    assert_eq!(
        residuals(&qp, &[3.0, 5.0, 7.0, 0.0]),
        [34.0, 2.0, -4.0, -2.0]
    );
    assert_eq!(
        qp.rows
            .iter()
            .map(|row| (row.constraint_index, row.row))
            .collect::<Vec<_>>(),
        [(0, 0), (1, 0), (1, 1)]
    );
}

#[test]
fn invalid_source_ids_cannot_alias_newly_appended_canonical_nodes() {
    let (mut dag, _) = source(&[]);
    let constant = dag.append_vector_constant(&[1.0]);
    let invalid_node = dag.operations.len() as u32;
    for constraint in [
        bounded(invalid_node, &[0.0], &[2.0]),
        QpConstraintSource::Comparison {
            lhs: 0,
            rhs: invalid_node,
            equality: false,
            strict: false,
        },
        QpConstraintSource::Bounded {
            residual: 0,
            lower: QpBoundSource::Node(invalid_node),
            upper: QpBoundSource::Literal(vec![2.0]),
        },
    ] {
        // The one-element cost requires a new scalar selector at invalid_node.
        assert!(matches!(
            canonicalise_qp(dag.clone(), vec![0], vec![1, 2], constant, vec![constraint]),
            Err(coker_compiler::CompileError::InvalidQpSource { .. })
        ));
    }
}

#[test]
fn pure_equalities_preserve_empty_g_and_solve_natively() {
    let (dag, cost) = source(&[2]);
    let qp = canonical(dag, cost, vec![bounded(0, &[1.0, -2.0], &[1.0, -2.0])]);
    let artifact = compile(&qp);
    let layer = qp_layer(&artifact);
    assert_eq!((layer.e_pattern.nrows, layer.e_pattern.ncols), (2, 2));
    assert_eq!((layer.g_pattern.nrows, layer.g_pattern.ncols), (0, 2));
    assert_eq!(layer.g_pattern.indptr, [0, 0, 0]);
    assert!(layer.g_pattern.indices.is_empty());
    assert!(layer.coefficients.g.is_empty());
    assert!(layer.coefficients.h.is_empty());
    let solved = execute(&artifact, &[0.0, 0.0], 3);
    for (actual, expected) in solved.iter().zip([5.0, 1.0, -2.0]) {
        assert!((actual - expected).abs() < 3e-4, "{solved:?}");
    }
}

#[test]
fn constant_affine_rows_keep_zero_matrices_and_consumer_feasibility() {
    for equality in [false, true] {
        for feasible in [true, false] {
            let (mut dag, cost) = source(&[]);
            let constant = dag.append_scalar_constant(if feasible { 0.0 } else { 1.0 });
            let qp = canonical(
                dag,
                cost,
                vec![bounded(
                    constant,
                    &[if equality { 0.0 } else { f64::NEG_INFINITY }],
                    &[0.0],
                )],
            );
            let artifact = compile(&qp);
            let layer = qp_layer(&artifact);
            assert_eq!(
                (layer.e_pattern.nrows, layer.e_pattern.ncols),
                (u32::from(equality), 1)
            );
            assert_eq!(
                (layer.g_pattern.nrows, layer.g_pattern.ncols),
                (u32::from(!equality), 1)
            );
            assert_eq!(layer.e_pattern.indptr, [0, 0]);
            assert_eq!(layer.g_pattern.indptr, [0, 0]);
            assert!(layer.e_pattern.indices.is_empty());
            assert!(layer.g_pattern.indices.is_empty());
            assert!(layer.coefficients.e.is_empty());
            assert!(layer.coefficients.g.is_empty());
            assert_eq!(layer.coefficients.d.len(), usize::from(equality));
            assert_eq!(layer.coefficients.h.len(), usize::from(!equality));
            let mut workspace = workspace(&artifact);
            let mut module =
                Module::from_validated(artifact.validated(), workspace.as_mut_slice()).unwrap();
            let mut output = [91.0; 2];
            let mut records = [coker_runtime::QpDiagnostic::default(); 1];
            let report = module
                .execute_diagnosed(&[0.0, 0.0], &mut output, &mut records)
                .unwrap();
            assert_eq!(
                report.qp_status,
                if feasible {
                    coker_qp::QpSolveStatus::Solved
                } else {
                    coker_qp::QpSolveStatus::PrimalInfeasible
                }
            );
            assert_eq!(report.output_valid, feasible);
            if feasible {
                assert!(output.iter().all(|value| value.abs() < 3e-4));
            } else {
                assert!(records[0].certificate.as_ref().unwrap().valid);
                assert!(!records[0].output_valid);
                // Diagnosed execution may expose diagnostic iterates. Only
                // strict execution promises not to publish invalid outputs.
                module.reset().unwrap();
                output.fill(91.0);
                assert!(matches!(
                    module.execute(&[0.0, 0.0], &mut output),
                    Err(coker_runtime::ExecuteError::QpOutcome { failure })
                        if failure.first_failure.status == coker_qp::QpSolveStatus::PrimalInfeasible
                ));
                assert_eq!(output, [91.0; 2]);
            }
        }
    }
}
