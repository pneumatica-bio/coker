use coker_bytecode::EmbeddedQpSettings;
use coker_compiler::typed_dag::{
    mapping_indices, Builder, BuilderCapacities, BuilderError, OperationTag, StaticMapping,
    TypedDag,
};
use coker_compiler::{
    compile_mathematical_program_profiled, compile_module_composition,
    MathematicalProgramDeclaration, ModuleComposition,
};
#[path = "support/artifact.rs"]
mod artifact_support;
use artifact_support::{execute, qp_layer};

fn selection(source_shape: &[u32], target_shape: &[u32], indices: Vec<u32>) -> TypedDag {
    let mut builder = Builder::new(BuilderCapacities {
        nodes: 2,
        operands: 1,
        constants: 0,
        scalars: source_shape.len() + target_shape.len(),
        inputs: 1,
        outputs: 1,
        calls: 0,
    });
    builder
        .push_node(0, OperationTag::Value as u8, &[], source_shape, None, None)
        .unwrap();
    builder.push_input("source".into(), 0).unwrap();
    builder
        .push_node(1, OperationTag::Neg as u8, &[0], target_shape, None, None)
        .unwrap();
    builder
        .push_mapping(1, StaticMapping::Select { indices })
        .unwrap();
    builder.push_output("selected".into(), 1).unwrap();
    builder.finish_tape().unwrap()
}

fn evaluate(dag: TypedDag, inputs: &[f32], expected: &[f32]) {
    let artifact = compile_module_composition(
        &ModuleComposition {
            ordinary_programs: vec![dag],
            qp_programs: Vec::new(),
        },
        EmbeddedQpSettings::default(),
    )
    .unwrap();
    assert_eq!(execute(&artifact, inputs, expected.len()), expected);
}

#[test]
fn tensor_selection_preserves_arbitrary_order_and_duplicate_positions() {
    evaluate(
        selection(&[2, 3], &[2, 2], vec![5, 0, 3, 3]),
        &[1.0, -2.0, 3.0, 4.0, 5.0, -6.0],
        &[-6.0, 1.0, 4.0, 4.0],
    );
}

#[test]
fn scalar_selection_repeats_into_tensor_without_negating_values() {
    evaluate(selection(&[], &[2, 2], vec![0; 4]), &[-3.5], &[-3.5; 4]);
}

#[test]
fn tensor_selection_can_return_one_scalar() {
    evaluate(
        selection(&[2, 3], &[], vec![4]),
        &[1.0, -2.0, 3.0, 4.0, 5.0, -6.0],
        &[5.0],
    );
}

#[test]
fn indexed_mapping_consumers_reject_invalid_count_bounds_and_arity() {
    for (source_shapes, target_shape, indices) in [
        (vec![vec![2, 3]], vec![2, 2], vec![0, 1, 2]),
        (vec![vec![2, 3]], vec![1], vec![6]),
        (vec![vec![]], vec![1], vec![1]),
        (vec![], vec![1], vec![0]),
        (vec![vec![2], vec![2]], vec![1], vec![0]),
        (vec![vec![0]], vec![1], vec![0]),
        (vec![vec![1]], vec![0], vec![]),
        (vec![vec![u32::MAX; 3]], vec![1], vec![0]),
        (vec![vec![1]], vec![u32::MAX; 3], vec![0]),
    ] {
        assert!(mapping_indices(
            &StaticMapping::Select { indices },
            &source_shapes,
            &target_shape,
        )
        .is_err());
    }
}

#[test]
fn builder_rejects_selection_count_before_finishing_the_dag() {
    let mut builder = Builder::new(BuilderCapacities {
        nodes: 1,
        operands: 0,
        constants: 0,
        scalars: 2,
        inputs: 1,
        outputs: 0,
        calls: 0,
    });
    builder
        .push_node(0, OperationTag::Value as u8, &[], &[2, 2], None, None)
        .unwrap();
    assert!(matches!(
        builder.push_mapping(
            0,
            StaticMapping::Select {
                indices: vec![0, 1, 2]
            }
        ),
        Err(BuilderError::InvalidMapping(_))
    ));
}

#[test]
fn compilation_rejects_out_of_bounds_selection_before_execution() {
    for dag in [
        selection(&[2, 3], &[1], vec![6]),
        selection(&[], &[1], vec![1]),
    ] {
        assert!(compile_module_composition(
            &ModuleComposition {
                ordinary_programs: vec![dag],
                qp_programs: Vec::new(),
            },
            EmbeddedQpSettings::default(),
        )
        .is_err());
    }
}

fn selection_qp(source_shape: &[u32], indices: Vec<u32>) -> TypedDag {
    let mut builder = Builder::new(BuilderCapacities {
        nodes: 3,
        operands: 3,
        constants: 0,
        scalars: source_shape.len() + 1,
        inputs: 1,
        outputs: 1,
        calls: 0,
    });
    builder
        .push_node(0, OperationTag::Value as u8, &[], source_shape, None, None)
        .unwrap();
    builder.push_input("decision".into(), 0).unwrap();
    builder
        .push_node(1, OperationTag::Neg as u8, &[0], &[3], None, None)
        .unwrap();
    builder
        .push_mapping(1, StaticMapping::Select { indices })
        .unwrap();
    builder
        .push_node(2, OperationTag::Dot as u8, &[1, 1], &[], None, None)
        .unwrap();
    builder.push_output("cost".into(), 2).unwrap();
    builder.finish_tape().unwrap()
}

fn selection_declaration() -> MathematicalProgramDeclaration {
    MathematicalProgramDeclaration {
        decision_inputs: vec![0],
        parameter_inputs: Vec::new(),
        cost_output: "cost".into(),
        constraint_metadata: Vec::new(),
    }
}

#[test]
fn qp_selection_keeps_duplicate_positions_in_sparse_coefficients() {
    let dag = selection_qp(&[2], vec![1, 0, 1]);
    let (artifact, diagnostics) = compile_mathematical_program_profiled(
        &dag,
        &selection_declaration(),
        EmbeddedQpSettings::default(),
    )
    .unwrap();
    assert_eq!(diagnostics.dag_nodes, 3);
    assert_eq!(diagnostics.extraction_source_nodes, 3);
    assert_eq!(diagnostics.qp_variables, 2);
    assert_eq!(diagnostics.qp_p_nnz, 2);
    let layer = qp_layer(&artifact);
    assert_eq!(layer.p_pattern.indptr, [0, 1, 2]);
    assert_eq!(layer.p_pattern.indices, [0, 1]);
    assert_eq!(layer.coefficients.p, [2.0, 4.0]);
}

#[test]
fn qp_selection_rejects_invalid_count_bounds_and_arity() {
    let valid = selection_qp(&[2], vec![1, 0, 1]);
    let mut invalid_count = valid.clone();
    invalid_count.mappings[1] = Some(StaticMapping::Select {
        indices: vec![0, 1],
    });
    let mut invalid_arity = valid;
    invalid_arity.operand_indices.insert(1, 0);
    invalid_arity.operand_counts[1] = 2;
    invalid_arity.operand_starts[2] += 1;
    for dag in [
        invalid_count,
        invalid_arity,
        selection_qp(&[2], vec![0, 1, 2]),
        selection_qp(&[1], vec![0, 1, 0]),
    ] {
        assert!(compile_mathematical_program_profiled(
            &dag,
            &selection_declaration(),
            EmbeddedQpSettings::default(),
        )
        .is_err());
    }
}
