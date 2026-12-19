use super::*;
use crate::diagnostics::CompilerDiagnostics;
use crate::tests::{dag_fixture, dag_with_constants};
use crate::typed_dag::{LabelledNode, StaticMapping};
#[test]
fn mapped_scalar_extraction_reuses_parameter_slot_without_gather() {
    let mut dag = dag_fixture(
        &[
            (OperationTag::Value, &[], &[4]),
            (OperationTag::Neg, &[0], &[1]),
        ],
        &[(0, "parameters")],
        &[(1, "scalar")],
    );
    dag.mappings[1] = Some(StaticMapping::Slice {
        starts: vec![2],
        limits: vec![3],
        steps: vec![1],
    });
    let module = emit_canonical_module(core::slice::from_ref(&dag)).unwrap();
    let Executable::Program(program) = &module.executables[0];
    assert!(
        program
            .intermediate_layers
            .iter()
            .all(|layer| !matches!(layer, Layer::Gather(_))),
        "mapped scalar extraction must not expand into a Gather layer"
    );
}

#[test]
fn concatenating_flattened_scalars_skips_identity_gathers() {
    let mut dag = dag_fixture(
        &[(OperationTag::Value, &[] as &[u32], &[] as &[u32]); 2],
        &[(0, "x0"), (1, "x1")],
        &[],
    );
    let flattened = [
        dag.append_flatten(0).unwrap(),
        dag.append_flatten(1).unwrap(),
    ];
    let concatenated = dag
        .append_concatenate(&flattened, vec![vec![1], vec![1]])
        .unwrap();
    dag.outputs.push(LabelledNode {
        label: "coefficients".into(),
        node: concatenated,
    });

    let module = emit_canonical_module(core::slice::from_ref(&dag)).unwrap();
    let diagnostics = CompilerDiagnostics::from_module(&module, dag.operations.len(), 0);
    assert_eq!(
        diagnostics.gathers, 0,
        "ordinary concatenation must not retain identity Gather descriptors"
    );
    assert_eq!(
        diagnostics.gather_phases, 0,
        "ordinary batching must not emit per-scalar Gather phases"
    );
    let Executable::Program(program) = &module.executables[0];
    assert_eq!(
        program
            .intermediate_layers
            .iter()
            .filter(|layer| matches!(layer, Layer::Gather(_)))
            .count(),
        0
    );
}
#[test]
fn materializes_large_absolute_slots_as_relative_bilinear_operands() {
    let dag = dag_fixture(
        &[
            (OperationTag::Value, &[], &[65_535]),
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Mul, &[1, 2], &[1]),
        ],
        &[(0, "padding"), (1, "left"), (2, "right")],
        &[(3, "product")],
    );
    let module = emit_canonical_module(core::slice::from_ref(&dag)).unwrap();
    let Executable::Program(program) = &module.executables[0];
    let Layer::Bilinear(layer) = &program.intermediate_layers[0] else {
        panic!("expected a bilinear layer");
    };

    assert_eq!(layer.in_offset, 65_535);
    assert_eq!(layer.in_length, 2);
    assert_eq!(layer.terms.left, vec![0]);
    assert_eq!(layer.terms.right, vec![1]);
}
#[test]
fn reuses_dead_materialized_ranges_with_packed_inputs() {
    let dag = dag_fixture(
        &[
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Mul, &[0, 1], &[1]),
            (OperationTag::Mul, &[2, 1], &[1]),
            (OperationTag::Mul, &[3, 0], &[1]),
        ],
        &[(0, "x"), (1, "y")],
        &[(4, "product")],
    );
    let module = emit_canonical_module(core::slice::from_ref(&dag)).unwrap();
    let Executable::Program(program) = &module.executables[0];

    assert_eq!(program.local_scalar_slots, 6);
}
#[test]
fn materializes_nested_bilinear_operands_before_composition() {
    let dag = dag_fixture(
        &[
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Mul, &[0, 1], &[1]),
            (OperationTag::Mul, &[3, 2], &[1]),
        ],
        &[(0, "a"), (1, "b"), (2, "c")],
        &[(4, "product")],
    );
    let module = emit_canonical_module(core::slice::from_ref(&dag)).unwrap();
    let Executable::Program(program) = &module.executables[0];
    assert_eq!(program.intermediate_layers.len(), 2);
}

#[test]
fn compacts_sparse_bilinear_inputs_exceeding_u16_span() {
    let dag = dag_fixture(
        &[
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Value, &[], &[65_535]),
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Mul, &[0, 2], &[1]),
        ],
        &[(0, "left"), (1, "padding"), (2, "right")],
        &[(3, "product")],
    );
    let module = emit_canonical_module(core::slice::from_ref(&dag)).unwrap();
    let Executable::Program(program) = &module.executables[0];
    let [Layer::Gather(gather), Layer::Bilinear(layer)] = &program.intermediate_layers[..] else {
        panic!("expected gather followed by a bilinear layer");
    };

    assert_eq!(gather.source_offsets, vec![0, 65_536]);
    assert_eq!(gather.destination_offset, 65_537);
    assert_eq!(layer.in_offset, 65_537);
    assert_eq!(layer.in_length, 2);
    assert_eq!(layer.terms.left, vec![0]);
    assert_eq!(layer.terms.right, vec![1]);
}

fn assert_matmul_lowered(left_shape: &[u32], right_shape: &[u32], output_shape: &[u32]) {
    let dag = dag_fixture(
        &[
            (OperationTag::Value, &[], left_shape),
            (OperationTag::Value, &[], right_shape),
            (OperationTag::MatMul, &[0, 1], output_shape),
        ],
        &[(0, "left"), (1, "right")],
        &[(2, "product")],
    );
    let module = emit_canonical_module(core::slice::from_ref(&dag)).unwrap();
    let Executable::Program(program) = &module.executables[0];
    let Layer::Bilinear(layer) = &program.intermediate_layers[0] else {
        panic!("expected a bilinear layer");
    };
    let output_width = output_shape.iter().product::<u32>() as usize;
    assert_eq!(layer.terms.row_offsets.len(), output_width + 1);
}

#[test]
fn lowers_tensor_vector_matmul() {
    assert_matmul_lowered(&[2, 3, 4], &[4], &[2, 3]);
}

#[test]
fn lowers_vector_matrix_and_matrix_matrix() {
    assert_matmul_lowered(&[3], &[3, 2], &[2]);
    assert_matmul_lowered(&[2, 3], &[3, 2], &[2, 2]);
}

#[test]
fn folds_constant_matmul_operands_into_bilinear_coefficients() {
    let dag = dag_with_constants(
        &[
            (OperationTag::Value, &[], &[2, 3]),
            (OperationTag::Value, &[], &[3]),
            (OperationTag::MatMul, &[0, 1], &[2]),
        ],
        &[(1, "vector")],
        &[(2, "product")],
        &[(0, &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0], &[2, 3])],
    );
    let module = emit_canonical_module(core::slice::from_ref(&dag)).unwrap();
    let Executable::Program(program) = &module.executables[0];
    let Layer::Bilinear(layer) = &program.intermediate_layers[0] else {
        panic!("expected a bilinear layer");
    };

    assert_eq!(layer.in_length, 3);
    assert!(layer.terms.left.iter().all(|&index| index < 3));
    assert!(layer.terms.right.iter().all(|&index| index == H));
}
#[test]
fn fuses_bilinear_continuation_after_generic_boundary() {
    let dag = dag_with_constants(
        &[
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Sin, &[0], &[1]),
            (OperationTag::Mul, &[1, 0], &[1]),
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Add, &[2, 3], &[1]),
        ],
        &[(0, "x")],
        &[(4, "y")],
        &[(3, &[2.0], &[1])],
    );
    let module = emit_canonical_module(core::slice::from_ref(&dag)).unwrap();
    let Executable::Program(program) = &module.executables[0];
    assert_eq!(program.intermediate_layers.len(), 2);
    assert!(matches!(program.intermediate_layers[0], Layer::Generic(_)));
    assert!(matches!(program.intermediate_layers[1], Layer::Bilinear(_)));
}

#[test]
fn nonlinear_boundary_consuming_bilinear_value_has_no_underflow() {
    let dag = dag_fixture(
        &[
            (OperationTag::Value, &[], &[]),
            (OperationTag::Mul, &[0, 0], &[]),
            (OperationTag::Sin, &[1], &[]),
        ],
        &[(0, "x")],
        &[(2, "y")],
    );
    let module = emit_canonical_module(core::slice::from_ref(&dag)).unwrap();
    let Executable::Program(program) = &module.executables[0];
    assert_eq!(program.intermediate_layers.len(), 2);
    assert!(matches!(program.intermediate_layers[0], Layer::Bilinear(_)));

    assert!(matches!(program.intermediate_layers[1], Layer::Generic(_)));
}
#[test]
fn recursively_materializes_parameter_product_before_high_degree_continuation() {
    let dag = dag_fixture(
        &[
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Mul, &[0, 1], &[1]),
            (OperationTag::Mul, &[4, 2], &[1]),
            (OperationTag::Mul, &[5, 3], &[1]),
        ],
        &[(0, "a"), (1, "b"), (2, "c"), (3, "d")],
        &[(6, "product")],
    );
    let module = emit_canonical_module(core::slice::from_ref(&dag)).unwrap();
    let Executable::Program(program) = &module.executables[0];
    assert_eq!(
        program
            .intermediate_layers
            .iter()
            .filter(|layer| matches!(layer, Layer::Bilinear(_)))
            .count(),
        3
    );
}

#[test]
fn case_comparison_is_consumed_by_case_without_materializing_condition() {
    let dag = dag_fixture(
        &[
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Mul, &[0, 1], &[1]),
            (OperationTag::Add, &[2, 3], &[1]),
            (OperationTag::LessThan, &[4, 5], &[1]),
            (OperationTag::Case, &[6, 0, 1], &[1]),
        ],
        &[(0, "left"), (1, "right"), (2, "then"), (3, "else")],
        &[(7, "result")],
    );
    let module = emit_canonical_module(core::slice::from_ref(&dag)).unwrap();
    let Executable::Program(program) = &module.executables[0];
    assert!(program
        .intermediate_layers
        .iter()
        .any(|layer| matches!(layer, Layer::Case(_))));
}

#[test]
fn batches_adjacent_bilinear_outputs_with_shared_input_frame() {
    let dag = dag_fixture(
        &[
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Mul, &[0, 1], &[1]),
            (OperationTag::Mul, &[0, 1], &[1]),
        ],
        &[(0, "x0"), (1, "x1")],
        &[(2, "first"), (3, "second")],
    );
    let module = emit_canonical_module(core::slice::from_ref(&dag)).unwrap();
    let Executable::Program(program) = &module.executables[0];
    assert_eq!(program.intermediate_layers.len(), 1);
    let Layer::Bilinear(layer) = &program.intermediate_layers[0] else {
        panic!("expected a batched bilinear layer");
    };
    assert_eq!(layer.out_length, 2);
    assert_eq!(layer.terms.row_offsets, vec![0, 1, 2]);
    assert_eq!(layer.terms.left, vec![0, 0]);
    assert_eq!(layer.terms.right, vec![1, 1]);
}

#[test]
fn batches_case_rows_but_keeps_nonadjacent_branch_work_separate() {
    let dag = dag_fixture(
        &[
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Value, &[], &[1]),
            (OperationTag::LessThan, &[0, 1], &[1]),
            (OperationTag::Case, &[4, 2, 3], &[1]),
            (OperationTag::Case, &[4, 2, 3], &[1]),
            (OperationTag::Mul, &[2, 3], &[1]),
        ],
        &[(0, "x0"), (1, "x1"), (2, "x2"), (3, "x3")],
        &[(5, "first"), (6, "second")],
    );
    let module = emit_canonical_module(core::slice::from_ref(&dag)).unwrap();
    let Executable::Program(program) = &module.executables[0];
    assert_eq!(
        program
            .intermediate_layers
            .iter()
            .filter(|layer| matches!(layer, Layer::Case(_)))
            .count(),
        1
    );
    assert!(
        program
            .intermediate_layers
            .windows(2)
            .all(|pair| !matches!((&pair[0], &pair[1]), (Layer::Case(_), Layer::Bilinear(_)))),
        "branch work must not be speculatively merged across a Case"
    );
}

#[test]
fn gathers_allow_nonadjacent_merge_only_without_workspace_aliases() {
    let previous = BilinearLayer {
        in_offset: 0,
        in_length: 2,
        out_offset: 10,
        out_length: 1,
        terms: BilinearTerms {
            row_offsets: vec![0, 1],
            left: vec![0],
            right: vec![H],
            coefficient: vec![1.0],
        },
    };
    for (name, sources, destination, current_input, independent) in [
        ("independent", vec![0, 1], 20, 0, true),
        ("reads previous output", vec![10], 20, 0, false),
        ("overwrites current input", vec![0, 1], 20, 20, false),
    ] {
        let current = BilinearLayer {
            in_offset: current_input,
            out_offset: 11,
            ..previous.clone()
        };
        let gather = GatherLayer {
            source_offsets: sources,
            destination_offset: destination,
        };
        assert_eq!(
            workspace::gather_is_independent(&gather, &previous, &current),
            independent,
            "{name}"
        );
    }
}

#[test]
fn shared_frame_batch_reuses_one_short_lived_gather_frame() {
    let dag = dag_fixture(&[(OperationTag::Value, &[], &[1])], &[(0, "input")], &[]);
    let mut constants = Vec::new();
    let mut state = LayerBuilder::new(&dag, 1, &[], &mut constants).unwrap();
    state.cursor = 10;
    state.layers = (0..3)
        .map(|index| {
            Layer::Bilinear(BilinearLayer {
                in_offset: index,
                in_length: 1,
                out_offset: 3 + index,
                out_length: 1,
                terms: BilinearTerms {
                    row_offsets: vec![0, 1],
                    left: vec![0],
                    right: vec![H],
                    coefficient: vec![1.0],
                },
            })
        })
        .collect();

    state.batch_contiguous_bilinear_runs().unwrap();

    assert_eq!(state.cursor, 13);
    let [Layer::Gather(gather), Layer::Bilinear(layer)] = &state.layers[..] else {
        panic!("expected one shared frame and one merged bilinear layer");
    };
    assert_eq!(gather.source_offsets, vec![0, 1, 2]);
    assert_eq!(gather.destination_offset, 10);
    assert_eq!(layer.in_offset, 10);
    assert_eq!(layer.in_length, 3);
    assert_eq!(layer.out_offset, 3);
    assert_eq!(layer.out_length, 3);
    assert_eq!(layer.terms.left, vec![0, 1, 2]);
}

#[test]
fn direct_frame_batch_places_independent_mul_producers_without_gather() {
    let dag = dag_fixture(
        &[
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Mul, &[0, 1], &[1]),
            (OperationTag::Mul, &[2, 3], &[1]),
            (OperationTag::Mul, &[4, 5], &[1]),
        ],
        &[(0, "x0"), (1, "x1"), (2, "x2"), (3, "x3")],
        &[(6, "y")],
    );
    let module = emit_canonical_module(core::slice::from_ref(&dag)).unwrap();
    let Executable::Program(program) = &module.executables[0];
    assert!(program
        .intermediate_layers
        .iter()
        .all(|layer| !matches!(layer, Layer::Gather(_))));
    let planned = super::planner::plan(&dag).unwrap();
    assert_eq!(planned.frame_batches.len(), 1);
    assert_eq!(planned.frame_batches[0].producers, vec![4, 5]);
    assert_eq!(planned.frame_batches[0].consumers, vec![6]);
    let bilinear = program
        .intermediate_layers
        .iter()
        .filter_map(|layer| match layer {
            Layer::Bilinear(layer) => Some(layer),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert!(bilinear.iter().any(|layer| layer.out_offset == 4));
    assert!(bilinear.iter().any(|layer| layer.out_offset == 5));
    assert!(bilinear
        .iter()
        .any(|layer| layer.in_offset == 4 && layer.in_length == 2));
}

#[test]
fn direct_frame_overlap_falls_back_to_disjoint_output() {
    let dag = dag_fixture(
        &[
            (OperationTag::Value, &[], &[1]),
            (OperationTag::Neg, &[0], &[1]),
        ],
        &[(0, "x")],
        &[],
    );
    let mut constants = Vec::new();
    let mut state = LayerBuilder::new(&dag, 1, &[], &mut constants).unwrap();
    state.direct_offsets[1] = Some(0);
    state.consumers[0] = 1;
    state.remaining_consumers[0] = 1;
    let poly = vec![vec![(vec![state.value(0, 0)], 1.0)]];
    let offset = state.materialize(1, poly).unwrap();
    assert_eq!(offset, 1);
    let Some(Layer::Bilinear(layer)) = state.layers.first() else {
        panic!("expected ordinary fallback layer");
    };
    assert_ne!(layer.out_offset, layer.in_offset);
}
