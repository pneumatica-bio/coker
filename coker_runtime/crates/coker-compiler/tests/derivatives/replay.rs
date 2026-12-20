use super::*;

#[test]
fn cached_gather_replays_restored_inputs_before_bilinear_derivatives() {
    let artifact = ordinary_autodiff_artifact(BytecodeModule::new(
        workspace(12),
        vec![Program::new(
            3,
            vec![input(0, 1), input(1, 1)],
            vec![output(2, 1)],
            vec![gather(vec![0], 1), square_layer(1, 2)],
        )],
    ));
    with_module(&artifact, |module| {
        let mut output = [0.0];
        let mut tangent = [0.0];
        let mut cotangent = [0.0; 2];
        module
            .jvp(&[2.0, 3.0], &[1.0, 0.0], &mut output, &mut tangent)
            .unwrap();
        close(&output, &[4.0], ORDINARY_TOLERANCE);
        close(&tangent, &[4.0], ORDINARY_TOLERANCE);
        module.retain_primal(&[2.0, 3.0], &mut output).unwrap();
        close(&output, &[4.0], ORDINARY_TOLERANCE);
        allocation::allocation_free(|| {
            for direction in DIRECTIONS {
                module
                    .jvp_cached_primal(&direction, &mut output, &mut tangent)
                    .unwrap();
                close(&output, &[4.0], ORDINARY_TOLERANCE);
                close(&tangent, &[4.0 * direction[0]], ORDINARY_TOLERANCE);
                module.vjp_cached_primal(&[1.0], &mut cotangent).unwrap();
                close(&cotangent, &[4.0, 0.0], ORDINARY_TOLERANCE);
            }
        });
        module.retain_primal(&[-1.0, 5.0], &mut output).unwrap();
        module
            .jvp_cached_primal(&[1.0, 0.0], &mut output, &mut tangent)
            .unwrap();
        close(&output, &[1.0], ORDINARY_TOLERANCE);
        close(&tangent, &[-2.0], ORDINARY_TOLERANCE);
    });
}

#[test]
fn cached_gather_nonlinear_replay_preserves_sequential_overlap_and_nested_mappings() {
    for nested in [false, true] {
        for overlap in [false, true] {
            // Overlapping [1, 0] -> [0, 1] reads the newly written slot0
            // for its second row: it duplicates y rather than swapping x and y.
            let gather = Layer::Gather(GatherLayer {
                source_offsets: if overlap { vec![1, 0] } else { vec![0] },
                destination_offset: if overlap { 0 } else { 1 },
            });
            let mut layers = if nested {
                vec![Layer::Evaluate(EvaluateLayer {
                    callee_function_id: 1,
                    input_bindings: vec![EvaluateInputBinding::Workspace { offset: 0 }],
                    output_bindings: vec![EvaluateOutputBinding {
                        destination_offset: 0,
                    }],
                })]
            } else {
                vec![gather.clone()]
            };
            layers.push(Layer::Generic(GenericLayer {
                in_offset: 1,
                in_length: 1,
                out_offset: 2,
                out_length: 1,
                ops: vec![RowOp {
                    first: 0,
                    second: u16::MAX,
                    op: NonlinearOp::Exp,
                }],
                literals: Vec::new(),
            }));
            let mut programs = vec![Program::new(
                3,
                vec![input(0, 2)],
                vec![output(2, 1)],
                layers,
            )];
            if nested {
                programs.push(Program::new(
                    2,
                    vec![input(0, 2)],
                    vec![output(0, 2)],
                    vec![gather],
                ));
            }
            let artifact = ordinary_autodiff_artifact(BytecodeModule::new(
                workspace(if nested { 20 } else { 12 }),
                programs,
            ));
            let source = usize::from(overlap);
            let expected = [2.0_f32, 3.0][source].exp();
            let mut jacobian = [[0.0; 2]];
            jacobian[0][source] = expected;
            check_derivatives(
                &artifact,
                [2.0, 3.0],
                [expected],
                jacobian,
                [1.0],
                &[[0.5, 0.0], [-0.2, 0.3], [0.0, 0.0], [0.5, 0.0]],
                ORDINARY_TOLERANCE,
            );
        }
    }
}
