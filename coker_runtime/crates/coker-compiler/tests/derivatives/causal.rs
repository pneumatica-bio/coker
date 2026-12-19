use super::*;

#[test]
fn empty_nested_repeated_calls_retain_and_replay_without_allocating() {
    let empty_call = |callee_function_id| {
        Layer::Evaluate(EvaluateLayer {
            callee_function_id,
            input_bindings: Vec::new(),
            output_bindings: Vec::new(),
        })
    };
    let ordinary = BytecodeModule::new(
        workspace(0),
        vec![
            Program::new(
                0,
                Vec::new(),
                Vec::new(),
                vec![empty_call(1), empty_call(1)],
            ),
            Program::new(
                0,
                Vec::new(),
                Vec::new(),
                vec![empty_call(2), empty_call(2)],
            ),
            Program::new(0, Vec::new(), Vec::new(), Vec::new()),
        ],
    );
    let artifact = ordinary_autodiff_artifact(ordinary);
    with_module(&artifact, |module| {
        allocation::allocation_free(|| {
            module.retain_primal(&[], &mut []).unwrap();
            for _ in 0..4 {
                module.jvp_cached_primal(&[], &mut [], &mut []).unwrap();
                module.vjp_cached_primal(&[], &mut []).unwrap();
            }
            module.retain_primal(&[], &mut []).unwrap();
            module.vjp_cached_primal(&[], &mut []).unwrap();
            module.jvp_cached_primal(&[], &mut [], &mut []).unwrap();
        });
    });
}

#[test]
fn gather_overwriting_earlier_bilinear_operand_preserves_causal_derivatives() {
    let artifact = ordinary_autodiff_artifact(BytecodeModule::new(
        workspace(12),
        vec![Program::new(
            3,
            vec![input(0, 2)],
            vec![output(2, 1)],
            vec![square_layer(0, 2), gather(vec![1], 0)],
        )],
    ));
    check_derivatives(
        &artifact,
        [2.0, 3.0],
        [4.0],
        [[4.0, 0.0]],
        [1.0],
        &DIRECTIONS,
        ORDINARY_TOLERANCE,
    );
}

#[test]
fn intermediate_reuse_preserves_earlier_bilinear_and_case_values() {
    for starts_with_case in [false, true] {
        for overwrite_kind in 0..6 {
            let first = if starts_with_case {
                Layer::Case(CaseLayer {
                    in_offset: 0,
                    in_length: 2,
                    out_offset: 2,
                    out_length: 1,
                    rows: vec![CaseRow {
                        comparison: CaseOp::LessThan,
                        left: 0,
                        right: 1,
                        then_value: 0,
                        else_value: 1,
                    }],
                })
            } else {
                square_layer(0, 2)
            };
            let overwrite = match overwrite_kind {
                0 => square_layer(1, 2),
                1 => Layer::Generic(GenericLayer {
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
                }),
                2 => gather(vec![0, 1], 1),
                3 => Layer::Case(CaseLayer {
                    in_offset: 0,
                    in_length: 2,
                    out_offset: 2,
                    out_length: 1,
                    rows: vec![CaseRow {
                        comparison: CaseOp::LessThan,
                        left: 0,
                        right: 1,
                        then_value: 1,
                        else_value: 0,
                    }],
                }),
                4 => Layer::Evaluate(EvaluateLayer {
                    callee_function_id: 1,
                    input_bindings: vec![EvaluateInputBinding::Workspace { offset: 1 }],
                    output_bindings: vec![EvaluateOutputBinding {
                        destination_offset: 2,
                    }],
                }),
                _ => Layer::ResidualBilinear(ResidualBilinearLayer {
                    inout_offset: 2,
                    inout_length: 1,
                    terms: BilinearTerms {
                        row_offsets: vec![0, 1],
                        left: vec![0],
                        right: vec![0],
                        coefficient: vec![1.0],
                    },
                }),
            };
            let mut programs = vec![Program::new(
                4,
                vec![input(0, 2)],
                vec![output(3, 1)],
                vec![first, square_layer(2, 3), overwrite],
            )];
            if overwrite_kind == 4 {
                programs.push(Program::new(
                    2,
                    vec![input(0, 1)],
                    vec![output(1, 1)],
                    vec![square_layer(0, 1)],
                ));
            }
            let artifact = ordinary_autodiff_artifact(BytecodeModule::new(
                workspace(if overwrite_kind == 4 { 24 } else { 16 }),
                programs,
            ));
            let (expected_primal, expected_derivative) = if starts_with_case {
                (4.0, 4.0)
            } else {
                (16.0, 32.0)
            };
            check_derivatives(
                &artifact,
                [2.0, 3.0],
                [expected_primal],
                [[expected_derivative, 0.0]],
                [1.0],
                &DIRECTIONS,
                ORDINARY_TOLERANCE,
            );
        }
    }
}

#[test]
fn nested_overlapping_output_bindings_preserve_write_order_and_earlier_operands() {
    let artifact = ordinary_autodiff_artifact(BytecodeModule::new(
        workspace(32),
        vec![
            Program::new(
                4,
                vec![input(0, 2)],
                vec![output(2, 2)],
                vec![
                    square_layer(0, 2),
                    square_layer(2, 3),
                    Layer::Evaluate(EvaluateLayer {
                        callee_function_id: 1,
                        input_bindings: vec![EvaluateInputBinding::Workspace { offset: 0 }],
                        output_bindings: vec![
                            EvaluateOutputBinding {
                                destination_offset: 2,
                            },
                            EvaluateOutputBinding {
                                destination_offset: 2,
                            },
                        ],
                    }),
                ],
            ),
            Program::new(
                2,
                vec![input(0, 2)],
                vec![output(0, 1), output(1, 1)],
                vec![Layer::Evaluate(EvaluateLayer {
                    callee_function_id: 2,
                    input_bindings: vec![EvaluateInputBinding::Workspace { offset: 0 }],
                    output_bindings: vec![
                        EvaluateOutputBinding {
                            destination_offset: 0,
                        },
                        EvaluateOutputBinding {
                            destination_offset: 1,
                        },
                    ],
                })],
            ),
            Program::new(
                2,
                vec![input(0, 2)],
                vec![output(0, 1), output(1, 1)],
                Vec::new(),
            ),
        ],
    ));
    check_derivatives(
        &artifact,
        [2.0, 3.0],
        [3.0, 16.0],
        [[0.0, 1.0], [32.0, 0.0]],
        [1.0, 1.0],
        &DIRECTIONS,
        ORDINARY_TOLERANCE,
    );
}

#[test]
fn initial_noninput_values_are_causal_and_cached_ad_preserves_scalar_state() {
    let artifact = ordinary_autodiff_artifact(BytecodeModule::new(
        workspace(12),
        vec![read_before_write_program()],
    ));
    with_module(&artifact, |module| {
        let mut output = [0.0];
        let mut tangent = [0.0];
        let mut cotangent = [0.0];
        module.retain_primal(&[2.0], &mut output).unwrap();
        close(&output, &[0.0], ORDINARY_TOLERANCE);
        allocation::allocation_free(|| {
            for _ in 0..3 {
                module
                    .jvp_cached_primal(&[1.0], &mut output, &mut tangent)
                    .unwrap();
                close(&tangent, &[0.0], ORDINARY_TOLERANCE);
                module.vjp_cached_primal(&[1.0], &mut cotangent).unwrap();
                close(&cotangent, &[0.0], ORDINARY_TOLERANCE);
            }
        });
        module.retain_primal(&[3.0], &mut output).unwrap();
        close(&output, &[12.0], ORDINARY_TOLERANCE);
        module
            .jvp_cached_primal(&[1.0], &mut output, &mut tangent)
            .unwrap();
        close(&tangent, &[4.0], ORDINARY_TOLERANCE);
        module.vjp_cached_primal(&[1.0], &mut cotangent).unwrap();
        close(&cotangent, &[4.0], ORDINARY_TOLERANCE);
        module.execute(&[4.0], &mut output).unwrap();
        close(&output, &[36.0], ORDINARY_TOLERANCE);
    });
    with_module(&artifact, |module| {
        let mut output = [0.0];
        let mut tangent = [0.0];
        let mut cotangent = [0.0];
        module
            .jvp(&[2.0], &[1.0], &mut output, &mut tangent)
            .unwrap();
        close(&output, &[0.0], ORDINARY_TOLERANCE);
        close(&tangent, &[0.0], ORDINARY_TOLERANCE);
        module
            .vjp(&[3.0], &mut output, &[1.0], &mut cotangent)
            .unwrap();
        close(&output, &[12.0], ORDINARY_TOLERANCE);
        close(&cotangent, &[4.0], ORDINARY_TOLERANCE);
    });
}

#[test]
fn repeated_callee_local_reuse_carries_causal_tangents_and_adjoints() {
    let artifact = ordinary_autodiff_artifact(BytecodeModule::new(
        workspace(28),
        vec![
            Program::new(
                4,
                vec![input(0, 2)],
                vec![output(2, 2)],
                vec![
                    Layer::Evaluate(EvaluateLayer {
                        callee_function_id: 1,
                        input_bindings: vec![EvaluateInputBinding::Workspace { offset: 0 }],
                        output_bindings: vec![EvaluateOutputBinding {
                            destination_offset: 2,
                        }],
                    }),
                    Layer::Evaluate(EvaluateLayer {
                        callee_function_id: 1,
                        input_bindings: vec![EvaluateInputBinding::Workspace { offset: 1 }],
                        output_bindings: vec![EvaluateOutputBinding {
                            destination_offset: 3,
                        }],
                    }),
                ],
            ),
            read_before_write_program(),
        ],
    ));
    with_module(&artifact, |module| {
        let mut output = [0.0; 2];
        let mut tangent = [0.0; 2];
        let mut cotangent = [0.0; 2];
        module
            .vjp(&[2.0, 3.0], &mut output, &[1.0, 1.0], &mut cotangent)
            .unwrap();
        close(&cotangent, &[12.0, 4.0], ORDINARY_TOLERANCE);
        close(&output, &[0.0, 12.0], ORDINARY_TOLERANCE);
        allocation::allocation_free(|| {
            for direction in [[1.0, 0.0], [0.5, -0.2], [0.0, 1.0], [1.0, 0.0]] {
                module
                    .jvp_cached_primal(&direction, &mut output, &mut tangent)
                    .unwrap();
                close(&output, &[0.0, 12.0], ORDINARY_TOLERANCE);
                close(
                    &tangent,
                    &[0.0, 12.0 * direction[0] + 4.0 * direction[1]],
                    ORDINARY_TOLERANCE,
                );
                module
                    .vjp_cached_primal(&[1.0, 1.0], &mut cotangent)
                    .unwrap();
                close(&cotangent, &[12.0, 4.0], ORDINARY_TOLERANCE);
                close(
                    &[tangent[0] + tangent[1]],
                    &[cotangent[0] * direction[0] + cotangent[1] * direction[1]],
                    ORDINARY_TOLERANCE,
                );
            }
        });
        module.execute(&[2.0, 3.0], &mut output).unwrap();
        close(&output, &[18.0, 12.0], ORDINARY_TOLERANCE);
    });
    with_module(&artifact, |module| {
        let mut output = [0.0; 2];
        let mut tangent = [0.0; 2];
        module
            .jvp(&[2.0, 3.0], &[0.5, -0.2], &mut output, &mut tangent)
            .unwrap();
        close(&output, &[0.0, 12.0], ORDINARY_TOLERANCE);
        close(&tangent, &[0.0, 5.2], ORDINARY_TOLERANCE);
    });
}

#[test]
fn nested_constant_and_overlapping_input_bindings_consume_only_latest_write_adjoints() {
    for constant_second in [false, true] {
        let mut ordinary = BytecodeModule::new(
            workspace(20),
            vec![
                Program::new(
                    3,
                    vec![input(0, 2)],
                    vec![output(2, 1)],
                    vec![Layer::Evaluate(EvaluateLayer {
                        callee_function_id: 1,
                        input_bindings: vec![
                            EvaluateInputBinding::Workspace { offset: 0 },
                            if constant_second {
                                EvaluateInputBinding::Constant { start: 0 }
                            } else {
                                EvaluateInputBinding::Workspace { offset: 1 }
                            },
                        ],
                        output_bindings: vec![EvaluateOutputBinding {
                            destination_offset: 2,
                        }],
                    })],
                ),
                Program::new(
                    2,
                    vec![input(0, 1), input(0, 1)],
                    vec![output(1, 1)],
                    vec![square_layer(0, 1)],
                ),
            ],
        );
        ordinary.constants = vec![3.0];
        let artifact = ordinary_autodiff_artifact(ordinary);
        let dy = if constant_second { 0.0 } else { 6.0 };
        check_derivatives(
            &artifact,
            [2.0, 3.0],
            [9.0],
            [[0.0, dy]],
            [1.0],
            &[[1.0, 0.0], [0.5, -0.2], [0.0, 1.0], [1.0, 0.0]],
            ORDINARY_TOLERANCE,
        );
    }
}
