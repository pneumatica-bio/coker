use super::*;

fn affine_qp(with_parameter_cost: bool) -> PrivateQpProgram {
    // (x - (p + 2))^2, optionally plus p^2.
    let mut nodes: Vec<(OperationTag, &[u32])> = vec![
        (OperationTag::Add, &[0, 2]),
        (OperationTag::Sub, &[1, 3]),
        (OperationTag::Mul, &[4, 4]),
    ];
    if with_parameter_cost {
        nodes.extend([
            (OperationTag::Mul, &[0, 0][..]),
            (OperationTag::Add, &[5, 6][..]),
        ]);
    }
    let cost = if with_parameter_cost { 7 } else { 5 };
    qp_fixture(
        graph(&["p", "x"], &[2.0], &nodes, &[(cost, "cost")]),
        vec![1],
        &[],
        vec![cost, 1],
    )
}

#[test]
fn qp_physical_and_public_output_overwrites_preserve_causal_parameter_derivatives() {
    let compiled = compile(vec![call(1, 2)], vec![affine_qp(true)]);
    for (physical_alias, output_reuse) in
        [(false, false), (true, false), (false, true), (true, true)]
    {
        let mut owned = rkyv::deserialize::<AutodiffBytecodeModule, rkyv::rancor::Error>(
            compiled.view_autodiff().unwrap(),
        )
        .unwrap();
        let caller_len = owned.module.program(0).unwrap().local_scalar_slots;
        let coefficient_base = owned.module.workspace.byte_len;
        let workspace_alignment = u32::from(owned.module.workspace.alignment);
        let coker_bytecode::Executable::Program(program) = &mut owned.module.executables[1];
        let parameter = program.input_specs[0].workspace_offset;
        let layer = program
            .intermediate_layers
            .iter_mut()
            .find_map(|layer| {
                if let Layer::Qp(qp) = layer {
                    Some(qp)
                } else {
                    None
                }
            })
            .unwrap();
        if physical_alias {
            layer.output_region.byte_offset = (caller_len + parameter) * 4;
            layer.output_frame_offset = parameter;
            // This compiled fixture reserves coefficient storage across part
            // of the callee's input frame. Move that reservation, not the
            // actual parameter/output alias, and publish its full workspace.
            layer.coefficient_region.byte_offset = coefficient_base;
            owned.module.workspace.byte_len = (coefficient_base
                + layer.coefficient_region.byte_len)
                .div_ceil(workspace_alignment)
                * workspace_alignment;
        }
        layer
            .public_output_bindings
            .push(coker_bytecode::QpOutputBinding {
                source_offset: 1,
                destination_offset: parameter,
            });
        if output_reuse {
            let decision = program.output_specs[1].workspace_offset;
            program
                .intermediate_layers
                .push(square_layer(decision, parameter));
            program
                .intermediate_layers
                .push(gather(vec![parameter], decision));
            program.output_specs[1].workspace_offset = parameter;
        }
        let expected_output = [9.0, if output_reuse { 25.0 } else { 5.0 }];
        let expected_derivative = if output_reuse { 10.0 } else { 1.0 };
        refresh_modified_autodiff_layout(&mut owned);
        let artifact = CompiledArtifact::finalize_autodiff(owned).unwrap();
        check_derivatives(
            &artifact,
            [3.0],
            expected_output,
            [[6.0], [expected_derivative]],
            [2.0, -3.0],
            &[[0.5], [-0.2], [0.0], [0.5]],
            QP_TOLERANCE,
        );
    }
}

#[test]
fn affine_composed_qp_objective_and_decision_derivatives_are_correct() {
    for parameter_cost in [false, true] {
        let artifact = compile(vec![call(1, 2)], vec![affine_qp(parameter_cost)]);
        let direction = [0.5];
        check_derivatives(
            &artifact,
            [3.0],
            [if parameter_cost { 9.0 } else { 0.0 }, 5.0],
            [[if parameter_cost { 6.0 } else { 0.0 }], [1.0]],
            [2.0, -3.0],
            &[direction; 4],
            QP_TOLERANCE,
        );
        check_directional_difference::<1, 2>(&artifact, [3.0], direction);
        with_module(&artifact, |module| {
            let mut output = [0.0; 2];
            let mut tangent = [0.0; 2];
            let mut cotangent = [0.0];
            module.retain_primal(&[3.0], &mut output).unwrap();
            module
                .vjp_cached_primal(&[1.0, 0.0], &mut cotangent)
                .unwrap();
            close(
                &cotangent,
                &[if parameter_cost { 6.0 } else { 0.0 }],
                QP_TOLERANCE,
            );
            module.execute(&[1.0], &mut output).unwrap();
            assert!(matches!(
                module.jvp_cached_primal(&direction, &mut output, &mut tangent),
                Err(ExecuteError::RetainedPrimalUnavailable)
            ));
            module.retain_primal(&[3.0], &mut output).unwrap();
            module.reset().unwrap();
            assert!(matches!(
                module.vjp_cached_primal(&[0.0, 1.0], &mut cotangent),
                Err(ExecuteError::RetainedPrimalUnavailable)
            ));
            module.retain_primal(&[3.0], &mut output).unwrap();
            assert!(module.retain_primal(&[f32::NAN], &mut output).is_err());
            assert!(matches!(
                module.vjp_cached_primal(&[0.0, 1.0], &mut cotangent),
                Err(ExecuteError::RetainedPrimalUnavailable)
            ));
        });
    }
}

#[test]
fn repeated_private_qp_through_nested_call_keeps_each_retained_solution() {
    let artifact = compile(vec![repeated_call(1, 2), call(2, 2)], vec![affine_qp(true)]);
    let input = [3.0, -0.5];
    let direction = [0.5, -0.25];
    check_derivatives(
        &artifact,
        input,
        [9.0, 5.0, 0.25, 1.5],
        [[6.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]],
        [2.0, -3.0, -1.0, 4.0],
        &[direction; 4],
        QP_TOLERANCE,
    );
    check_directional_difference::<2, 4>(&artifact, input, direction);
}

fn scaled_active_constraint_qp() -> PrivateQpProgram {
    qp_fixture(
        graph(
            &["p", "x"],
            &[4.0],
            &[
                (OperationTag::Mul, &[1, 1]),
                (OperationTag::Mul, &[0, 1]),
                (OperationTag::Sub, &[2, 4]),
            ],
            &[(3, "cost"), (5, "lower")],
        ),
        vec![1],
        &[("lower", ConstraintSide::Upper)],
        vec![3, 1],
    )
}

#[test]
fn active_constraint_objective_derivatives_include_decision_and_dual_dependence() {
    // min x^2 subject to p*x >= 4: x=4/p and optimum=16/p^2.
    let artifact = compile(vec![call(1, 2)], vec![scaled_active_constraint_qp()]);
    let direction = [0.3];
    check_derivatives(
        &artifact,
        [2.0],
        [4.0, 2.0],
        [[-4.0], [-1.0]],
        [2.0, -3.0],
        &[direction; 3],
        QP_TOLERANCE,
    );
    check_directional_difference::<1, 2>(&artifact, [2.0], direction);
}

#[test]
fn derivative_failure_and_unsolved_qp_never_leave_a_valid_cache() {
    let log = scalar_dag(
        vec![OperationTag::Value, OperationTag::Log],
        vec![0],
        vec![0, 1],
        vec![u32::MAX; 2],
        &[(0, "x")],
        &[(1, "log")],
    );
    let artifact = compile(vec![log], Vec::new());
    with_module(&artifact, |module| {
        let mut output = [0.0];
        let mut tangent = [0.0];
        let mut cotangent = [0.0];
        module.retain_primal(&[0.0], &mut output).unwrap();
        assert!(matches!(
            module.jvp_cached_primal(&[1.0], &mut output, &mut tangent),
            Err(ExecuteError::AutodiffDomain)
        ));
        assert!(matches!(
            module.vjp_cached_primal(&[1.0], &mut cotangent),
            Err(ExecuteError::RetainedPrimalUnavailable)
        ));
        module.retain_primal(&[2.0], &mut output).unwrap();
        module.vjp_cached_primal(&[3.0], &mut cotangent).unwrap();
        close(&cotangent, &[1.5], ORDINARY_TOLERANCE);
    });
    let artifact = compile_module_composition_with_profile(
        &ModuleComposition {
            ordinary_programs: vec![call(1, 2)],
            qp_programs: vec![affine_qp(false)],
        },
        EmbeddedQpSettings {
            max_iterations: 1,
            ..settings()
        },
        BytecodeProfile::Autodiff,
    )
    .unwrap();
    with_module(&artifact, |module| {
        let mut output = [0.0; 2];
        let mut tangent = [0.0; 2];
        let mut cotangent = [0.0];
        assert!(matches!(
            module.retain_primal(&[3.0], &mut output),
            Err(ExecuteError::QpOutcome { failure })
                if failure.first_failure.status == coker_qp::QpSolveStatus::IterationLimit
        ));
        assert!(matches!(
            module.jvp_cached_primal(&[0.5], &mut output, &mut tangent),
            Err(ExecuteError::RetainedPrimalUnavailable)
        ));
        assert!(matches!(
            module.vjp_cached_primal(&[1.0, 1.0], &mut cotangent),
            Err(ExecuteError::RetainedPrimalUnavailable)
        ));
        assert!(module
            .jvp(&[3.0], &[0.5], &mut output, &mut tangent)
            .is_err());
        assert!(module
            .vjp(&[3.0], &mut output, &[1.0, 1.0], &mut cotangent)
            .is_err());
    });
}

fn parameterized_coupled_hessian_qp() -> PrivateQpProgram {
    qp_fixture(
        graph(
            &["p", "a", "b"],
            &[2.0],
            &[
                (OperationTag::Mul, &[3, 0]),
                (OperationTag::Sub, &[1, 0]),
                (OperationTag::Sub, &[2, 4]),
                (OperationTag::Mul, &[5, 5]),
                (OperationTag::Mul, &[6, 6]),
                (OperationTag::Sub, &[1, 2]),
                (OperationTag::Mul, &[9, 9]),
                (OperationTag::Mul, &[0, 10]),
                (OperationTag::Add, &[7, 8]),
                (OperationTag::Add, &[12, 11]),
            ],
            &[(13, "cost")],
        ),
        vec![1, 2],
        &[],
        vec![13, 2, 1],
    )
}

#[test]
fn symmetric_parameterized_hessian_objective_and_decisions_match_independent_solutions() {
    // min (a-p)^2 + (b-2p)^2 + p(a-b)^2. Both diagonal and off-diagonal
    // Hessian coefficients vary; a+b=3p and b-a=p/(1+2p).
    // Requested decision outputs deliberately reverse declaration order.
    let artifact = compile(vec![call(1, 3)], vec![parameterized_coupled_hessian_qp()]);
    let p = 1.3_f32;
    let direction = [-0.4];
    let denominator = 1.0 + 2.0 * p;
    let gradient = [
        p * p * (3.0 + 4.0 * p) / (denominator * denominator),
        1.5 + 0.5 / (denominator * denominator),
        1.5 - 0.5 / (denominator * denominator),
    ];
    let expected_output = [
        p * p * p / denominator,
        1.5 * p + 0.5 * p / denominator,
        1.5 * p - 0.5 * p / denominator,
    ];
    let expected_tangent = gradient.map(|value| value * direction[0]);
    let finite_difference = independent_directional_difference(&artifact, &[p], &direction, 3);
    with_module(&artifact, |module| {
        let mut output = [0.0; 3];
        let mut tangent = [0.0; 3];
        let mut cotangent = [0.0];
        module.execute(&[p], &mut output).unwrap();
        close(&output, &expected_output, QP_TOLERANCE);
        module.reset().unwrap();
        module
            .jvp(&[p], &direction, &mut output, &mut tangent)
            .unwrap();
        close(&output, &expected_output, QP_TOLERANCE);
        close(&tangent, &expected_tangent, QP_TOLERANCE);
        close(&tangent, &finite_difference, FINITE_DIFFERENCE_TOLERANCE);
        module.retain_primal(&[p], &mut output).unwrap();
        close(&output, &expected_output, QP_TOLERANCE);
        let (allocations, solve_observation) =
            coker_runtime::test_support::with_expected_embedded_warm_start(&[], &[], || {
                allocation::counted(|| {
                    for _ in 0..4 {
                        for weights in [
                            [1.7, -0.8, 0.6],
                            [1.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0],
                            [0.0, 0.0, 1.0],
                        ] {
                            module.vjp_cached_primal(&weights, &mut cotangent).unwrap();
                            let expected = weights
                                .iter()
                                .zip(gradient)
                                .map(|(weight, derivative)| weight * derivative)
                                .sum::<f32>();
                            assert!(
                                (cotangent[0] - expected).abs() <= QP_TOLERANCE,
                                "cached coupled-Hessian VJP weights {weights:?}: actual {}, expected {expected}",
                                cotangent[0]
                            );
                            let weighted_difference = weights
                                .iter()
                                .zip(&finite_difference)
                                .map(|(weight, derivative)| weight * derivative)
                                .sum::<f32>();
                            close(
                                &[cotangent[0] * direction[0]],
                                &[weighted_difference],
                                FINITE_DIFFERENCE_TOLERANCE,
                            );
                        }
                        module
                            .jvp_cached_primal(&direction, &mut output, &mut tangent)
                            .unwrap();
                        close(&output, &expected_output, QP_TOLERANCE);
                        close(&tangent, &expected_tangent, QP_TOLERANCE);
                        close(&tangent, &finite_difference, FINITE_DIFFERENCE_TOLERANCE);
                    }
                }).1
            });
        assert_eq!(allocations, 0);
        assert_eq!(solve_observation, (false, false, false));
        let weights = [1.7, -0.8, 0.6];
        module
            .vjp(&[p], &mut output, &weights, &mut cotangent)
            .unwrap();
        close(&output, &expected_output, QP_TOLERANCE);
        close(
            &cotangent,
            &[1.7 * gradient[0] - 0.8 * gradient[1] + 0.6 * gradient[2]],
            QP_TOLERANCE,
        );
    });
}

#[test]
fn retained_qp_survives_persistent_reborrows_and_reset_invalidates_it() {
    let artifact = compile(vec![call(1, 2)], vec![affine_qp(true)]);
    let validated = artifact.validated();
    let mut workspace = artifact_support::workspace(&artifact);
    let mut state =
        coker_runtime::InstanceState::bind(validated, workspace.as_mut_slice()).unwrap();
    let mut output = [0.0; 2];
    let mut tangent = [0.0; 2];
    let mut cotangent = [0.0];
    {
        // Same immutable artifact and untouched stable workspace for all reborrows.
        let mut module = unsafe { state.reborrow(validated, workspace.as_mut_slice()) }.unwrap();
        module.retain_primal(&[3.0], &mut output).unwrap();
    }
    for _ in 0..3 {
        let mut module = unsafe { state.reborrow(validated, workspace.as_mut_slice()) }.unwrap();
        allocation::allocation_free(|| {
            module
                .vjp_cached_primal(&[2.0, -3.0], &mut cotangent)
                .unwrap();
            module
                .jvp_cached_primal(&[0.5], &mut output, &mut tangent)
                .unwrap();
        });
        close(&output, &[9.0, 5.0], QP_TOLERANCE);
        close(&tangent, &[3.0, 0.5], QP_TOLERANCE);
        close(&cotangent, &[9.0], QP_TOLERANCE);
    }
    {
        let mut module = unsafe { state.reborrow(validated, workspace.as_mut_slice()) }.unwrap();
        module.reset().unwrap();
    }
    let mut module = unsafe { state.reborrow(validated, workspace.as_mut_slice()) }.unwrap();
    assert!(matches!(
        module.vjp_cached_primal(&[1.0, 1.0], &mut cotangent),
        Err(ExecuteError::RetainedPrimalUnavailable)
    ));
}

#[test]
fn failed_infeasible_retention_replaces_no_prior_successful_cache() {
    let qp = qp_fixture(
        graph(
            &["p", "x"],
            &[],
            &[(OperationTag::Mul, &[1, 1]), (OperationTag::Sub, &[0, 1])],
            &[(2, "cost"), (1, "upper"), (3, "lower")],
        ),
        vec![1],
        &[
            ("upper", ConstraintSide::Upper),
            ("lower", ConstraintSide::Upper),
        ],
        vec![2, 1],
    );
    let artifact = compile(vec![call(1, 2)], vec![qp]);
    with_module(&artifact, |module| {
        let mut output = [0.0; 2];
        let mut tangent = [0.0; 2];
        let mut cotangent = [0.0];
        // x in [p,0] is feasible at p=-1, impossible at p=1.
        module.retain_primal(&[-1.0], &mut output).unwrap();
        assert!(module.output_valid());
        assert!(module.retain_primal(&[1.0], &mut output).is_err());
        assert!(!module.output_valid());
        assert!(matches!(
            module.jvp_cached_primal(&[0.5], &mut output, &mut tangent),
            Err(ExecuteError::RetainedPrimalUnavailable)
        ));
        assert!(matches!(
            module.vjp_cached_primal(&[1.0, 1.0], &mut cotangent),
            Err(ExecuteError::RetainedPrimalUnavailable)
        ));
        module.reset().unwrap();
        module.retain_primal(&[-1.0], &mut output).unwrap();
        assert!(module.output_valid());
    });
}
