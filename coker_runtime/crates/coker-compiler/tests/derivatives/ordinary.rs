use super::*;

#[test]
fn ordinary_nested_cached_derivatives_match_analytic_and_finite_difference() {
    let square = scalar_dag(
        vec![OperationTag::Value, OperationTag::Mul],
        vec![0, 0],
        vec![0, 2],
        vec![u32::MAX; 2],
        &[(0, "x")],
        &[(1, "square")],
    );
    let artifact = compile(vec![repeated_call(1, 1), square], Vec::new());
    let input = [1.2, -0.7];
    let direction = [0.3, -0.2];
    let finite_difference = independent_directional_difference(&artifact, &input, &direction, 2);
    with_module(&artifact, |module| {
        let mut output = [0.0; 2];
        let mut tangent = [0.0; 2];
        let mut cotangent = [0.0; 2];
        assert!(matches!(
            module.jvp_cached_primal(&direction, &mut output, &mut tangent),
            Err(ExecuteError::RetainedPrimalUnavailable)
        ));
        assert!(matches!(
            module.vjp_cached_primal(&[2.0, -3.0], &mut cotangent),
            Err(ExecuteError::RetainedPrimalUnavailable)
        ));
        module.retain_primal(&input, &mut output).unwrap();
        for direction in [direction, [-0.4, 0.6], [0.0, 0.0]] {
            module
                .jvp_cached_primal(&direction, &mut output, &mut tangent)
                .unwrap();
            close(&output, &[1.44, 0.49], ORDINARY_TOLERANCE);
            close(
                &tangent,
                &[2.4 * direction[0], -1.4 * direction[1]],
                ORDINARY_TOLERANCE,
            );
            module
                .vjp_cached_primal(&[2.0, -3.0], &mut cotangent)
                .unwrap();
            close(&cotangent, &[4.8, 4.2], ORDINARY_TOLERANCE);
        }
        module
            .jvp_cached_primal(&direction, &mut output, &mut tangent)
            .unwrap();
        close(&tangent, &finite_difference, FINITE_DIFFERENCE_TOLERANCE);
        module.execute(&[-2.0, 0.5], &mut output).unwrap();
        assert!(matches!(
            module.vjp_cached_primal(&[1.0, 1.0], &mut cotangent),
            Err(ExecuteError::RetainedPrimalUnavailable)
        ));
        module.retain_primal(&input, &mut output).unwrap();
        module.reset().unwrap();
        assert!(matches!(
            module.jvp_cached_primal(&direction, &mut output, &mut tangent),
            Err(ExecuteError::RetainedPrimalUnavailable)
        ));
        module.retain_primal(&input, &mut output).unwrap();
        assert!(module.retain_primal(&[], &mut output).is_err());
        assert!(matches!(
            module.vjp_cached_primal(&[1.0, 1.0], &mut cotangent),
            Err(ExecuteError::RetainedPrimalUnavailable)
        ));
    });
}

#[test]
fn in_place_residual_cached_jvp_and_vjp_restore_primal_and_tape() {
    let ordinary = BytecodeModule::new(
        workspace(8),
        vec![Program::new(
            2,
            vec![input(0, 2)],
            vec![output(0, 2)],
            vec![Layer::ResidualBilinear(ResidualBilinearLayer {
                inout_offset: 0,
                inout_length: 2,
                terms: BilinearTerms {
                    row_offsets: vec![0, 1, 2],
                    left: vec![0, 0],
                    right: vec![1, 1],
                    coefficient: vec![1.0, 1.0],
                },
            })],
        )],
    );
    let artifact = ordinary_autodiff_artifact(ordinary);
    // Sequential residual rows: u=x(1+y), v=y(1+u).
    let (x, y) = (0.7, 0.4);
    let primal = [x * (1.0 + y), y * (1.0 + x * (1.0 + y))];
    let jacobian = [[1.0 + y, x], [y * (1.0 + y), 1.0 + x + 2.0 * x * y]];
    let direction = [0.3, -0.2];
    check_derivatives(
        &artifact,
        [x, y],
        primal,
        jacobian,
        [2.0, -3.0],
        &[direction; 4],
        ORDINARY_TOLERANCE,
    );
    check_directional_difference::<2, 2>(&artifact, [x, y], direction);
}

#[test]
fn ordinary_nonlinear_one_pass_and_cached_derivatives_match_analytic() {
    let dag = scalar_dag(
        vec![
            OperationTag::Value,
            OperationTag::Mul,
            OperationTag::Mul,
            OperationTag::Sin,
        ],
        vec![0, 0, 1, 0, 0],
        vec![0, 2, 2, 1],
        vec![u32::MAX; 4],
        &[(0, "x")],
        &[(2, "cube"), (3, "sine")],
    );
    let artifact = compile(vec![dag], Vec::new());
    let x = 0.8_f32;
    let direction = [-0.35];
    check_derivatives(
        &artifact,
        [x],
        [x * x * x, x.sin()],
        [[3.0 * x * x], [x.cos()]],
        [1.7, -0.6],
        &[direction; 4],
        ORDINARY_TOLERANCE,
    );
    check_directional_difference::<1, 2>(&artifact, [x], direction);
}
