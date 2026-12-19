#[cfg(feature = "autodiff")]
use coker_bytecode::BytecodeProfile;
use coker_bytecode::EmbeddedQpSettings;
use coker_compiler::typed_dag::{
    Builder, BuilderCapacities, OperationTag, StaticMapping, TypedDag,
};
use coker_compiler::{compile_mathematical_program_profiled, MathematicalProgramDeclaration};
#[cfg(feature = "autodiff")]
use coker_compiler::{compile_qp_program_profiled, PrivateQpProgram};
use coker_qp::QpSolveStatus;
use coker_runtime::{ExecuteError, Module, QpDiagnostic};
#[path = "support/artifact.rs"]
mod artifact_support;
use artifact_support::{qp_layer, workspace};

fn declaration(parameters: Vec<u32>, decision: u32) -> MathematicalProgramDeclaration {
    MathematicalProgramDeclaration {
        decision_inputs: vec![decision],
        parameter_inputs: parameters,
        cost_output: "cost".into(),
        constraint_metadata: Vec::new(),
    }
}

fn select(builder: &mut Builder, node: u32, decision: u32) {
    builder
        .push_node(node, OperationTag::Neg as u8, &[decision], &[3], None, None)
        .unwrap();
    builder
        .push_mapping(
            node,
            StaticMapping::Select {
                indices: vec![2, 0, 2],
            },
        )
        .unwrap();
}

fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (&actual, &expected) in actual.iter().zip(expected) {
        assert!(
            actual.is_finite() && (actual - expected).abs() < 3.0e-4,
            "actual={actual}, expected={expected}"
        );
    }
}

#[test]
fn selected_psd_cost_retains_the_unused_declared_coordinate_as_exact_zero() {
    let mut builder = Builder::new(BuilderCapacities {
        nodes: 3,
        operands: 3,
        constants: 0,
        scalars: 2,
        inputs: 1,
        outputs: 1,
        calls: 0,
    });
    builder
        .push_node(0, OperationTag::Value as u8, &[], &[3], None, None)
        .unwrap();
    builder.push_input("decision".into(), 0).unwrap();
    select(&mut builder, 1, 0);
    builder
        .push_node(2, OperationTag::Dot as u8, &[1, 1], &[], None, None)
        .unwrap();
    builder.push_output("cost".into(), 2).unwrap();
    let (artifact, diagnostics) = compile_mathematical_program_profiled(
        &builder.finish_tape().unwrap(),
        &declaration(Vec::new(), 0),
        EmbeddedQpSettings::default(),
    )
    .unwrap();
    assert_eq!(diagnostics.qp_variables, 3);
    assert_eq!(diagnostics.qp_p_nnz, 3);
    let layer = qp_layer(&artifact);
    assert_eq!(layer.p_pattern.indptr, [0, 1, 2, 3]);
    assert_eq!(layer.p_pattern.indices, [0, 1, 2]);
    assert_eq!(layer.coefficients.p, [2.0, 0.0, 4.0]);
    assert_eq!(layer.coefficients.q, [0.0; 3]);
    assert_eq!(layer.coefficients.r, 0.0);
    assert_eq!(layer.solver_plan.ldl_plan.p_to_kkt, [0, 1, 2]);
    assert_eq!(layer.solver_plan.ldl_plan.kkt_pattern.indptr, [0, 1, 2, 3]);
    assert_eq!(layer.solver_plan.ldl_plan.kkt_pattern.indices, [0, 1, 2]);
    let mut bytes = workspace(&artifact);
    let mut module = Module::from_validated(artifact.validated(), bytes.as_mut_slice()).unwrap();
    let mut output = [f32::NAN; 4];
    let mut records = [QpDiagnostic::default(); 1];
    let report = module
        .execute_diagnosed(&[], &mut output, &mut records)
        .unwrap();
    assert_eq!(report.qp_status, QpSolveStatus::Solved);
    assert_eq!(report.qp_count, 1);
    assert!(report.output_valid && records[0].output_valid);
    assert!(records[0].certificate.is_none());
    close(&output, &[0.0; 4]);
}

// weight * ||select(x, [2, 0, 2]) - 1||^2. Both supplied parameters
// survive in their explicit declaration order, including the unused vector.
fn weighted_shifted_qp() -> (TypedDag, MathematicalProgramDeclaration) {
    let mut builder = Builder::new(BuilderCapacities {
        nodes: 8,
        operands: 7,
        constants: 1,
        scalars: 9,
        inputs: 3,
        outputs: 1,
        calls: 0,
    });
    builder
        .push_node(0, OperationTag::Value as u8, &[], &[], None, None)
        .unwrap();
    builder.push_input("weight".into(), 0).unwrap();
    builder
        .push_node(1, OperationTag::Value as u8, &[], &[3], None, None)
        .unwrap();
    builder.push_input("decision".into(), 1).unwrap();
    builder
        .push_node(2, OperationTag::Value as u8, &[], &[2], None, None)
        .unwrap();
    builder.push_input("unused_parameter".into(), 2).unwrap();
    select(&mut builder, 3, 1);
    builder.push_constant(&[1.0; 3], &[3]).unwrap();
    builder
        .push_node(4, OperationTag::Value as u8, &[], &[3], Some(0), None)
        .unwrap();
    builder
        .push_node(5, OperationTag::Sub as u8, &[3, 4], &[3], None, None)
        .unwrap();
    builder
        .push_node(6, OperationTag::Dot as u8, &[5, 5], &[], None, None)
        .unwrap();
    builder
        .push_node(7, OperationTag::Mul as u8, &[6, 0], &[], None, None)
        .unwrap();
    builder.push_output("cost".into(), 7).unwrap();
    (builder.finish_tape().unwrap(), declaration(vec![2, 0], 1))
}

#[test]
fn regularized_solve_keeps_parameter_abi_and_csc_update_slots() {
    let (dag, declaration) = weighted_shifted_qp();
    let (artifact, _) =
        compile_mathematical_program_profiled(&dag, &declaration, EmbeddedQpSettings::default())
            .unwrap();
    let layer = qp_layer(&artifact);
    assert_eq!(layer.p_pattern.indptr, [0, 1, 2, 3]);
    assert_eq!(layer.coefficients.p, [0.0; 3]);
    let mut p_destinations: Vec<_> = layer
        .coefficients
        .updates
        .p
        .iter()
        .flat_map(|update| update.destinations.iter().copied())
        .collect();
    p_destinations.sort_unstable();
    assert_eq!(p_destinations, [0, 2]);
    assert_eq!(layer.solver_plan.ldl_plan.p_to_kkt, [0, 1, 2]);
    let mut bytes = workspace(&artifact);
    let mut module = Module::from_validated(artifact.validated(), bytes.as_mut_slice()).unwrap();
    for weight in [2.0, 0.5, 4.0] {
        module.reset().unwrap();
        let mut output = [f32::NAN; 4];
        let mut records = [QpDiagnostic::default(); 1];
        let report = module
            .execute_diagnosed(&[8.0, -7.0, weight], &mut output, &mut records)
            .unwrap();
        assert_eq!(report.qp_status, QpSolveStatus::Solved);
        assert_eq!(records[0].status, QpSolveStatus::Solved);
        assert!(report.qp_iterations > 0);
        assert!(report.output_valid && module.output_valid());
        assert!(records[0].certificate.is_none());
        assert!(records[0].primal_residual.is_finite());
        assert!(records[0].dual_residual.is_finite());
        close(&output, &[0.0, 1.0, 0.0, 1.0]);
        let mut repeated = [f32::NAN; 4];
        module.reset().unwrap();
        module.execute(&[8.0, -7.0, weight], &mut repeated).unwrap();
        assert_eq!(output, repeated);
    }
}

#[test]
fn excessive_pivot_tolerance_reports_numerical_failure_without_publishing_outputs() {
    let (dag, declaration) = weighted_shifted_qp();
    let (artifact, _) = compile_mathematical_program_profiled(
        &dag,
        &declaration,
        EmbeddedQpSettings {
            pmm_enabled: false,
            ldl_pivot_tolerance: 1.0e30,
            ..EmbeddedQpSettings::default()
        },
    )
    .unwrap();
    let mut bytes = workspace(&artifact);
    let mut module = Module::from_validated(artifact.validated(), bytes.as_mut_slice()).unwrap();
    let mut output = [91.0; 4];
    let mut records = [QpDiagnostic::default(); 1];
    let report = module
        .execute_diagnosed(&[8.0, -7.0, 2.0], &mut output, &mut records)
        .unwrap();
    assert_eq!(report.qp_status, QpSolveStatus::NumericalFailure);
    assert_eq!(records[0].status, QpSolveStatus::NumericalFailure);
    assert!(!report.output_valid && !module.output_valid());
    assert!(!records[0].output_valid);
    assert!(records[0].certificate.is_none());
    assert!(records[0].primal_residual.is_finite());
    assert!(records[0].dual_residual.is_finite());
    output.fill(73.0);
    assert!(matches!(module.execute(&[8.0, -7.0, 2.0], &mut output),
        Err(ExecuteError::QpOutcome { failure })
        if failure.first_failure.status == QpSolveStatus::NumericalFailure));
    assert_eq!(output, [73.0; 4]);
}

#[test]
fn disabled_adaptive_pmm_keeps_initial_positive_regularization() {
    let (dag, declaration) = weighted_shifted_qp();
    let (artifact, _) = compile_mathematical_program_profiled(
        &dag,
        &declaration,
        EmbeddedQpSettings {
            pmm_enabled: false,
            pmm_rho: 1e-8,
            pmm_rho_min: 1e-8,
            ..EmbeddedQpSettings::default()
        },
    )
    .unwrap();
    let mut bytes = workspace(&artifact);
    let mut module = Module::from_validated(artifact.validated(), bytes.as_mut_slice()).unwrap();
    let mut output = [f32::NAN; 4];
    let mut records = [QpDiagnostic::default(); 1];
    let report = module
        .execute_diagnosed(&[8.0, -7.0, 2.0], &mut output, &mut records)
        .unwrap();
    assert_eq!(report.qp_status, QpSolveStatus::Solved);
    assert!(report.output_valid && records[0].output_valid);
    assert!(records[0].certificate.is_none());
    close(&output, &[0.0, 1.0, 0.0, 1.0]);
}

#[cfg(feature = "autodiff")]
#[test]
fn objective_unused_coordinate_with_unique_equality_preserves_analytic_derivatives() {
    // ||select(x, [2, 0, 2]) - target||^2 + target^2, subject to x[1] = 0.
    // Fixing the objective-unused coordinate gives a nonsingular derivative KKT.
    let mut builder = Builder::new(BuilderCapacities {
        nodes: 9,
        operands: 10,
        constants: 0,
        scalars: 4,
        inputs: 3,
        outputs: 2,
        calls: 0,
    });
    builder
        .push_node(0, OperationTag::Value as u8, &[], &[], None, None)
        .unwrap();
    builder.push_input("target".into(), 0).unwrap();
    builder
        .push_node(1, OperationTag::Value as u8, &[], &[3], None, None)
        .unwrap();
    builder.push_input("decision".into(), 1).unwrap();
    builder
        .push_node(2, OperationTag::Value as u8, &[], &[2], None, None)
        .unwrap();
    builder.push_input("unused_parameter".into(), 2).unwrap();
    select(&mut builder, 3, 1);
    builder
        .push_node(4, OperationTag::Sub as u8, &[3, 0], &[3], None, None)
        .unwrap();
    builder
        .push_node(5, OperationTag::Dot as u8, &[4, 4], &[], None, None)
        .unwrap();
    builder
        .push_node(6, OperationTag::Mul as u8, &[0, 0], &[], None, None)
        .unwrap();
    builder
        .push_node(7, OperationTag::Add as u8, &[5, 6], &[], None, None)
        .unwrap();
    builder.push_output("cost".into(), 7).unwrap();
    builder
        .push_node(8, OperationTag::Neg as u8, &[1], &[], None, None)
        .unwrap();
    builder
        .push_mapping(8, StaticMapping::Select { indices: vec![1] })
        .unwrap();
    builder.push_output("fixed_unused".into(), 8).unwrap();
    let mut declaration = declaration(vec![2, 0], 1);
    declaration
        .constraint_metadata
        .push(coker_compiler::ConstraintOutputMetadata {
            label: "fixed_unused".into(),
            constraint_index: 0,
            row: 0,
            side: coker_compiler::ConstraintSide::Equality,
        });
    let qp = PrivateQpProgram {
        dag: builder.finish_tape().unwrap(),
        declaration,
        direct_output_nodes: vec![1, 7, 1],
        settings: Some(EmbeddedQpSettings::default()),
    };
    let (artifact, _) = compile_qp_program_profiled(
        &qp,
        &[],
        EmbeddedQpSettings::default(),
        BytecodeProfile::Autodiff,
    )
    .unwrap();
    let layer = qp_layer(&artifact);
    assert_eq!((layer.e_pattern.nrows, layer.e_pattern.ncols), (1, 3));
    assert_eq!((layer.g_pattern.nrows, layer.g_pattern.ncols), (0, 3));
    assert_eq!(layer.e_pattern.indptr, [0, 0, 1, 1]);
    assert_eq!(layer.e_pattern.indices, [0]);
    assert_eq!(layer.g_pattern.indptr, [0, 0, 0, 0]);
    assert!(layer.coefficients.g.is_empty());
    assert!(layer.coefficients.h.is_empty());
    let mut bytes = workspace(&artifact);
    let mut module = Module::from_validated(artifact.validated(), bytes.as_mut_slice()).unwrap();
    let mut output = [f32::NAN; 7];
    module.execute(&[8.0, -7.0, 3.0], &mut output).unwrap();
    close(&output, &[3.0, 0.0, 3.0, 9.0, 3.0, 0.0, 3.0]);
    module.reset().unwrap();
    let mut tangent = [f32::NAN; 7];
    module
        .jvp(
            &[8.0, -7.0, 3.0],
            &[11.0, -13.0, 0.5],
            &mut output,
            &mut tangent,
        )
        .unwrap();
    close(&output, &[3.0, 0.0, 3.0, 9.0, 3.0, 0.0, 3.0]);
    close(&tangent, &[0.5, 0.0, 0.5, 3.0, 0.5, 0.0, 0.5]);
    let mut cotangent = [f32::NAN; 3];
    module
        .vjp(
            &[8.0, -7.0, 3.0],
            &mut output,
            &[1.0, 7.0, 2.0, 3.0, 4.0, 11.0, 5.0],
            &mut cotangent,
        )
        .unwrap();
    close(&output, &[3.0, 0.0, 3.0, 9.0, 3.0, 0.0, 3.0]);
    close(&cotangent, &[0.0, 0.0, 30.0]);
}
