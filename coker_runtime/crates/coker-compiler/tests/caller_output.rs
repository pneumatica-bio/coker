use coker_bytecode::{CompiledArtifact, EmbeddedQpSettings};
use coker_compiler::PrivateQpProgram;
use coker_qp::QpSolveStatus;
use coker_runtime::{ExecuteError, ExecutionProfile, InstanceState, Module, QpDiagnostic};
#[path = "support/allocation.rs"]
mod allocation;
#[path = "support/qp.rs"]
mod qp_support;
use allocation::{allocation_free, counted};
use qp_support::{qp, settings, workspace};

fn artifact(
    programs: Vec<PrivateQpProgram>,
    calls: &[u32],
    settings: EmbeddedQpSettings,
) -> CompiledArtifact {
    let calls: Vec<_> = calls.iter().map(|&callee| (callee, 2)).collect();
    qp_support::compile(programs, &calls, settings)
}
fn assert_diagnostic(actual: QpDiagnostic, expected: QpDiagnostic) {
    assert_eq!(actual.executable_id, expected.executable_id);
    assert_eq!(actual.layer_index, expected.layer_index);
    assert_eq!(actual.status, expected.status);
    assert_eq!(actual.iterations, expected.iterations);
    assert_eq!(
        actual.primal_residual.to_bits(),
        expected.primal_residual.to_bits()
    );
    assert_eq!(
        actual.dual_residual.to_bits(),
        expected.dual_residual.to_bits()
    );
    assert_eq!(actual.certificate, expected.certificate);
    assert_eq!(actual.output_valid, expected.output_valid);
}
fn assert_report(actual: ExecutionProfile, expected: ExecutionProfile) {
    assert_eq!(actual.qp_status, expected.qp_status);
    assert_eq!(actual.qp_iterations, expected.qp_iterations);
    assert_eq!(
        actual.qp_primal_residual.to_bits(),
        expected.qp_primal_residual.to_bits()
    );
    assert_eq!(
        actual.qp_dual_residual.to_bits(),
        expected.qp_dual_residual.to_bits()
    );
    assert_eq!(actual.qp_certificate, expected.qp_certificate);
    assert_eq!(actual.qp_count, expected.qp_count);
    assert_eq!(actual.failed_qps, expected.failed_qps);
    assert_eq!(actual.layers, expected.layers);
    assert_eq!(actual.output_valid, expected.output_valid);
    assert_eq!(actual.output_materialization, 0);
}
fn assert_warm_state(actual: (Vec<f32>, Vec<f32>), expected: (Vec<f32>, Vec<f32>)) {
    for (actual, expected) in [(actual.0, expected.0), (actual.1, expected.1)] {
        assert_eq!(actual.len(), expected.len());
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }
}

#[test]
fn strict_success_writes_caller_storage_and_retains_real_warm_state_without_heap() {
    use coker_runtime::test_support::with_expected_embedded_warm_start;
    let artifact = artifact(vec![qp(true, false)], &[1], settings());
    let mut bytes = workspace(&artifact);
    let mut state =
        allocation_free(|| InstanceState::bind(artifact.validated(), bytes.as_mut_slice()))
            .unwrap();
    let mut caller = [91.0; 4];
    let mut records = [QpDiagnostic::default(); 2];
    let warm = {
        // SAFETY: the immutable artifact and fixed workspace remain owned here;
        // the transient Module is dropped before reborrowing the same state.
        let mut module = allocation_free(|| unsafe {
            state.reborrow(artifact.validated(), bytes.as_mut_slice())
        })
        .unwrap();
        let report = allocation_free(|| {
            module.execute_strict_diagnosed(&[3.0], &mut caller[1..3], &mut records)
        })
        .unwrap();
        assert!(report.output_valid && module.output_valid());
        assert_eq!(report.qp_count, 1);
        assert_eq!(records[0].status, QpSolveStatus::Solved);
        assert_eq!(records[1], QpDiagnostic::default());
        assert!(caller[1].abs() < 2e-2);
        assert!((caller[2] - 3.0).abs() < 2e-2);
        assert_eq!((caller[0], caller[3]), (91.0, 91.0));
        module
            .test_support_qp_warm_state(records[0].executable_id, records[0].layer_index)
            .unwrap()
    };
    // The bounds move from [2, 3] to [3, 4]. Retained multipliers enter
    // the next solve in its new normalized row units, without cold-starting.
    let mut expected_dual = warm.1;
    expected_dual[0] *= (1.0f32 / 3.0) / (1.0f32 / 4.0);
    expected_dual[1] *= (1.0f32 / 2.0) / (1.0f32 / 3.0);
    let before = bytes.to_vec();
    let (_, allocations) = counted(|| state.invalidate_results());
    assert_eq!(allocations, 0);
    assert!(!state.output_valid());
    assert_eq!(bytes.as_slice(), before);
    let mut module = unsafe { state.reborrow(artifact.validated(), bytes.as_mut_slice()) }.unwrap();
    let ((result, allocations), observed) =
        with_expected_embedded_warm_start(&warm.0, &expected_dual, || {
            counted(|| module.execute_strict_diagnosed(&[4.0], &mut caller[1..3], &mut records))
        });
    assert!(result.unwrap().output_valid);
    assert_eq!(allocations, 0);
    assert_eq!(observed, (true, true, true));
    assert!((caller[2] - 4.0).abs() < 2e-2);
    allocation_free(|| module.reset()).unwrap();
    assert!(!module.output_valid());
}

#[test]
fn strict_failure_completes_every_occurrence_and_preserves_first_failure_and_caller() {
    let artifact = artifact(
        vec![qp(true, true), qp(false, false)],
        &[1, 2, 1],
        settings(),
    );
    let mut strict_bytes = workspace(&artifact);
    let mut raw_bytes = workspace(&artifact);
    let mut strict =
        Module::from_validated(artifact.validated(), strict_bytes.as_mut_slice()).unwrap();
    let mut raw = Module::from_validated(artifact.validated(), raw_bytes.as_mut_slice()).unwrap();
    let mut caller = [91.0; 6];
    let mut diagnostic_output = [0.0; 6];
    let mut records = [QpDiagnostic::default(); 4];
    let mut raw_records = [QpDiagnostic::default(); 4];
    for target in [3.0, -2.0] {
        let expected = raw
            .execute_diagnosed(&[target], &mut diagnostic_output, &mut raw_records)
            .unwrap();
        let result = allocation_free(|| {
            strict.execute_strict_diagnosed(&[target], &mut caller, &mut records)
        });
        let Err(ExecuteError::QpOutcome { failure }) = result else {
            panic!("strict execution must reject infeasible output");
        };
        let report = failure.to_execution_profile();
        assert_report(
            report,
            ExecutionProfile {
                layers: Default::default(),
                ..expected
            },
        );
        assert_eq!(report.qp_count, 3);
        assert_eq!(report.failed_qps, 2);
        assert_eq!(
            failure.first_failure.status,
            QpSolveStatus::PrimalInfeasible
        );
        assert_diagnostic(failure.first_failure, records[0]);
        assert_eq!(records[1].status, QpSolveStatus::Solved);
        assert_eq!(records[2].status, QpSolveStatus::PrimalInfeasible);
        assert!(records[0].certificate.unwrap().valid);
        assert_eq!(records[3], QpDiagnostic::default());
        for (actual, expected) in records.iter().zip(raw_records) {
            assert_diagnostic(*actual, expected);
        }
        assert_eq!(caller, [91.0; 6]);
        assert!(!strict.output_valid());
        // Even later successful QPs update their actual retained solver state;
        // suppressing publication must not suppress execution or warm starts.
        for record in &records[..3] {
            assert_warm_state(
                strict
                    .test_support_qp_warm_state(record.executable_id, record.layer_index)
                    .unwrap(),
                raw.test_support_qp_warm_state(record.executable_id, record.layer_index)
                    .unwrap(),
            );
        }
    }
}

#[test]
fn strict_all_terminal_outcomes_have_exact_events_without_publishing_iterates() {
    for (qp_settings, input, expected_status) in
        std::iter::once((settings(), 3.0, QpSolveStatus::Solved))
            .chain(qp_support::terminal_failures())
    {
        let artifact = artifact(vec![qp(true, false)], &[1, 1], qp_settings);
        let mut strict_bytes = workspace(&artifact);
        let mut raw_bytes = workspace(&artifact);
        let mut strict =
            Module::from_validated(artifact.validated(), strict_bytes.as_mut_slice()).unwrap();
        let mut raw =
            Module::from_validated(artifact.validated(), raw_bytes.as_mut_slice()).unwrap();
        let mut caller = [73.0; 4];
        let mut diagnostic_output = [0.0; 4];
        let mut records = [QpDiagnostic::default(); 3];
        let mut raw_records = [QpDiagnostic::default(); 3];
        let expected = raw
            .execute_diagnosed(&[input], &mut diagnostic_output, &mut raw_records)
            .unwrap();
        assert_eq!(expected.qp_status, expected_status);
        let result = allocation_free(|| {
            strict.execute_strict_diagnosed(&[input], &mut caller, &mut records)
        });
        let report = if expected_status == QpSolveStatus::Solved {
            let report = result.unwrap();
            assert_eq!(caller, diagnostic_output);
            assert!(strict.output_valid());
            report
        } else {
            let Err(ExecuteError::QpOutcome { failure }) = result else {
                panic!("non-solved QP must return its typed aggregate");
            };
            assert_eq!(failure.first_failure.status, expected_status);
            assert_eq!(caller, [73.0; 4]);
            assert!(!strict.output_valid());
            failure.to_execution_profile()
        };
        assert_report(
            report,
            ExecutionProfile {
                layers: if expected_status == QpSolveStatus::Solved {
                    expected.layers
                } else {
                    Default::default()
                },
                ..expected
            },
        );
        for (actual, expected) in records.iter().zip(raw_records) {
            assert_diagnostic(*actual, expected);
        }
        assert_eq!(records[2], QpDiagnostic::default());
        for record in &records[..2] {
            assert_warm_state(
                strict
                    .test_support_qp_warm_state(record.executable_id, record.layer_index)
                    .unwrap(),
                raw.test_support_qp_warm_state(record.executable_id, record.layer_index)
                    .unwrap(),
            );
        }
    }
}

#[test]
fn strict_admission_rejects_before_changing_caller_records_or_warm_state() {
    let artifact = artifact(vec![qp(true, false)], &[1], settings());
    let mut bytes = workspace(&artifact);
    let mut module = Module::from_validated(artifact.validated(), bytes.as_mut_slice()).unwrap();
    let mut caller = [0.0; 2];
    let mut records = [QpDiagnostic::default(); 1];
    module
        .execute_strict_diagnosed(&[3.0], &mut caller, &mut records)
        .unwrap();
    let before_record = records[0];
    let before_warm = module
        .test_support_qp_warm_state(before_record.executable_id, before_record.layer_index)
        .unwrap();
    caller.fill(53.0);
    let ((input, output, diagnostics), allocations) = counted(|| {
        let input = module.execute_strict_diagnosed(&[], &mut caller, &mut records);
        let output = module.execute_strict_diagnosed(&[3.0], &mut caller[..1], &mut records);
        let diagnostics = module.execute_strict_diagnosed(&[3.0], &mut caller, &mut []);
        (input, output, diagnostics)
    });
    assert_eq!(allocations, 0);
    assert!(matches!(
        input,
        Err(ExecuteError::InputLength {
            expected: 1,
            actual: 0
        })
    ));
    assert!(matches!(
        output,
        Err(ExecuteError::OutputLength {
            expected: 2,
            actual: 1
        })
    ));
    assert!(matches!(
        diagnostics,
        Err(ExecuteError::DiagnosticsLength {
            expected: 1,
            actual: 0
        })
    ));
    assert_eq!(caller, [53.0; 2]);
    assert_diagnostic(records[0], before_record);
    assert!(module.output_valid());
    assert_warm_state(
        module
            .test_support_qp_warm_state(before_record.executable_id, before_record.layer_index)
            .unwrap(),
        before_warm,
    );
}
