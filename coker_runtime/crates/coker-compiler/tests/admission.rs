//! Profile-specific admission tests; ordinary/QP admission lives in runtime.
use coker_bytecode::{
    encode_autodiff_module, required_reverse_tape_bytes, AutodiffBytecodeModule, AutodiffLayout,
    AutodiffMemoryRegion, BytecodeModule, GenericLayer, InputSpec, Layer, NonlinearOp, OutputSpec,
    Program, RowOp, ValidatedArtifact, WorkspaceRequirements,
};
#[cfg(feature = "autodiff")]
use coker_runtime::ExecuteError;
use coker_runtime::{BindError, Module};
use rkyv::util::AlignedVec;

fn sine_artifact() -> AlignedVec<16> {
    let module = BytecodeModule::new(
        WorkspaceRequirements {
            byte_len: 16,
            alignment: 16,
        },
        vec![Program::new(
            2,
            vec![InputSpec {
                workspace_offset: 0,
                length: 1,
            }],
            vec![OutputSpec {
                workspace_offset: 1,
                length: 1,
            }],
            vec![Layer::Generic(GenericLayer {
                in_offset: 0,
                in_length: 1,
                out_offset: 1,
                out_length: 1,
                ops: vec![RowOp {
                    first: 0,
                    second: u16::MAX,
                    op: NonlinearOp::Sin,
                }],
                literals: vec![],
            })],
        )],
    );
    let tape_bytes = required_reverse_tape_bytes(&module).unwrap();
    let tangent_offset = 16 + tape_bytes;
    let bytes = encode_autodiff_module(&AutodiffBytecodeModule {
        module,
        layout: AutodiffLayout {
            primal: AutodiffMemoryRegion {
                byte_offset: 0,
                byte_len: 16,
                alignment: 16,
            },
            reverse_tape: AutodiffMemoryRegion {
                byte_offset: 16,
                byte_len: tape_bytes,
                alignment: 16,
            },
            tangent: AutodiffMemoryRegion {
                byte_offset: tangent_offset,
                byte_len: 16,
                alignment: 16,
            },
            qp: None,
            byte_len: tangent_offset + 16,
            alignment: 16,
        },
    })
    .unwrap();
    let mut aligned = AlignedVec::<16>::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    aligned
}

fn workspace(byte_len: usize) -> AlignedVec<16> {
    let mut storage = AlignedVec::<16>::with_capacity(byte_len);
    storage.resize(byte_len, 0);
    storage
}

#[cfg(not(feature = "autodiff"))]
#[test]
fn validated_autodiff_profile_is_rejected_by_runtime_without_feature() {
    let bytes = sine_artifact();
    let validated = ValidatedArtifact::validate(bytes.as_slice()).unwrap();
    let mut storage = workspace(validated.workspace_requirements().byte_len as usize);
    assert!(matches!(
        Module::from_validated(validated, storage.as_mut_slice()),
        Err(BindError::UnsupportedProfile)
    ));
}

#[cfg(feature = "autodiff")]
#[test]
fn autodiff_safe_binding_uses_complete_profile_workspace() {
    let bytes = sine_artifact();
    let validated = ValidatedArtifact::validate(bytes.as_slice()).unwrap();
    let required = validated.workspace_requirements().byte_len as usize;
    // Ordinary storage omits retained tape/tangents; one byte short also fails.
    for actual in [16, required - 1] {
        let mut short = workspace(actual);
        assert!(matches!(
            Module::from_validated(validated, short.as_mut_slice()),
            Err(BindError::WorkspaceTooSmall { expected, actual: got })
                if expected == required && got == actual
        ));
    }
    let mut unaligned = workspace(required + 1);
    assert!(matches!(
        Module::from_validated(validated, &mut unaligned.as_mut_slice()[1..]),
        Err(BindError::WorkspaceMisaligned { required: 16 })
    ));
    let mut exact = workspace(required);
    let mut module = Module::from_validated(validated, exact.as_mut_slice()).unwrap();
    let mut output = [0.0];
    let mut tangent = [0.0];
    module
        .jvp(&[0.5], &[2.0], &mut output, &mut tangent)
        .unwrap();
    assert!((output[0] - 0.5_f32.sin()).abs() < 1.0e-6);
    assert!((tangent[0] - 2.0 * 0.5_f32.cos()).abs() < 1.0e-6);
}

#[cfg(feature = "autodiff")]
fn check_jvp_buffer_widths(cached: bool) {
    let bytes = sine_artifact();
    let validated = ValidatedArtifact::validate(bytes.as_slice()).unwrap();
    let mut storage = workspace(validated.workspace_requirements().byte_len as usize);
    let mut module = Module::from_validated(validated, storage.as_mut_slice()).unwrap();
    let mut primal = [0.0];
    if cached {
        module.retain_primal(&[0.5], &mut primal).unwrap();
    }
    // Input, output, seed, and tangent mismatches must leave both buffers intact.
    for (case, input, seed, output, tangent, actual_width) in [
        ("input", 0, 1, 1, 1, 0),
        ("output", 1, 1, 2, 1, 2),
        ("seed", 1, 0, 1, 1, 0),
        ("tangent", 1, 1, 1, 2, 2),
    ] {
        if cached && case == "input" {
            continue;
        }
        let mut values = [123.0; 2];
        let mut tangents = [456.0; 2];
        let result = if cached {
            module.jvp_cached_primal(
                &[1.0][..seed],
                &mut values[..output],
                &mut tangents[..tangent],
            )
        } else {
            module.jvp(
                &[0.5][..input],
                &[1.0][..seed],
                &mut values[..output],
                &mut tangents[..tangent],
            )
        };
        let widths = match result.unwrap_err() {
            ExecuteError::InputLength { expected, actual } if case == "input" => (expected, actual),
            ExecuteError::OutputLength { expected, actual } if case == "output" => {
                (expected, actual)
            }
            ExecuteError::TangentLength { expected, actual }
                if case == "seed" || case == "tangent" =>
            {
                (expected, actual)
            }
            error => panic!("wrong error for {case} (cached={cached}): {error:?}"),
        };
        assert_eq!(widths, (1, actual_width), "{case} (cached={cached})");
        assert_eq!(values, [123.0; 2]);
        assert_eq!(tangents, [456.0; 2]);
    }
    if !cached {
        let mut output = [0.0];
        let mut tangent = [0.0];
        module
            .jvp(&[0.5], &[1.0], &mut output, &mut tangent)
            .unwrap();
        assert!((output[0] - 0.5_f32.sin()).abs() < 1.0e-6);
        assert!((tangent[0] - 0.5_f32.cos()).abs() < 1.0e-6);
    }
}

#[cfg(feature = "autodiff")]
#[test]
fn jvp_rejects_all_bad_buffer_widths_before_writing_outputs() {
    check_jvp_buffer_widths(false);
}

#[cfg(feature = "autodiff")]
#[test]
fn cached_jvp_rejects_bad_buffer_widths_before_writing_outputs() {
    check_jvp_buffer_widths(true);
}

#[cfg(feature = "autodiff")]
#[test]
fn cached_vjp_rejects_bad_cotangent_widths_before_writing_output() {
    let bytes = sine_artifact();
    let validated = ValidatedArtifact::validate(bytes.as_slice()).unwrap();
    let mut storage = workspace(validated.workspace_requirements().byte_len as usize);
    let mut module = Module::from_validated(validated, storage.as_mut_slice()).unwrap();
    let mut primal = [0.0];
    for (seed, output) in [(0, 1), (1, 2)] {
        module.retain_primal(&[0.5], &mut primal).unwrap();
        let mut cotangent = [789.0; 2];
        assert!(matches!(
            module.vjp_cached_primal(&[1.0][..seed], &mut cotangent[..output]),
            Err(ExecuteError::TangentLength { expected: 1, actual })
                if actual == if seed == 0 { 0 } else { 2 }
        ));
        assert_eq!(cotangent, [789.0; 2]);
    }
    let mut input_cotangent = [789.0];
    module.retain_primal(&[0.5], &mut primal).unwrap();
    module
        .vjp_cached_primal(&[2.0], &mut input_cotangent)
        .unwrap();
    assert!((input_cotangent[0] - 2.0 * 0.5_f32.cos()).abs() < 1.0e-6);
}
