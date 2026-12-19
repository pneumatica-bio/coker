use crate::allocation_test_support::assert_allocation_free;
use crate::ModuleBuilder;
#[cfg(feature = "autodiff")]
use coker_bytecode::{
    encode_autodiff_module, required_reverse_tape_bytes, AutodiffBytecodeModule, AutodiffLayout,
    AutodiffMemoryRegion,
};
use coker_bytecode::{
    encode_module, BilinearLayer, BilinearTerms, BytecodeModule, EvaluateInputBinding,
    EvaluateLayer, EvaluateOutputBinding, GenericLayer, InputSpec, Layer, NonlinearOp, OutputSpec,
    Program, ResidualBilinearLayer, RowOp, WorkspaceRequirements,
};
use rkyv::util::AlignedVec;

#[repr(align(16))]
struct Workspace([u8; 4096]);

fn requirements() -> WorkspaceRequirements {
    WorkspaceRequirements {
        byte_len: 4096,
        alignment: 16,
    }
}

fn archive(module: &BytecodeModule) -> AlignedVec<16> {
    let bytes = encode_module(module).unwrap();
    let mut aligned = AlignedVec::<16>::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    aligned
}

fn bind<'bytes, 'workspace>(
    bytes: &'bytes [u8],
    workspace: &'workspace mut Workspace,
) -> crate::Module<'bytes, 'workspace> {
    // SAFETY: callers retain aligned, compiler-encoded archives and workspace.
    unsafe {
        ModuleBuilder::from_bytes(bytes)
            .bind_workspace(&mut workspace.0)
            .build()
    }
    .unwrap()
}

fn sine_program() -> Program {
    Program::new(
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
    )
}
#[cfg(feature = "autodiff")]
fn autodiff_archive(module: BytecodeModule) -> (AlignedVec<16>, usize) {
    let primal_bytes = module.workspace.byte_len;
    let tape_bytes = required_reverse_tape_bytes(&module).unwrap();
    let tangent_offset = primal_bytes + tape_bytes;
    let workspace_bytes = tangent_offset + primal_bytes;
    let wrapped = AutodiffBytecodeModule {
        module,
        layout: AutodiffLayout {
            primal: AutodiffMemoryRegion {
                byte_offset: 0,
                byte_len: primal_bytes,
                alignment: 16,
            },
            reverse_tape: AutodiffMemoryRegion {
                byte_offset: primal_bytes,
                byte_len: tape_bytes,
                alignment: 16,
            },
            tangent: AutodiffMemoryRegion {
                byte_offset: tangent_offset,
                byte_len: primal_bytes,
                alignment: 16,
            },
            qp: None,
            byte_len: workspace_bytes,
            alignment: 16,
        },
    };
    let bytes = encode_autodiff_module(&wrapped).unwrap();
    let mut aligned = AlignedVec::<16>::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    (aligned, workspace_bytes as usize)
}

#[cfg(feature = "autodiff")]
#[test]
fn standard_artifact_rejects_jvp() {
    let module = BytecodeModule::new(requirements(), vec![sine_program()]);
    let bytes = archive(&module);
    let mut storage = Workspace([0; 4096]);
    let mut runtime = bind(&bytes, &mut storage);
    let mut output = [0.0];
    let mut output_tangent = [0.0];
    assert!(matches!(
        runtime.jvp(&[0.5], &[1.0], &mut output, &mut output_tangent),
        Err(crate::ExecuteError::StandardArtifact)
    ));
}

#[cfg(feature = "autodiff")]
#[test]
fn autodiff_generic_sine_jvp_matches_analytic_derivative() {
    let module = BytecodeModule::new(requirements(), vec![sine_program()]);
    let (bytes, workspace_bytes) = autodiff_archive(module);
    let mut storage = AlignedVec::<16>::with_capacity(workspace_bytes);
    storage.resize(workspace_bytes, 0);
    let validated = coker_bytecode::ValidatedArtifact::validate(bytes.as_slice()).unwrap();
    let mut runtime = crate::Module::from_validated(validated, storage.as_mut_slice()).unwrap();
    let mut output = [0.0];
    let mut output_tangent = [0.0];
    runtime
        .jvp(&[0.5], &[2.0], &mut output, &mut output_tangent)
        .unwrap();
    assert!((output[0] - crate::math::sinf(0.5)).abs() < 1.0e-6);
    assert!((output_tangent[0] - 2.0 * crate::math::cosf(0.5)).abs() < 1.0e-6);
    runtime.retain_primal(&[0.5], &mut output).unwrap();
    let mut input_adjoint = [0.0];
    runtime
        .vjp_cached_primal(&[3.0], &mut input_adjoint)
        .unwrap();
    assert!((input_adjoint[0] - 3.0 * crate::math::cosf(0.5)).abs() < 1.0e-6);
}
#[cfg(feature = "autodiff")]
#[test]
fn autodiff_vjp_accumulates_nested_call_cotangents() {
    let callee = sine_program();
    let module = BytecodeModule::from_executables_with_constants(
        requirements(),
        vec![],
        vec![
            coker_bytecode::Executable::Program(Program::new(
                4,
                vec![InputSpec {
                    workspace_offset: 0,
                    length: 1,
                }],
                vec![OutputSpec {
                    workspace_offset: 3,
                    length: 1,
                }],
                vec![
                    Layer::Evaluate(EvaluateLayer {
                        callee_function_id: 1,
                        input_bindings: vec![EvaluateInputBinding::Workspace { offset: 0 }],
                        output_bindings: vec![EvaluateOutputBinding {
                            destination_offset: 1,
                        }],
                    }),
                    Layer::Evaluate(EvaluateLayer {
                        callee_function_id: 1,
                        input_bindings: vec![EvaluateInputBinding::Workspace { offset: 0 }],
                        output_bindings: vec![EvaluateOutputBinding {
                            destination_offset: 2,
                        }],
                    }),
                    Layer::Bilinear(BilinearLayer {
                        in_offset: 0,
                        in_length: 3,
                        out_offset: 3,
                        out_length: 1,
                        terms: BilinearTerms {
                            row_offsets: vec![0, 2],
                            left: vec![1, 2],
                            right: vec![u16::MAX, u16::MAX],
                            coefficient: vec![1.0, 1.0],
                        },
                    }),
                ],
            )),
            coker_bytecode::Executable::Program(callee),
        ],
    );
    let (bytes, workspace_bytes) = autodiff_archive(module);
    let mut storage = AlignedVec::<16>::with_capacity(workspace_bytes);
    storage.resize(workspace_bytes, 0);
    let validated = coker_bytecode::ValidatedArtifact::validate(bytes.as_slice()).unwrap();
    let mut runtime = crate::Module::from_validated(validated, storage.as_mut_slice()).unwrap();
    let x = 0.5;
    let mut output = [0.0];
    runtime.retain_primal(&[x], &mut output).unwrap();
    let mut input_cotangent = [0.0];
    runtime
        .vjp_cached_primal(&[1.0], &mut input_cotangent)
        .unwrap();
    assert!((output[0] - 2.0 * crate::math::sinf(x)).abs() < 1.0e-6);
    assert!((input_cotangent[0] - 2.0 * crate::math::cosf(x)).abs() < 1.0e-6);
}

#[test]
fn direct_module_executes_homogeneous_bilinear_polynomial() {
    let module = BytecodeModule::new(
        requirements(),
        vec![Program::new(
            6,
            vec![InputSpec {
                workspace_offset: 0,
                length: 2,
            }],
            vec![OutputSpec {
                workspace_offset: 2,
                length: 4,
            }],
            vec![Layer::Bilinear(BilinearLayer {
                in_offset: 0,
                in_length: 2,
                out_offset: 2,
                out_length: 4,
                terms: BilinearTerms {
                    row_offsets: vec![0, 2, 4, 5, 6],
                    left: vec![0, 1, 0, 1, 0, 0],
                    right: vec![u16::MAX, u16::MAX, u16::MAX, u16::MAX, u16::MAX, 1],
                    coefficient: vec![1.0, 1.0, 1.0, -1.0, -1.0, 1.0],
                },
            })],
        )],
    );
    let bytes = archive(&module);
    let mut storage = Workspace([0; 4096]);
    let mut runtime = bind(&bytes, &mut storage);
    let mut output = [0.0; 4];
    assert_allocation_free(|| runtime.execute(&[3.0, 2.0], &mut output).unwrap());
    assert_eq!(output, [5.0, 1.0, -3.0, 6.0]);
}

#[test]
fn direct_module_executes_private_nonlinear_call() {
    let module = BytecodeModule::from_executables_with_constants(
        requirements(),
        vec![1.0],
        vec![
            coker_bytecode::Executable::Program(Program::new(
                1,
                vec![],
                vec![OutputSpec {
                    workspace_offset: 0,
                    length: 1,
                }],
                vec![Layer::Evaluate(EvaluateLayer {
                    callee_function_id: 1,
                    input_bindings: vec![EvaluateInputBinding::Constant { start: 0 }],
                    output_bindings: vec![EvaluateOutputBinding {
                        destination_offset: 0,
                    }],
                })],
            )),
            coker_bytecode::Executable::Program(sine_program()),
        ],
    );
    let bytes = archive(&module);
    let mut storage = Workspace([0; 4096]);
    let mut runtime = bind(&bytes, &mut storage);
    let mut output = [0.0];
    runtime.execute(&[], &mut output).unwrap();
    assert!((output[0] - crate::math::sinf(1.0)).abs() < 1.0e-6);
}

#[test]
fn residual_rows_observe_prior_row_updates() {
    let module = BytecodeModule::new(
        requirements(),
        vec![Program::new(
            2,
            vec![],
            vec![OutputSpec {
                workspace_offset: 0,
                length: 2,
            }],
            vec![Layer::ResidualBilinear(ResidualBilinearLayer {
                inout_offset: 0,
                inout_length: 2,
                terms: BilinearTerms {
                    row_offsets: vec![0, 1, 2],
                    left: vec![u16::MAX, 0],
                    right: vec![u16::MAX, u16::MAX],
                    coefficient: vec![1.0, 1.0],
                },
            })],
        )],
    );
    let bytes = archive(&module);
    let mut storage = Workspace([0; 4096]);
    let mut runtime = bind(&bytes, &mut storage);
    let mut output = [0.0; 2];
    runtime.execute(&[], &mut output).unwrap();
    assert_eq!(output, [1.0, 1.0]);
}
