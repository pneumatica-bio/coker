use coker_bytecode::{
    required_qp_execution_capacity, ArtifactLoadError, BytecodeError, BytecodeModule,
    BytecodeProfile, CompiledArtifact, EmbeddedQpSettings, EvaluateInputBinding, EvaluateLayer,
    EvaluateOutputBinding, Executable, Layer, Program, QpExecutionCapacityError, ValidatedArtifact,
    WorkspaceRequirements, ARCHIVE_MAX_QP_EXECUTIONS, BYTECODE_MAGIC, BYTECODE_VERSION,
};
use coker_compiler::{compile_module_composition_with_profile, ModuleComposition};
use coker_runtime::{ExecuteError, Module, ModuleBuilder};

#[path = "support/qp.rs"]
mod qp_support;

fn composition() -> ModuleComposition {
    ModuleComposition {
        ordinary_programs: vec![qp_support::entry_calls(&[(1, 2)])],
        qp_programs: vec![qp_support::qp(false, false)],
    }
}

fn compiled(profile: BytecodeProfile) -> CompiledArtifact {
    compile_module_composition_with_profile(&composition(), EmbeddedQpSettings::default(), profile)
        .unwrap()
}

// Prefix a physical DAG with two edges to the same child at each level.
// Only the scalar call frames grow; persistent QP storage is rebased after them.
fn repeated_child(mut module: BytecodeModule, levels: usize) -> BytecodeModule {
    let entry = module.entry_program().unwrap().clone();
    let alignment = u32::from(module.workspace.alignment);
    let frame_bytes = (entry.local_scalar_slots * 4).div_ceil(alignment) * alignment;
    let extra_bytes = frame_bytes * levels as u32;
    for executable in &mut module.executables {
        let Executable::Program(program) = executable;
        for layer in &mut program.intermediate_layers {
            match layer {
                Layer::Evaluate(call) => call.callee_function_id += levels as u16,
                Layer::Qp(qp) => {
                    for region in [
                        &mut qp.coefficient_region,
                        &mut qp.output_region,
                        &mut qp.state_region,
                        &mut qp.solver_region,
                    ] {
                        region.byte_offset += extra_bytes;
                    }
                }
                _ => {}
            }
        }
    }
    let mut executables = Vec::with_capacity(levels + module.executables.len());
    for id in 0..levels {
        let call = Layer::Evaluate(EvaluateLayer {
            callee_function_id: (id + 1) as u16,
            input_bindings: entry
                .input_specs
                .iter()
                .map(|spec| EvaluateInputBinding::Workspace {
                    offset: spec.workspace_offset,
                })
                .collect(),
            output_bindings: entry
                .output_specs
                .iter()
                .map(|spec| EvaluateOutputBinding {
                    destination_offset: spec.workspace_offset,
                })
                .collect(),
        });
        executables.push(Executable::Program(Program::new(
            frame_bytes / 4,
            entry.input_specs.clone(),
            entry.output_specs.clone(),
            vec![call.clone(), call],
        )));
    }
    executables.extend(module.executables);
    module.executables = executables;
    module.workspace.byte_len += extra_bytes;
    module
}

fn raw_standard(module: &BytecodeModule, encoded_count: u32) -> Vec<u8> {
    let payload = rkyv::to_bytes::<rkyv::rancor::Error>(module).unwrap();
    let mut bytes = BYTECODE_MAGIC.to_vec();
    bytes.extend_from_slice(&BYTECODE_VERSION.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(&encoded_count.to_le_bytes());
    bytes.extend_from_slice(&payload);
    bytes
}

#[test]
fn sixty_level_repeated_child_zero_qp_graph_binds_without_expansion() {
    let leaf = BytecodeModule::new(
        WorkspaceRequirements {
            byte_len: 16,
            alignment: 16,
        },
        vec![Program::new(4, vec![], vec![], vec![])],
    );
    let graph = repeated_child(leaf, 60);
    // 61 physical nodes and 120 edges represent 2^60 entry-to-leaf paths.
    // Counting memoizes each executable, and binding consumes only this header.
    assert_eq!(required_qp_execution_capacity(&graph), Ok(0));
    let artifact = CompiledArtifact::finalize(graph).unwrap();
    let validated = ValidatedArtifact::validate(artifact.as_bytes()).unwrap();
    assert_eq!(validated.qp_execution_capacity(), 0);
    let mut workspace = rkyv::util::AlignedVec::<16>::new();
    workspace.resize(validated.workspace_requirements().byte_len as usize, 0);
    let mut module = Module::from_validated(validated, workspace.as_mut_slice()).unwrap();
    // Exercise the callable binding, but reject before executing the huge DAG.
    assert!(matches!(
        module.execute(&[1.0], &mut []),
        Err(ExecuteError::InputLength {
            expected: 0,
            actual: 1
        })
    ));
    // The trusted path must use the identical encoded count with no host scratch.
    let mut trusted = unsafe {
        ModuleBuilder::from_bytes(artifact.as_bytes())
            .bind_workspace(workspace.as_mut_slice())
            .build()
    }
    .unwrap();
    assert!(matches!(
        trusted.execute(&[1.0], &mut []),
        Err(ExecuteError::InputLength { .. })
    ));
}

#[test]
fn qp_dag_count_admission_is_exact_and_typed() {
    let artifact = compiled(BytecodeProfile::Standard);
    let module =
        rkyv::deserialize::<BytecodeModule, rkyv::rancor::Error>(artifact.validated().module())
            .unwrap();
    let admitted = repeated_child(module.clone(), 20);
    assert_eq!(
        required_qp_execution_capacity(&admitted),
        Ok(ARCHIVE_MAX_QP_EXECUTIONS)
    );
    let admitted = CompiledArtifact::finalize(admitted).unwrap();
    assert_eq!(
        admitted.validated().qp_execution_capacity(),
        ARCHIVE_MAX_QP_EXECUTIONS as usize
    );
    for (levels, expected) in [
        (
            21,
            QpExecutionCapacityError::ResourceLimit {
                required: 1 << 21,
                maximum: ARCHIVE_MAX_QP_EXECUTIONS,
            },
        ),
        (32, QpExecutionCapacityError::Overflow),
    ] {
        let rejected = repeated_child(module.clone(), levels);
        assert_eq!(required_qp_execution_capacity(&rejected), Err(expected));
        assert!(matches!(
            CompiledArtifact::finalize(rejected.clone()),
            Err(BytecodeError::QpExecutionCapacity(error)) if error == expected
        ));
        assert!(matches!(
            coker_bytecode::LoadedArtifact::from_bytes(&raw_standard(&rejected, 0)).validate(),
            Err(ArtifactLoadError::QpExecutionCapacity { source }) if source == expected
        ));
    }
}

#[cfg(feature = "autodiff")]
#[test]
fn composed_qp_autodiff_layout_is_aligned_and_tape_is_canonical() {
    let artifact = compiled(BytecodeProfile::Autodiff);
    let checked = ValidatedArtifact::validate(artifact.as_bytes()).unwrap();
    assert_eq!(checked.qp_execution_capacity(), 1);
    let archive = artifact.view_autodiff().unwrap();
    let owned = rkyv::deserialize::<BytecodeModule, rkyv::rancor::Error>(&archive.module).unwrap();
    assert_eq!(
        archive.layout.reverse_tape.byte_len.to_native(),
        coker_bytecode::required_reverse_tape_bytes(&owned).unwrap()
    );
    let alignment = u32::from(archive.layout.alignment.to_native());
    assert_eq!(archive.layout.byte_len.to_native() % alignment, 0);
    let qp = archive.layout.qp.as_ref().unwrap();
    assert_eq!(qp.plans.len(), 1);
    let scratch_end = qp.scratch.dr.byte_offset.to_native() + qp.scratch.dr.byte_len.to_native();
    assert_eq!(
        archive.layout.byte_len.to_native(),
        scratch_end.div_ceil(alignment) * alignment
    );
    let mut workspace = rkyv::util::AlignedVec::<16>::new();
    workspace.resize(checked.workspace_requirements().byte_len as usize, 0);
    Module::from_validated(checked, workspace.as_mut_slice()).unwrap();
}
