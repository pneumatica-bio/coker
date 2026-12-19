#![allow(dead_code)]

use coker_bytecode::{BytecodeModule, CompiledArtifact, Executable, Layer, QpLayer};
use coker_runtime::Module;
use rkyv::util::AlignedVec;

pub fn workspace(artifact: &CompiledArtifact) -> AlignedVec<16> {
    let requirements = artifact.validated().workspace_requirements();
    assert!(requirements.alignment <= 16);
    let mut bytes = AlignedVec::<16>::with_capacity(requirements.byte_len as usize);
    bytes.resize(requirements.byte_len as usize, 0);
    bytes
}

pub fn with_module<R>(
    artifact: &CompiledArtifact,
    run: impl FnOnce(&mut Module<'_, '_>) -> R,
) -> R {
    let mut bytes = workspace(artifact);
    let mut module = Module::from_validated(artifact.validated(), bytes.as_mut_slice()).unwrap();
    run(&mut module)
}

pub fn execute(artifact: &CompiledArtifact, inputs: &[f32], output_count: usize) -> Vec<f32> {
    with_module(artifact, |module| {
        let mut output = vec![f32::NAN; output_count];
        module.execute(inputs, &mut output).unwrap();
        output
    })
}

pub fn qp_layer(artifact: &CompiledArtifact) -> QpLayer {
    let module =
        rkyv::deserialize::<BytecodeModule, rkyv::rancor::Error>(artifact.validated().module())
            .unwrap();
    module
        .executables
        .into_iter()
        .find_map(|executable| {
            let Executable::Program(program) = executable;
            program
                .intermediate_layers
                .into_iter()
                .find_map(|layer| match layer {
                    Layer::Qp(qp) => Some(qp),
                    _ => None,
                })
        })
        .unwrap()
}
