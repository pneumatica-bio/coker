#[cfg(feature = "autodiff")]
use coker_bytecode::BytecodeProfile;
use coker_bytecode::EmbeddedQpSettings;

use crate::compile_mathematical_program;
#[cfg(feature = "autodiff")]
use crate::compile_module_composition_with_profile;
use crate::typed_dag::{
    Builder, BuilderCapacities, Dimension, LabelledNode, OperationTag, TypedDag,
};
use crate::MathematicalProgramDeclaration;
use crate::{compile_module_composition, ModuleComposition, PrivateQpProgram};

mod composition;
mod qp_outputs;
mod requested_outputs;

fn settings() -> EmbeddedQpSettings {
    EmbeddedQpSettings::default()
}

fn runtime_workspace(byte_len: u32) -> rkyv::util::AlignedVec<16> {
    let mut workspace = rkyv::util::AlignedVec::with_capacity(byte_len as usize);
    workspace.resize(byte_len as usize, 0);
    workspace
}

fn qp_layer(program: &coker_bytecode::ArchivedProgram) -> &coker_bytecode::ArchivedQpLayer {
    program
        .intermediate_layers
        .iter()
        .find_map(|layer| match layer {
            coker_bytecode::ArchivedLayer::Qp(layer) => Some(layer),
            _ => None,
        })
        .expect("QP layer")
}

pub(crate) fn dag_fixture(
    nodes: &[(OperationTag, &[u32], &[u32])],
    inputs: &[(u32, &str)],
    outputs: &[(u32, &str)],
) -> TypedDag {
    dag_with_constants(nodes, inputs, outputs, &[])
}

pub(crate) fn dag_with_constants(
    nodes: &[(OperationTag, &[u32], &[u32])],
    inputs: &[(u32, &str)],
    outputs: &[(u32, &str)],
    constants: &[(u32, &[f64], &[u32])],
) -> TypedDag {
    let mut builder = Builder::new(BuilderCapacities {
        nodes: nodes.len(),
        operands: nodes.iter().map(|(_, operands, _)| operands.len()).sum(),
        constants: constants.len(),
        scalars: nodes.iter().map(|(_, _, shape)| shape.len()).sum::<usize>()
            + constants
                .iter()
                .map(|(_, values, shape)| values.len() + shape.len())
                .sum::<usize>(),
        inputs: inputs.len(),
        outputs: outputs.len(),
        calls: 0,
    });
    for &(_, values, shape) in constants {
        builder.push_constant(values, shape).unwrap();
    }
    for (node, &(operation, operands, shape)) in nodes.iter().enumerate() {
        let constant = constants
            .iter()
            .position(|&(constant_node, _, _)| constant_node == node as u32)
            .map(|index| index as u32);
        builder
            .push_node(
                node as u32,
                operation as u8,
                operands,
                shape,
                constant,
                None,
            )
            .unwrap();
    }
    for &(node, label) in inputs {
        builder.push_input(label.into(), node).unwrap();
    }
    for &(node, label) in outputs {
        builder.push_output(label.into(), node).unwrap();
    }
    builder.finish_tape().unwrap()
}

fn parameterized_square_fixture() -> (crate::typed_dag::TypedDag, MathematicalProgramDeclaration) {
    let dag = dag_fixture(
        &[
            (OperationTag::Value, &[], &[2]),
            (OperationTag::Value, &[], &[2]),
            (OperationTag::Sub, &[1, 0], &[2]),
            (OperationTag::Dot, &[2, 2], &[]),
        ],
        &[(0, "target"), (1, "x")],
        &[(3, "cost")],
    );
    let declaration = MathematicalProgramDeclaration {
        decision_inputs: vec![1],
        parameter_inputs: vec![0],
        cost_output: "cost".into(),
        constraint_metadata: Vec::new(),
    };
    (dag, declaration)
}

#[test]
fn direct_qp_lowering_produces_owned_program_before_finalization() {
    let (dag, declaration) = parameterized_square_fixture();
    let program = declaration
        .symbolic_module(&dag)
        .expect("symbolic module")
        .compile_program(settings())
        .expect("lowered QP program");

    assert!(program
        .intermediate_layers
        .iter()
        .any(|layer| matches!(layer, coker_bytecode::Layer::Qp(_))));
}

#[test]
fn parameterized_qp_compilation_emits_canonical_update_streams() {
    let (dag, declaration) = parameterized_square_fixture();
    let artifact =
        compile_mathematical_program(&dag, &declaration, settings()).expect("compile QP");
    let module = artifact.view().expect("validated artifact");
    let coker_bytecode::ArchivedExecutable::Program(program) = &module.executables[0];
    let layer = qp_layer(program);
    let streams = [
        &layer.coefficients.updates.p,
        &layer.coefficients.updates.e,
        &layer.coefficients.updates.q,
        &layer.coefficients.updates.d,
        &layer.coefficients.updates.h,
        &layer.coefficients.updates.r,
    ];
    assert!(streams.iter().any(|stream| !stream.is_empty()));
    for stream in streams {
        for update in stream.iter() {
            assert!(update.destinations.iter().all(|&slot| slot.to_native() < 2));
            assert!(update.sign == 1 || update.sign == -1);
            assert!(update.scale.to_native().is_finite());
        }
    }
}
fn composition_dag(
    ops: Vec<OperationTag>,
    operands: Vec<u32>,
    counts: Vec<u16>,
    refs: Vec<u32>,
    inputs: &[(u32, &str)],
    outputs: &[(u32, &str)],
) -> TypedDag {
    let mut start = 0;
    let nodes = ops
        .iter()
        .zip(counts)
        .map(|(&operation, count)| {
            let end = start + usize::from(count);
            let node = (operation, &operands[start..end], &[][..]);
            start = end;
            node
        })
        .collect::<Vec<_>>();
    let mut dag = dag_fixture(&nodes, inputs, outputs);
    dag.function_references = refs;
    dag
}

fn composition_qp() -> PrivateQpProgram {
    let dag = dag_fixture(
        &[
            (OperationTag::Value, &[], &[]),
            (OperationTag::Value, &[], &[]),
            (OperationTag::Mul, &[0, 0], &[]),
            (OperationTag::Add, &[2, 1], &[]),
        ],
        &[(0, "x"), (1, "p")],
        &[(3, "objective")],
    );
    PrivateQpProgram {
        dag,
        declaration: MathematicalProgramDeclaration {
            decision_inputs: vec![0],
            parameter_inputs: vec![1],
            cost_output: "objective".into(),
            constraint_metadata: Vec::new(),
        },
        direct_output_nodes: vec![0],
        settings: None,
    }
}

fn composition_call(target: u32, width: u32) -> TypedDag {
    let mut dag = composition_dag(
        vec![OperationTag::Value, OperationTag::Evaluate],
        vec![0],
        vec![0, 1],
        vec![u32::MAX, target],
        &[(0, "input")],
        &[(1, "result")],
    );
    if width > 1 {
        dag.dimensions[1] = Dimension { rank: 1, start: 0 };
        dag.shape_scalars = vec![width];
    }
    dag
}
