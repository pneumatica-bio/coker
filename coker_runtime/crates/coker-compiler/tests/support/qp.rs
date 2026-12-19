#![allow(dead_code)]

use coker_bytecode::{CompiledArtifact, EmbeddedQpSettings};
use coker_compiler::typed_dag::{Builder, BuilderCapacities, OperationTag, TypedDag};
use coker_compiler::{
    compile_module_composition, ConstraintOutputMetadata, ConstraintSide,
    MathematicalProgramDeclaration, ModuleComposition, PrivateQpProgram,
};
use coker_qp::QpSolveStatus;

pub fn settings() -> EmbeddedQpSettings {
    EmbeddedQpSettings {
        max_iterations: 4_000,
        ..EmbeddedQpSettings::default()
    }
}

pub fn qp(constrained: bool, infeasible: bool) -> PrivateQpProgram {
    let mut b = Builder::new(BuilderCapacities {
        nodes: if constrained { 7 } else { 4 },
        operands: if constrained { 8 } else { 4 },
        constants: usize::from(constrained),
        scalars: if constrained { 8 } else { 3 },
        inputs: 2,
        outputs: if constrained { 3 } else { 1 },
        calls: 0,
    });
    for (node, label) in [(0, "target"), (1, "decision")] {
        b.push_node(node, OperationTag::Value as u8, &[], &[1], None, None)
            .unwrap();
        b.push_input(label.into(), node).unwrap();
    }
    b.push_node(2, OperationTag::Sub as u8, &[1, 0], &[1], None, None)
        .unwrap();
    b.push_node(3, OperationTag::Dot as u8, &[2, 2], &[], None, None)
        .unwrap();
    b.push_output("cost".into(), 3).unwrap();
    let mut constraints = Vec::new();
    if constrained {
        b.push_constant(&[if infeasible { 1.0 } else { -1.0 }], &[1])
            .unwrap();
        b.push_node(4, OperationTag::Value as u8, &[], &[1], Some(0), None)
            .unwrap();
        b.push_node(5, OperationTag::Add as u8, &[0, 4], &[1], None, None)
            .unwrap();
        b.push_node(6, OperationTag::Sub as u8, &[5, 1], &[1], None, None)
            .unwrap();
        b.push_output("upper".into(), 2).unwrap();
        b.push_output("lower".into(), 6).unwrap();
        for (index, label) in ["upper", "lower"].into_iter().enumerate() {
            constraints.push(ConstraintOutputMetadata {
                label: label.into(),
                constraint_index: index as u32,
                row: 0,
                side: ConstraintSide::Upper,
            });
        }
    }
    PrivateQpProgram {
        settings: None,
        dag: b.finish_tape().unwrap(),
        declaration: MathematicalProgramDeclaration {
            decision_inputs: vec![1],
            parameter_inputs: vec![0],
            cost_output: "cost".into(),
            constraint_metadata: constraints,
        },
        direct_output_nodes: vec![3, 1],
    }
}

pub fn entry_calls(calls: &[(u32, u32)]) -> TypedDag {
    let count = calls.len();
    let mut b = Builder::new(BuilderCapacities {
        nodes: count + 1,
        operands: count,
        constants: 0,
        scalars: count + 1,
        inputs: 1,
        outputs: count,
        calls: count,
    });
    b.push_node(0, OperationTag::Value as u8, &[], &[1], None, None)
        .unwrap();
    b.push_input("target".into(), 0).unwrap();
    for (index, &(callee, width)) in calls.iter().enumerate() {
        let node = index as u32 + 1;
        b.push_node(
            node,
            OperationTag::Evaluate as u8,
            &[0],
            &[width],
            None,
            Some(callee),
        )
        .unwrap();
        b.push_output(format!("qp_{index}"), node).unwrap();
    }
    b.finish_tape().unwrap()
}

pub fn compile(
    programs: Vec<PrivateQpProgram>,
    calls: &[(u32, u32)],
    settings: EmbeddedQpSettings,
) -> CompiledArtifact {
    compile_module_composition(
        &ModuleComposition {
            ordinary_programs: vec![entry_calls(calls)],
            qp_programs: programs,
        },
        settings,
    )
    .unwrap()
}

pub fn workspace(artifact: &CompiledArtifact) -> rkyv::util::AlignedVec<16> {
    let requirements = artifact.validated().workspace_requirements();
    assert!(requirements.alignment <= 16);
    let mut bytes = rkyv::util::AlignedVec::<16>::with_capacity(requirements.byte_len as usize);
    bytes.resize(requirements.byte_len as usize, 0xa5);
    bytes
}

pub fn terminal_failures() -> [(EmbeddedQpSettings, f32, QpSolveStatus); 3] {
    [
        (
            EmbeddedQpSettings {
                max_iterations: 1,
                ..settings()
            },
            3.0,
            QpSolveStatus::IterationLimit,
        ),
        (
            EmbeddedQpSettings {
                ldl_pivot_tolerance: 1e30,
                pmm_enabled: false,
                ..settings()
            },
            3.0,
            QpSolveStatus::NumericalFailure,
        ),
        (settings(), f32::NAN, QpSolveStatus::InvalidInput),
    ]
}
