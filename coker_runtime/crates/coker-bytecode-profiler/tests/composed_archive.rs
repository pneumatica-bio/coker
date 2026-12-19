use std::process::Command;

use coker_bytecode::EmbeddedQpSettings;
use coker_compiler::typed_dag::{Dimension, LabelledNode, OperationTag, TypedDag};
use coker_compiler::{
    compile_module_composition, MathematicalProgramDeclaration, ModuleComposition, PrivateQpProgram,
};

fn dag(
    ops: Vec<OperationTag>,
    operands: Vec<u32>,
    counts: Vec<u16>,
    refs: Vec<u32>,
    inputs: &[(u32, &str)],
    outputs: &[(u32, &str)],
) -> TypedDag {
    let n = ops.len();
    TypedDag {
        operations: ops,
        operand_starts: counts
            .iter()
            .scan(0, |s, c| {
                let start = *s;
                *s += u32::from(*c);
                Some(start)
            })
            .collect(),
        operand_counts: counts,
        operand_indices: operands,
        dimensions: vec![Dimension { rank: 0, start: 0 }; n],
        mappings: vec![None; n],
        constant_references: vec![u32::MAX; n],
        function_references: refs,
        constant_starts: vec![0; n],
        constant_lengths: vec![0; n],
        constant_dimensions: Vec::new(),
        constant_scalars: Vec::new(),
        shape_scalars: Vec::new(),
        inputs: inputs
            .iter()
            .map(|&(node, label)| LabelledNode {
                node,
                label: label.into(),
            })
            .collect(),
        outputs: outputs
            .iter()
            .map(|&(node, label)| LabelledNode {
                node,
                label: label.into(),
            })
            .collect(),
    }
}

fn composed_artifact() -> coker_bytecode::CompiledArtifact {
    let qp_dag = dag(
        vec![
            OperationTag::Value,
            OperationTag::Value,
            OperationTag::Mul,
            OperationTag::Add,
        ],
        vec![0, 0, 2, 1],
        vec![0, 0, 2, 2],
        vec![u32::MAX; 4],
        &[(0, "x"), (1, "p")],
        &[(3, "objective")],
    );
    let qp = PrivateQpProgram {
        dag: qp_dag,
        declaration: MathematicalProgramDeclaration {
            decision_inputs: vec![0],
            parameter_inputs: vec![1],
            cost_output: "objective".into(),
            constraint_metadata: Vec::new(),
        },
        direct_output_nodes: vec![0],
        settings: None,
    };
    let entry = dag(
        vec![OperationTag::Value, OperationTag::Evaluate],
        vec![0],
        vec![0, 1],
        vec![u32::MAX, 1],
        &[(0, "input")],
        &[(1, "result")],
    );
    compile_module_composition(
        &ModuleComposition {
            ordinary_programs: vec![entry],
            qp_programs: vec![qp],
        },
        EmbeddedQpSettings::default(),
    )
    .unwrap()
}

#[test]
fn profiler_inspects_composed_archive_workspace_and_private_qp_metadata() {
    let artifact = composed_artifact();
    let root = std::env::temp_dir().join(format!("coker-profiler-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let archive_path = root.join("composed.coker");
    let inputs_path = root.join("inputs.json");
    std::fs::write(&archive_path, artifact.as_bytes()).unwrap();
    std::fs::write(&inputs_path, "[[2.0]]").unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_coker-bytecode-profiler"))
        .arg(&archive_path)
        .arg(&inputs_path)
        .arg("1")
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&root);
    assert!(
        output.status.success(),
        "profiler failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    for field in [
        "workspace_bytes=",
        "workspace_alignment=",
        "private_qp_count=1",
        "private_qp[0].state_bytes=",
        "private_qp[0].arena_bytes=",
    ] {
        assert!(stdout.contains(field), "missing profiler field {field}");
    }
}
