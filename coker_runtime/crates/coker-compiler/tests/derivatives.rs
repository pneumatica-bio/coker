#![cfg(feature = "autodiff")]

use coker_bytecode::{
    AutodiffBytecodeModule, AutodiffLayout, AutodiffMemoryRegion, BilinearLayer, BilinearTerms,
    BytecodeModule, BytecodeProfile, CaseLayer, CaseOp, CaseRow, CompiledArtifact,
    EmbeddedQpSettings, EvaluateInputBinding, EvaluateLayer, EvaluateOutputBinding, GatherLayer,
    GenericLayer, InputSpec, Layer, NonlinearOp, OutputSpec, Program, ResidualBilinearLayer, RowOp,
    WorkspaceRequirements,
};
use coker_compiler::typed_dag::{Dimension, LabelledNode, OperationTag, TypedDag};
use coker_compiler::{
    compile_module_composition_with_profile, ConstraintOutputMetadata, ConstraintSide,
    MathematicalProgramDeclaration, ModuleComposition, PrivateQpProgram,
};
use coker_runtime::ExecuteError;

#[path = "support/allocation.rs"]
mod allocation;
#[path = "support/artifact.rs"]
mod artifact_support;
use artifact_support::with_module;
#[path = "derivatives/causal.rs"]
mod causal;
#[path = "derivatives/ordinary.rs"]
mod ordinary;
#[path = "derivatives/qp.rs"]
mod qp;

#[path = "derivatives/replay.rs"]
mod replay;

// These are f32 acceptance tolerances, not exact-optimum or cross-target promises.
const ORDINARY_TOLERANCE: f32 = 3.0e-5;
const QP_TOLERANCE: f32 = 2.0e-3;
const FINITE_DIFFERENCE_TOLERANCE: f32 = 8.0e-3;

fn close(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&value, &expected_value)) in actual.iter().zip(expected).enumerate() {
        assert!(
            value.is_finite() && (value - expected_value).abs() <= tolerance,
            "element {index}: actual {value}, expected {expected_value}, tolerance {tolerance}; actual vector {actual:?}, expected vector {expected:?}"
        );
    }
}
fn settings() -> EmbeddedQpSettings {
    EmbeddedQpSettings {
        max_iterations: 4_000,
        termination_tolerance: 1.0e-6,
        ..EmbeddedQpSettings::default()
    }
}
fn compile(ordinary: Vec<TypedDag>, qps: Vec<PrivateQpProgram>) -> CompiledArtifact {
    compile_module_composition_with_profile(
        &ModuleComposition {
            ordinary_programs: ordinary,
            qp_programs: qps,
        },
        settings(),
        BytecodeProfile::Autodiff,
    )
    .unwrap()
}
fn scalar_dag(
    operations: Vec<OperationTag>,
    operands: Vec<u32>,
    counts: Vec<u16>,
    references: Vec<u32>,
    inputs: &[(u32, &str)],
    outputs: &[(u32, &str)],
) -> TypedDag {
    let n = operations.len();
    TypedDag {
        operations,
        operand_starts: counts
            .iter()
            .scan(0, |offset, &count| {
                let start = *offset;
                *offset += u32::from(count);
                Some(start)
            })
            .collect(),
        operand_counts: counts,
        operand_indices: operands,
        dimensions: vec![Dimension { rank: 0, start: 0 }; n],
        mappings: vec![None; n],
        constant_references: vec![u32::MAX; n],
        function_references: references,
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
fn call(target: u32, width: u32) -> TypedDag {
    let mut dag = scalar_dag(
        vec![OperationTag::Value, OperationTag::Evaluate],
        vec![0],
        vec![0, 1],
        vec![u32::MAX, target],
        &[(0, "p")],
        &[(1, "result")],
    );
    if width > 1 {
        dag.dimensions[1] = Dimension { rank: 1, start: 0 };
        dag.shape_scalars = vec![width];
    }
    dag
}
fn repeated_call(target: u32, width: u32) -> TypedDag {
    let mut dag = scalar_dag(
        vec![
            OperationTag::Value,
            OperationTag::Value,
            OperationTag::Evaluate,
            OperationTag::Evaluate,
        ],
        vec![0, 1],
        vec![0, 0, 1, 1],
        vec![u32::MAX, u32::MAX, target, target],
        &[(0, "a"), (1, "b")],
        &[(2, "first"), (3, "second")],
    );
    if width > 1 {
        dag.shape_scalars = vec![width];
        dag.dimensions[2] = Dimension { rank: 1, start: 0 };
        dag.dimensions[3] = Dimension { rank: 1, start: 0 };
    }
    dag
}
fn independent_directional_difference(
    artifact: &CompiledArtifact,
    input: &[f32],
    direction: &[f32],
    width: usize,
) -> Vec<f32> {
    // Both perturbed primals are solved in independent fresh instances, not
    // replayed through a derivative or reused retained solver workspace.
    let step = 2.0e-2;
    let plus: Vec<_> = input
        .iter()
        .zip(direction)
        .map(|(&p, &d)| p + step * d)
        .collect();
    let minus: Vec<_> = input
        .iter()
        .zip(direction)
        .map(|(&p, &d)| p - step * d)
        .collect();
    let mut above = vec![0.0; width];
    let mut below = vec![0.0; width];
    with_module(artifact, |module| {
        module.execute(&plus, &mut above).unwrap()
    });
    with_module(artifact, |module| {
        module.execute(&minus, &mut below).unwrap()
    });
    above
        .iter()
        .zip(below)
        .map(|(&a, b)| (a - b) / (2.0 * step))
        .collect()
}

fn ordinary_autodiff_artifact(ordinary: BytecodeModule) -> CompiledArtifact {
    let primal_bytes = ordinary.workspace.byte_len;
    let tape_bytes = coker_bytecode::required_reverse_tape_bytes(&ordinary).unwrap();
    CompiledArtifact::finalize_autodiff(AutodiffBytecodeModule {
        module: ordinary,
        layout: AutodiffLayout {
            primal: AutodiffMemoryRegion {
                byte_offset: 0,
                byte_len: primal_bytes,
                alignment: 4,
            },
            reverse_tape: AutodiffMemoryRegion {
                byte_offset: primal_bytes,
                byte_len: tape_bytes,
                alignment: 4,
            },
            tangent: AutodiffMemoryRegion {
                byte_offset: primal_bytes + tape_bytes,
                byte_len: primal_bytes,
                alignment: 4,
            },
            qp: None,
            byte_len: 2 * primal_bytes + tape_bytes,
            alignment: 4,
        },
    })
    .unwrap()
}

fn square_layer(input: u32, output: u32) -> Layer {
    product_layer(input, 1, output, 0, 0)
}
fn product_layer(input: u32, width: u16, output: u32, left: u16, right: u16) -> Layer {
    Layer::Bilinear(BilinearLayer {
        in_offset: input,
        in_length: width,
        out_offset: output,
        out_length: 1,
        terms: BilinearTerms {
            row_offsets: vec![0, 1],
            left: vec![left],
            right: vec![right],
            coefficient: vec![1.0],
        },
    })
}

fn refresh_modified_autodiff_layout(module: &mut AutodiffBytecodeModule) {
    let alignment = u32::from(module.layout.alignment);
    let primal_bytes = module.module.workspace.byte_len;
    let tape_offset = primal_bytes.div_ceil(alignment) * alignment;
    let tape_bytes = coker_bytecode::required_reverse_tape_bytes(&module.module).unwrap();
    let tangent_offset = (tape_offset + tape_bytes).div_ceil(alignment) * alignment;
    // Scalar byte lengths need not be aligned; scratch starts after the
    // aligned tangent end. Shift from that boundary, preserving every region's
    // alignment as well as the final published layout alignment.
    let extra = (tangent_offset + primal_bytes).div_ceil(alignment) * alignment
        - (module.layout.tangent.byte_offset + module.layout.tangent.byte_len).div_ceil(alignment)
            * alignment;
    module.layout.primal.byte_len = primal_bytes;
    module.layout.reverse_tape.byte_offset = tape_offset;
    module.layout.reverse_tape.byte_len = tape_bytes;
    module.layout.tangent.byte_offset = tangent_offset;
    module.layout.tangent.byte_len = primal_bytes;
    module.layout.byte_len += extra;
    if let Some(qp) = module.layout.qp.as_mut() {
        let scratch = &mut qp.scratch;
        for region in [
            &mut scratch.kkt_matrix,
            &mut scratch.rhs,
            &mut scratch.active_rows,
            &mut scratch.active_index,
            &mut scratch.ax,
            &mut scratch.px,
            &mut scratch.dp,
            &mut scratch.dq,
            &mut scratch.de,
            &mut scratch.dg,
            &mut scratch.dd,
            &mut scratch.dh,
            &mut scratch.dr,
        ] {
            region.byte_offset += extra;
        }
    }
}

fn read_before_write_program() -> Program {
    Program::new(
        3,
        vec![input(0, 1)],
        vec![output(2, 1)],
        vec![product_layer(0, 2, 2, 0, 1), square_layer(0, 1)],
    )
}

fn input(workspace_offset: u32, length: u16) -> InputSpec {
    InputSpec {
        workspace_offset,
        length,
    }
}
fn output(workspace_offset: u32, length: u16) -> OutputSpec {
    OutputSpec {
        workspace_offset,
        length,
    }
}
fn workspace(byte_len: u32) -> WorkspaceRequirements {
    WorkspaceRequirements {
        byte_len,
        alignment: 4,
    }
}
fn gather(source_offsets: Vec<u32>, destination_offset: u32) -> Layer {
    Layer::Gather(GatherLayer {
        source_offsets,
        destination_offset,
    })
}

// Every matrix below comes from the fixture's analytic function, not AD output.
fn check_derivatives<const I: usize, const O: usize>(
    artifact: &CompiledArtifact,
    input: [f32; I],
    primal: [f32; O],
    jacobian: [[f32; I]; O],
    weights: [f32; O],
    directions: &[[f32; I]],
    tolerance: f32,
) {
    with_module(artifact, |module| {
        let mut output = [0.0; O];
        let mut tangent = [0.0; O];
        let mut cotangent = [0.0; I];
        let expected_cotangent = std::array::from_fn::<_, I, _>(|column| {
            (0..O).map(|row| weights[row] * jacobian[row][column]).sum()
        });
        let expected_tangent = |direction: &[f32; I]| {
            jacobian.map(|row| row.iter().zip(direction).map(|(a, b)| a * b).sum::<f32>())
        };
        module
            .jvp(&input, &directions[0], &mut output, &mut tangent)
            .unwrap();
        close(&output, &primal, tolerance);
        close(&tangent, &expected_tangent(&directions[0]), tolerance);
        module
            .vjp(&input, &mut output, &weights, &mut cotangent)
            .unwrap();
        close(&output, &primal, tolerance);
        close(&cotangent, &expected_cotangent, tolerance);
        module.retain_primal(&input, &mut output).unwrap();
        let (allocations, solves) =
            coker_runtime::test_support::with_expected_embedded_warm_start(&[], &[], || {
                allocation::counted(|| {
                    for direction in directions {
                        module.vjp_cached_primal(&weights, &mut cotangent).unwrap();
                        close(&cotangent, &expected_cotangent, tolerance);
                        module
                            .jvp_cached_primal(direction, &mut output, &mut tangent)
                            .unwrap();
                        close(&output, &primal, tolerance);
                        close(&tangent, &expected_tangent(direction), tolerance);
                        let forward: f32 = weights.iter().zip(tangent).map(|(a, b)| a * b).sum();
                        let reverse: f32 =
                            cotangent.iter().zip(direction).map(|(a, b)| a * b).sum();
                        close(&[forward], &[reverse], tolerance);
                    }
                })
                .1
            });
        assert_eq!(allocations, 0);
        assert_eq!(solves, (false, false, false));
    });
}

fn check_directional_difference<const I: usize, const O: usize>(
    artifact: &CompiledArtifact,
    input: [f32; I],
    direction: [f32; I],
) {
    let expected = independent_directional_difference(artifact, &input, &direction, O);
    with_module(artifact, |module| {
        let mut output = [0.0; O];
        let mut tangent = [0.0; O];
        module
            .jvp(&input, &direction, &mut output, &mut tangent)
            .unwrap();
        close(&tangent, &expected, FINITE_DIFFERENCE_TOLERANCE);
        module.retain_primal(&input, &mut output).unwrap();
        module
            .jvp_cached_primal(&direction, &mut output, &mut tangent)
            .unwrap();
        close(&tangent, &expected, FINITE_DIFFERENCE_TOLERANCE);
    });
}
const DIRECTIONS: [[f32; 2]; 4] = [[1.0, 0.0], [0.5, -7.0], [0.0, 1.0], [1.0, 0.0]];

// Nodes are inputs, then rank-zero constants, then the listed operations.
fn graph(
    inputs: &[&str],
    constants: &[f64],
    nodes: &[(OperationTag, &[u32])],
    outputs: &[(u32, &str)],
) -> TypedDag {
    let value_count = inputs.len() + constants.len();
    let mut operations = vec![OperationTag::Value; value_count];
    operations.extend(nodes.iter().map(|(operation, _)| *operation));
    let mut counts = vec![0; value_count];
    counts.extend(nodes.iter().map(|(_, operands)| operands.len() as u16));
    let labels: Vec<_> = inputs
        .iter()
        .enumerate()
        .map(|(node, &label)| (node as u32, label))
        .collect();
    let mut dag = scalar_dag(
        operations,
        nodes
            .iter()
            .flat_map(|(_, operands)| operands.iter().copied())
            .collect(),
        counts,
        vec![u32::MAX; value_count + nodes.len()],
        &labels,
        outputs,
    );
    dag.constant_scalars = constants.to_vec();
    dag.constant_starts = (0..constants.len() as u32).collect();
    dag.constant_lengths = vec![1; constants.len()];
    dag.constant_dimensions = vec![Dimension { rank: 0, start: 0 }; constants.len()];
    for index in 0..constants.len() {
        dag.constant_references[inputs.len() + index] = index as u32;
    }
    dag
}
fn qp_fixture(
    dag: TypedDag,
    decisions: Vec<u32>,
    constraints: &[(&str, ConstraintSide)],
    direct_output_nodes: Vec<u32>,
) -> PrivateQpProgram {
    PrivateQpProgram {
        settings: None,
        dag,
        declaration: MathematicalProgramDeclaration {
            decision_inputs: decisions,
            parameter_inputs: vec![0],
            cost_output: "cost".into(),
            constraint_metadata: constraints
                .iter()
                .enumerate()
                .map(|(index, &(label, side))| ConstraintOutputMetadata {
                    label: label.into(),
                    constraint_index: index as u32,
                    row: 0,
                    side,
                })
                .collect(),
        },
        direct_output_nodes,
    }
}
