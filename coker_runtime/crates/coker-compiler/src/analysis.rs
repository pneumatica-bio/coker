//! Iterative graph analysis over [`TypedDag`].
//!
//! This module owns no bytecode policy. It computes stable graph facts used by
//! later lowering passes.

use crate::typed_dag::{OperationTag, TypedDag};
use thiserror::Error;

/// One dependency-respecting phase selected by the prototype scheduler.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScheduledPhase {
    /// Homogeneous lowering class for all phase nodes.
    pub class: NodeClass,
    /// Source node IDs in deterministic execution order.
    pub nodes: Vec<u32>,
}

/// A caller-owned live workspace allocation for one scheduled value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkspaceSpan {
    /// Node producing the value.
    pub node: u32,
    /// Offset in the caller-provided workspace.
    pub offset: u32,
    /// Number of scalar elements occupied by the value.
    pub width: u32,
}

/// Liveness and workspace facts for a selected schedule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkspacePlan {
    /// Non-overlapping live spans, reusing storage after last use.
    pub spans: Vec<WorkspaceSpan>,
    /// Peak number of scalar workspace elements required.
    pub peak_width: u32,
}

/// Dependency-aware, deterministic phase scheduler.
///
/// Ready nodes are grouped by the fixed class preference, then ordered by
/// descending critical-path rank and ascending source node ID.
pub fn schedule(dag: &TypedDag, analysis: &GraphAnalysis) -> Vec<ScheduledPhase> {
    let mut indegree = dag.operand_counts.clone();
    let mut ready: Vec<u32> = indegree
        .iter()
        .enumerate()
        .filter_map(|(node, &degree)| (degree == 0).then_some(node as u32))
        .collect();
    let mut phases = Vec::new();
    while !ready.is_empty() {
        ready.sort_unstable();
        let compile_nodes: Vec<u32> = ready
            .iter()
            .copied()
            .filter(|&node| analysis.metadata[node as usize].class == NodeClass::CompileTimeOnly)
            .collect();
        if !compile_nodes.is_empty() {
            ready.retain(|node| {
                analysis.metadata[*node as usize].class != NodeClass::CompileTimeOnly
            });
            release_ready(&compile_nodes, &mut indegree, analysis, &mut ready);
            continue;
        }
        let class = choose_class(&ready, analysis);
        let mut phase_nodes: Vec<u32> = ready
            .iter()
            .copied()
            .filter(|&node| analysis.metadata[node as usize].class == class)
            .collect();
        phase_nodes.sort_by_key(|&node| {
            (
                std::cmp::Reverse(analysis.metadata[node as usize].critical_path_rank),
                node,
            )
        });
        let mut next_ready = ready
            .into_iter()
            .filter(|&node| analysis.metadata[node as usize].class != class)
            .collect::<Vec<_>>();
        release_ready(&phase_nodes, &mut indegree, analysis, &mut next_ready);
        phases.push(ScheduledPhase {
            class,
            nodes: phase_nodes,
        });
        ready = next_ready;
    }
    phases
}

fn release_ready(
    nodes: &[u32],
    indegree: &mut [u16],
    analysis: &GraphAnalysis,
    ready: &mut Vec<u32>,
) {
    for &node in nodes {
        let start = analysis.reverse.offsets[node as usize] as usize;
        let stop = analysis.reverse.offsets[node as usize + 1] as usize;
        for &consumer in &analysis.reverse.consumers[start..stop] {
            let degree = &mut indegree[consumer as usize];
            *degree = degree.saturating_sub(1);
            if *degree == 0 {
                ready.push(consumer);
            }
        }
    }
}

fn choose_class(ready: &[u32], analysis: &GraphAnalysis) -> NodeClass {
    ready
        .iter()
        .map(|&node| analysis.metadata[node as usize].class)
        .min_by_key(class_order)
        .expect("ready frontier is non-empty")
}

fn class_order(class: &NodeClass) -> u8 {
    match class {
        NodeClass::CompileTimeOnly => 0,
        NodeClass::Bilinear => 1,
        NodeClass::Nonlinear => 2,
        NodeClass::Call => 3,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct NodeMetadata {
    /// Whether this node reaches a labelled output.
    pub reachable: bool,
    /// Flat element count, or zero when shape multiplication overflows.
    pub flat_width: u32,
    /// Coarse lowering class.
    pub class: NodeClass,
    /// Longest predecessor path length.
    pub critical_path_rank: u32,
}
/// Reverse adjacency used internally by graph analysis and scheduling.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ReverseCsr {
    /// Consumer range start for every producer, plus one sentinel.
    offsets: Vec<u32>,
    /// Consumer node IDs grouped by producer.
    consumers: Vec<u32>,
}

/// Coarse operation class used by the phase scheduler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeClass {
    /// Compile-time-only source value or constant.
    CompileTimeOnly,
    /// Degree-two coordinate-system operation.
    Bilinear,
    /// Scalar operation requiring a nonlinear phase.
    Nonlinear,
    /// Retained nested-function call.
    Call,
}

/// Result of the non-recursive graph metadata passes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphAnalysis {
    /// Stable Kahn topological order.
    pub topological_order: Vec<u32>,
    /// Metadata indexed by original node ID.
    pub(crate) metadata: Vec<NodeMetadata>,
    /// Stable old-node to pruned-node mapping; `u32::MAX` means removed.
    pub old_to_new: Vec<u32>,
    reverse: ReverseCsr,
}

/// Structural analysis error.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum AnalysisError {
    /// An operand index lies outside the tape.
    #[error("node {node} operand {operand_position} references missing node {operand}")]
    MissingOperand {
        /// Consumer node.
        node: u32,
        /// Position in the flattened operands for the node.
        operand_position: usize,
        /// Invalid producer ID.
        operand: u32,
    },
    /// Kahn's worklist did not consume all nodes.
    #[error("cycle or malformed dependency graph: processed {processed} of {nodes} nodes")]
    CyclicOrMalformed {
        /// Nodes popped from Kahn's queue.
        processed: usize,
        /// Declared node count.
        nodes: usize,
    },
}

/// Analyzes `dag` with iterative CSR, Kahn, and backward-reachability passes.
pub fn analyze(dag: &TypedDag) -> Result<GraphAnalysis, AnalysisError> {
    let reverse = build_reverse_csr(dag)?;
    let topological_order = stable_kahn(dag, &reverse)?;
    let metadata = build_metadata(dag);
    let reachable = output_reachability(dag);
    let old_to_new = stable_pruning_map(&reachable);
    let metadata = metadata
        .into_iter()
        .zip(reachable)
        .map(|(mut metadata, reachable)| {
            metadata.reachable = reachable;
            metadata
        })
        .collect();
    Ok(GraphAnalysis {
        reverse,
        topological_order,
        metadata,
        old_to_new,
    })
}

fn build_reverse_csr(dag: &TypedDag) -> Result<ReverseCsr, AnalysisError> {
    let node_count = dag.operations.len();
    let mut offsets = vec![0u32; node_count + 1];
    for (node, operands) in dag_operands(dag).enumerate() {
        for (operand_position, operand) in operands.iter().copied().enumerate() {
            let producer = usize::try_from(operand).expect("u32 fits usize");
            if producer >= node_count {
                return Err(AnalysisError::MissingOperand {
                    node: u32::try_from(node).expect("node count exceeds u32"),
                    operand_position,
                    operand,
                });
            }
            offsets[producer + 1] += 1;
        }
    }
    for index in 1..offsets.len() {
        offsets[index] += offsets[index - 1];
    }

    let mut next = offsets[..node_count].to_vec();
    let mut consumers = vec![0; usize::try_from(offsets[node_count]).expect("u32 fits usize")];
    for (node, operands) in dag_operands(dag).enumerate() {
        for operand in operands {
            let producer = usize::try_from(*operand).expect("u32 fits usize");
            let destination = usize::try_from(next[producer]).expect("u32 fits usize");
            consumers[destination] = u32::try_from(node).expect("node count exceeds u32");
            next[producer] += 1;
        }
    }
    Ok(ReverseCsr { offsets, consumers })
}
/// Returns a reachability-pruned copy of `dag` with source order preserved.
///
/// Constants remain indexed by their original constant table in this analysis
/// phase; constant-table compaction is deferred until emission.
pub fn prune_reachable(dag: &TypedDag, analysis: &GraphAnalysis) -> TypedDag {
    let retained = analysis
        .old_to_new
        .iter()
        .filter(|&&node| node != u32::MAX)
        .count();
    let mut operations = Vec::with_capacity(retained);
    let mut operand_starts = Vec::with_capacity(retained);
    let mut operand_counts = Vec::with_capacity(retained);
    let mut operand_indices = Vec::new();
    let mut dimensions = Vec::with_capacity(retained);
    let mut constant_references = Vec::with_capacity(retained);
    let mut function_references = Vec::with_capacity(retained);
    for (old_node, &new_node) in analysis.old_to_new.iter().enumerate() {
        if new_node == u32::MAX {
            continue;
        }
        let operands = dag_operands(dag).nth(old_node).expect("node exists");
        operand_starts
            .push(u32::try_from(operand_indices.len()).expect("operand count exceeds u32"));
        operand_counts.push(u16::try_from(operands.len()).expect("operand count exceeds u16"));
        operand_indices.extend(operands.iter().map(|operand| {
            analysis.old_to_new[usize::try_from(*operand).expect("u32 fits usize")]
        }));
        operations.push(dag.operations[old_node]);
        dimensions.push(dag.dimensions[old_node]);
        constant_references.push(dag.constant_references[old_node]);
        function_references.push(dag.function_references[old_node]);
    }
    TypedDag {
        operations,
        operand_starts,
        operand_counts,
        operand_indices,
        dimensions,
        constant_references,
        mappings: analysis
            .old_to_new
            .iter()
            .enumerate()
            .filter(|&(_old_node, &new_node)| new_node != u32::MAX)
            .map(|(old_node, &_new_node)| dag.mappings[old_node].clone())
            .collect(),
        function_references,
        constant_starts: dag.constant_starts.clone(),
        constant_lengths: dag.constant_lengths.clone(),
        constant_dimensions: dag.constant_dimensions.clone(),
        constant_scalars: dag.constant_scalars.clone(),
        shape_scalars: dag.shape_scalars.clone(),
        inputs: dag
            .inputs
            .iter()
            .filter_map(|input| {
                let node =
                    analysis.old_to_new[usize::try_from(input.node).expect("u32 fits usize")];
                (node != u32::MAX).then(|| crate::typed_dag::LabelledNode {
                    label: input.label.clone(),
                    node,
                })
            })
            .collect(),
        outputs: dag
            .outputs
            .iter()
            .map(|output| crate::typed_dag::LabelledNode {
                label: output.label.clone(),
                node: analysis.old_to_new[usize::try_from(output.node).expect("u32 fits usize")],
            })
            .collect(),
    }
}

fn stable_kahn(dag: &TypedDag, reverse: &ReverseCsr) -> Result<Vec<u32>, AnalysisError> {
    let node_count = dag.operations.len();
    let mut indegree = dag.operand_counts.clone();
    let mut ready = Vec::with_capacity(node_count);
    for (node, &degree) in indegree.iter().enumerate() {
        if degree == 0 {
            ready.push(u32::try_from(node).expect("node count exceeds u32"));
        }
    }
    let mut cursor = 0;
    let mut order = Vec::with_capacity(node_count);
    while cursor < ready.len() {
        let node = ready[cursor];
        cursor += 1;
        order.push(node);
        let node_index = usize::try_from(node).expect("u32 fits usize");
        let start = usize::try_from(reverse.offsets[node_index]).expect("u32 fits usize");
        let stop = usize::try_from(reverse.offsets[node_index + 1]).expect("u32 fits usize");
        for &consumer in &reverse.consumers[start..stop] {
            let consumer_index = usize::try_from(consumer).expect("u32 fits usize");
            indegree[consumer_index] -= 1;
            if indegree[consumer_index] == 0 {
                ready.push(consumer);
            }
        }
    }
    if order.len() != node_count {
        return Err(AnalysisError::CyclicOrMalformed {
            processed: order.len(),
            nodes: node_count,
        });
    }
    Ok(order)
}

fn output_reachability(dag: &TypedDag) -> Vec<bool> {
    let mut reachable = vec![false; dag.operations.len()];
    let mut worklist: Vec<u32> = dag.outputs.iter().map(|output| output.node).collect();
    while let Some(node) = worklist.pop() {
        let index = node as usize;
        if index >= reachable.len() || reachable[index] {
            continue;
        }
        reachable[index] = true;
        worklist.extend(
            dag_operands(dag)
                .nth(index)
                .expect("node exists")
                .iter()
                .copied(),
        );
    }
    reachable
}

fn stable_pruning_map(reachable: &[bool]) -> Vec<u32> {
    let mut next = 0u32;
    reachable
        .iter()
        .map(|&reachable| {
            if reachable {
                let mapped = next;
                next += 1;
                mapped
            } else {
                u32::MAX
            }
        })
        .collect()
}

fn build_metadata(dag: &TypedDag) -> Vec<NodeMetadata> {
    let mut metadata: Vec<NodeMetadata> = Vec::with_capacity(dag.operations.len());
    for (node, operation) in dag.operations.iter().copied().enumerate() {
        let dimension = dag.dimensions[node];
        let shape_start = usize::try_from(dimension.start).expect("u32 fits usize");
        let shape_stop = shape_start + usize::from(dimension.rank);
        let flat_width = dag.shape_scalars[shape_start..shape_stop]
            .iter()
            .try_fold(1u32, |width, extent| width.checked_mul(*extent))
            .unwrap_or(0);
        let operands = dag_operands(dag).nth(node).expect("node exists");
        let critical_path_rank = operands
            .iter()
            .map(|operand| metadata[*operand as usize].critical_path_rank + 1)
            .max()
            .unwrap_or(0);
        metadata.push(NodeMetadata {
            reachable: false,
            flat_width,
            class: classify(operation),
            critical_path_rank,
        });
    }
    metadata
}

/// Plans the logical workspace spans consumed by lowering.
pub fn plan_workspace(
    _dag: &TypedDag,
    analysis: &GraphAnalysis,
    _phases: &[ScheduledPhase],
) -> WorkspacePlan {
    let mut spans = Vec::with_capacity(analysis.topological_order.len());
    let mut peak_width = 0u32;
    for &node in &analysis.topological_order {
        let metadata = &analysis.metadata[node as usize];
        if !metadata.reachable {
            continue;
        }
        let offset = peak_width;
        peak_width = peak_width.saturating_add(metadata.flat_width);
        spans.push(WorkspaceSpan {
            node,
            offset,
            width: metadata.flat_width,
        });
    }
    WorkspacePlan { spans, peak_width }
}

fn classify(operation: OperationTag) -> NodeClass {
    match operation {
        OperationTag::Value => NodeClass::CompileTimeOnly,
        OperationTag::Evaluate => NodeClass::Call,
        OperationTag::Add
        | OperationTag::Sub
        | OperationTag::Mul
        | OperationTag::MatMul
        | OperationTag::Dot
        | OperationTag::Cross
        | OperationTag::Neg
        | OperationTag::Transpose
        | OperationTag::IntPower => NodeClass::Bilinear,
        _ => NodeClass::Nonlinear,
    }
}

fn dag_operands(dag: &TypedDag) -> impl Iterator<Item = &[u32]> {
    dag.operand_starts
        .iter()
        .zip(&dag.operand_counts)
        .map(|(&start, &count)| {
            let start = usize::try_from(start).expect("u32 fits usize");
            &dag.operand_indices[start..start + usize::from(count)]
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::dag_fixture;
    use crate::typed_dag::{Builder, BuilderCapacities};

    fn fixture() -> TypedDag {
        dag_fixture(
            &[
                (OperationTag::Value, &[], &[1]),
                (OperationTag::Value, &[], &[1]),
                (OperationTag::Mul, &[0, 1], &[1]),
                (OperationTag::Neg, &[2], &[1]),
            ],
            &[(0, "a")],
            &[(3, "y")],
        )
    }

    fn unused_branch_fixture() -> TypedDag {
        dag_fixture(
            &[
                (OperationTag::Value, &[], &[1]),
                (OperationTag::Sin, &[0], &[1]),
                (OperationTag::Neg, &[0], &[1]),
            ],
            &[(0, "x")],
            &[(2, "y")],
        )
    }

    #[test]
    fn iterative_analysis_builds_csr_and_reachability() {
        let analysis = analyze(&fixture()).unwrap();

        assert_eq!(analysis.reverse.offsets, vec![0, 1, 2, 3, 3]);
        assert_eq!(analysis.reverse.consumers, vec![2, 2, 3]);
        assert_eq!(analysis.topological_order, vec![0, 1, 2, 3]);
        assert!(analysis.metadata.iter().all(|metadata| metadata.reachable));
        assert_eq!(analysis.metadata[2].class, NodeClass::Bilinear);
        assert_eq!(analysis.metadata[3].critical_path_rank, 2);
    }
    #[test]
    fn pruning_removes_unused_branch_and_preserves_output() {
        let dag = unused_branch_fixture();
        let analysis = analyze(&dag).unwrap();
        let pruned = prune_reachable(&dag, &analysis);
        assert_eq!(analysis.old_to_new, vec![0, u32::MAX, 1]);
        assert_eq!(
            pruned.operations,
            vec![OperationTag::Value, OperationTag::Neg]
        );
        assert_eq!(pruned.outputs[0].node, 1);
    }
    #[test]
    fn workspace_plan_keeps_constant_multiply_input_and_output_distinct() {
        let mut builder = Builder::new(BuilderCapacities {
            nodes: 3,
            operands: 2,
            constants: 1,
            scalars: 1,
            inputs: 1,
            outputs: 1,
            calls: 0,
        });
        builder
            .push_node(0, OperationTag::Value as u8, &[], &[], None, None)
            .unwrap();
        let constant = builder.push_constant(&[1.01], &[]).unwrap();
        builder
            .push_node(1, OperationTag::Value as u8, &[], &[], Some(constant), None)
            .unwrap();
        builder
            .push_node(2, OperationTag::Mul as u8, &[0, 1], &[], None, None)
            .unwrap();
        builder.push_input("x".into(), 0).unwrap();
        builder.push_output("y".into(), 2).unwrap();
        let dag = builder.finish_tape().unwrap();
        let graph = analyze(&dag).unwrap();
        let phases = schedule(&dag, &graph);
        let plan = plan_workspace(&dag, &graph, &phases);
        let input = plan.spans.iter().find(|span| span.node == 0).unwrap();
        let output = plan.spans.iter().find(|span| span.node == 2).unwrap();
        assert_ne!(input.offset, output.offset);
        assert_eq!(plan.peak_width, 3);
    }
    #[test]
    fn scheduler_prefers_bilinear_class_on_mixed_ready_frontier() {
        let dag = dag_fixture(
            &[
                (OperationTag::Value, &[], &[1]),
                (OperationTag::Value, &[], &[1]),
                (OperationTag::Sin, &[0], &[1]),
                (OperationTag::Add, &[0, 1], &[1]),
            ],
            &[(0, "x")],
            &[(2, "sin"), (3, "add")],
        );
        let graph = analyze(&dag).unwrap();
        let phases = schedule(&dag, &graph);
        assert_eq!(
            phases.iter().map(|phase| phase.class).collect::<Vec<_>>(),
            vec![NodeClass::Bilinear, NodeClass::Nonlinear]
        );
        assert_eq!(phases[0].nodes, vec![3]);
        assert_eq!(phases[1].nodes, vec![2]);
    }

    #[test]
    fn workspace_plan_excludes_unreachable_branch() {
        let dag = unused_branch_fixture();
        let graph = analyze(&dag).unwrap();
        let phases = schedule(&dag, &graph);
        let plan = plan_workspace(&dag, &graph, &phases);
        assert_eq!(
            plan.spans.iter().map(|span| span.node).collect::<Vec<_>>(),
            vec![0, 2]
        );
    }

    #[test]
    fn scheduler_is_deterministic_and_keeps_bilinear_chain_in_two_phases() {
        let dag = fixture();
        let analysis = analyze(&dag).unwrap();
        let first = schedule(&dag, &analysis);
        let second = schedule(&dag, &analysis);
        assert_eq!(first, second);
        assert_eq!(
            first.iter().map(|phase| phase.class).collect::<Vec<_>>(),
            vec![NodeClass::Bilinear, NodeClass::Bilinear]
        );
        assert_eq!(first[0].nodes, vec![2]);
        assert_eq!(first[1].nodes, vec![3]);
    }

    #[test]
    fn workspace_plan_keeps_reachable_spans_in_schedule_order() {
        let dag = fixture();
        let analysis = analyze(&dag).unwrap();
        let phases = schedule(&dag, &analysis);
        let plan = plan_workspace(&dag, &analysis, &phases);
        assert_eq!(plan.spans.len(), dag.operations.len());
        assert!(plan.peak_width > 0);
        assert_eq!(
            plan.spans.iter().map(|span| span.node).collect::<Vec<_>>(),
            analysis.topological_order
        );
    }
}
