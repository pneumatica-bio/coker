//! Workspace-free planning for canonical vector graphs.
//!
//! The planner computes reachability, consumer counts, degree caps, and real
//! materialization boundaries. It never assigns workspace offsets or creates
//! bytecode layers; those responsibilities belong to the canonical emitter.

use crate::typed_dag::{OperationTag, StaticMapping, TypedDag};
use crate::CompileError;

#[derive(Debug)]
pub(crate) struct PlannedGraph {
    pub(crate) boundaries: Vec<bool>,
    pub(crate) consumers: Vec<usize>,
    pub(crate) outputs: Vec<bool>,
    pub(crate) frame_batches: Vec<FrameBatch>,
}

/// A compiler-private producer-to-consumer frame reservation.
///
/// The node IDs are stable DAG identities.  Physical offsets are deliberately
/// assigned by the emitter only when the first producer is materialized.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FrameBatch {
    pub(crate) producers: Vec<u32>,
    pub(crate) consumers: Vec<u32>,
}

pub(crate) fn plan(dag: &TypedDag) -> Result<PlannedGraph, CompileError> {
    let node_count = dag.operations.len();
    let mut reachable = vec![false; node_count];
    let mut pending = dag
        .outputs
        .iter()
        .map(|output| output.node)
        .collect::<Vec<_>>();
    while let Some(node) = pending.pop() {
        let index = usize::try_from(node).map_err(|_| contextual(node, "invalid node"))?;
        if index >= node_count {
            return Err(contextual(node, "unknown node"));
        }
        if reachable[index] {
            continue;
        }
        reachable[index] = true;
        pending.extend_from_slice(operands(dag, index)?);
    }

    let mut inputs = vec![false; node_count];
    for input in &dag.inputs {
        let index =
            usize::try_from(input.node).map_err(|_| contextual(input.node, "invalid input"))?;
        let flag = inputs
            .get_mut(index)
            .ok_or_else(|| contextual(input.node, "unknown input"))?;
        *flag = true;
    }
    let mut outputs = vec![false; node_count];
    for output in &dag.outputs {
        let index =
            usize::try_from(output.node).map_err(|_| contextual(output.node, "invalid output"))?;
        let flag = outputs
            .get_mut(index)
            .ok_or_else(|| contextual(output.node, "unknown output"))?;
        *flag = true;
    }

    let mut consumers = vec![0; node_count];
    for node in 0..node_count {
        if !reachable[node] {
            continue;
        }
        for &arg in operands(dag, node)? {
            let index = usize::try_from(arg).map_err(|_| contextual(arg, "invalid operand"))?;
            if reachable[index] {
                consumers[index] += 1;
            }
        }
    }

    let mut degrees = vec![0u8; node_count];
    for node in 0..node_count {
        if !reachable[node] {
            continue;
        }
        let args = operands(dag, node)?;
        degrees[node] = if inputs[node] {
            1
        } else if dag.mappings.get(node).is_some_and(Option::is_some) {
            args.iter()
                .map(|&arg| degrees[arg as usize])
                .max()
                .unwrap_or(0)
        } else {
            match dag.operations[node] {
                OperationTag::Value => 0,
                OperationTag::Neg | OperationTag::Transpose => {
                    if args.len() != 1 {
                        return Err(contextual(node as u32, "unary operation arity"));
                    }
                    degrees[args[0] as usize]
                }
                OperationTag::Add | OperationTag::Sub => {
                    if args.len() != 2 {
                        return Err(contextual(node as u32, "Add/Sub arity"));
                    }
                    degrees[args[0] as usize].max(degrees[args[1] as usize])
                }
                OperationTag::Mul
                | OperationTag::Dot
                | OperationTag::MatMul
                | OperationTag::Cross => {
                    if args.len() != 2 {
                        return Err(contextual(node as u32, "operation arity"));
                    }
                    degrees[args[0] as usize].saturating_add(degrees[args[1] as usize])
                }
                _ => 0,
            }
        };
    }

    let mut boundaries: Vec<bool> = outputs
        .iter()
        .zip(&inputs)
        .map(|(&output, &input)| output && !input)
        .collect();
    for node in 0..node_count {
        if !reachable[node] {
            continue;
        }
        let op = dag.operations[node];
        if is_real_boundary(op)
            || dag
                .mappings
                .get(node)
                .and_then(Option::as_ref)
                .is_some_and(mapping_requires_materialization)
        {
            boundaries[node] = true;
        }
    }
    // A high-degree subtree must be split recursively.
    for node in 0..node_count {
        if reachable[node] && (is_real_boundary(dag.operations[node]) || degrees[node] > 2) {
            mark_high_degree_operands(dag, node, &degrees, &inputs, &mut boundaries)?;
        }
    }
    let frame_batches = plan_frame_batches(dag, &boundaries, &consumers, &outputs)?;
    Ok(PlannedGraph {
        boundaries,
        consumers,
        outputs,
        frame_batches,
    })
}

fn plan_frame_batches(
    dag: &TypedDag,
    boundaries: &[bool],
    consumers: &[usize],
    outputs: &[bool],
) -> Result<Vec<FrameBatch>, CompileError> {
    let mut batches = Vec::new();
    for consumer in 0..dag.operations.len() {
        if !boundaries[consumer] {
            continue;
        }
        let producers = operands(dag, consumer)?
            .iter()
            .copied()
            .filter(|&producer| {
                boundaries[producer as usize]
                    && consumers[producer as usize] == 1
                    && !outputs[producer as usize]
                    && matches!(
                        dag.operations[producer as usize],
                        OperationTag::Mul | OperationTag::Dot
                    )
            })
            .collect::<Vec<_>>();
        if !producers.is_empty() {
            batches.push(FrameBatch {
                producers,
                consumers: vec![consumer as u32],
            });
        }
    }
    Ok(batches)
}

fn mark_high_degree_operands(
    dag: &TypedDag,
    node: usize,
    degrees: &[u8],
    inputs: &[bool],
    boundaries: &mut [bool],
) -> Result<(), CompileError> {
    let mut pending = vec![node];
    while let Some(current) = pending.pop() {
        let current_is_case = dag.operations[current] == OperationTag::Case;
        for (position, &arg) in operands(dag, current)?.iter().enumerate() {
            let index = arg as usize;
            // Case consumes its comparison structurally in emit_case.  Do not
            // make that comparison a boundary (eval would reject it), but
            // still traverse it so its value operands receive the boundaries
            // needed by Case lowering.
            if current_is_case && position == 0 {
                pending.push(index);
                continue;
            }
            if inputs[index] || dag.operations[index] == OperationTag::Value {
                continue;
            }
            boundaries[index] = true;
            if degrees[index] > 2 {
                pending.push(index);
            }
        }
    }
    Ok(())
}

fn is_real_boundary(op: OperationTag) -> bool {
    matches!(
        op,
        OperationTag::Evaluate
            | OperationTag::Case
            | OperationTag::Div
            | OperationTag::IntPower
            | OperationTag::Power
            | OperationTag::Exp
            | OperationTag::Sin
            | OperationTag::Cos
            | OperationTag::Tan
            | OperationTag::ArcSin
            | OperationTag::ArcCos
            | OperationTag::ArcTan
            | OperationTag::Sqrt
            | OperationTag::Abs
            | OperationTag::ArcTan2
            | OperationTag::Log
    )
}

fn mapping_requires_materialization(mapping: &StaticMapping) -> bool {
    !matches!(
        mapping,
        StaticMapping::Reshape {
            source_shape,
            target_shape,
        } if source_shape.is_empty() && target_shape.as_slice() == [1]
    )
}

fn operands(dag: &TypedDag, n: usize) -> Result<&[u32], CompileError> {
    let start = *dag
        .operand_starts
        .get(n)
        .ok_or_else(|| contextual(n as u32, "missing operand start"))? as usize;
    let end = if n + 1 < dag.operand_starts.len() {
        dag.operand_starts[n + 1] as usize
    } else {
        dag.operand_indices.len()
    };
    dag.operand_indices
        .get(start..end)
        .ok_or_else(|| contextual(n as u32, "invalid operands"))
}

fn contextual(_node: u32, reason: &'static str) -> CompileError {
    CompileError::InvalidField {
        field: "node",
        reason,
    }
}
