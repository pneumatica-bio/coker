//! Canonical result selection and ordinary postsolve reconstruction.

use super::{private_qp_layer, typed_dag, CompileError, PrivateQpProgram};

/// One public QP source node's contiguous span in the canonical result buffer.
pub(super) struct QpOutputSpan {
    pub(super) node: u32,
    canonical_offset: u32,
    width: u32,
}

fn qp_node_width(qp: &PrivateQpProgram, node: u32) -> Result<u32, CompileError> {
    qp.dag
        .shape_checked(node)
        .map_err(|_| CompileError::InvalidField {
            field: "direct_output_nodes",
            reason: "selected output shape is invalid",
        })?
        .iter()
        .try_fold(1u32, |width, &extent| width.checked_mul(extent))
        .ok_or(CompileError::InvalidField {
            field: "direct_output_nodes",
            reason: "selected output width overflow",
        })
}

pub(super) fn qp_output_layout(qp: &PrivateQpProgram) -> Result<Vec<QpOutputSpan>, CompileError> {
    let cost_node = qp
        .dag
        .outputs
        .iter()
        .find(|output| output.label == qp.declaration.cost_output)
        .map(|output| output.node)
        .ok_or(CompileError::InvalidField {
            field: "cost_output",
            reason: "cost output label is absent from QP DAG outputs",
        })?;
    let mut layout = Vec::with_capacity(qp.declaration.decision_inputs.len() + 1);
    layout.push(QpOutputSpan {
        node: cost_node,
        canonical_offset: 0,
        width: 1,
    });
    let mut canonical_offset = 1u32;
    for &node in &qp.declaration.decision_inputs {
        let width = qp_node_width(qp, node)?;
        layout.push(QpOutputSpan {
            node,
            canonical_offset,
            width,
        });
        canonical_offset =
            canonical_offset
                .checked_add(width)
                .ok_or(CompileError::InvalidField {
                    field: "decision_inputs",
                    reason: "canonical QP output width overflow",
                })?;
    }
    Ok(layout)
}

fn qp_postsolve_inputs(
    qp: &PrivateQpProgram,
    layout: &[QpOutputSpan],
) -> Vec<typed_dag::LabelledNode> {
    let mut inputs = qp
        .declaration
        .parameter_inputs
        .iter()
        .map(|&node| typed_dag::LabelledNode {
            label: format!("parameter_{node}"),
            node,
        })
        .collect::<Vec<_>>();
    for span in layout {
        if !inputs.iter().any(|input| input.node == span.node) {
            inputs.push(typed_dag::LabelledNode {
                label: format!("solved_{}", span.node),
                node: span.node,
            });
        }
    }
    inputs
}

pub(super) fn qp_postsolve_dag(
    qp: &PrivateQpProgram,
    layout: &[QpOutputSpan],
) -> Result<typed_dag::TypedDag, CompileError> {
    for &node in &qp.direct_output_nodes {
        qp_node_width(qp, node)?;
    }
    let inputs = qp_postsolve_inputs(qp, layout);
    let outputs = qp
        .direct_output_nodes
        .iter()
        .enumerate()
        .map(|(index, &node)| typed_dag::LabelledNode {
            label: format!("requested_{index}"),
            node,
        })
        .collect();
    qp.dag
        .clone()
        .with_rebound_inputs(inputs)
        .and_then(|dag| dag.with_outputs(outputs))
        .map_err(|error| CompileError::InvalidQpSource {
            context: "requested outputs".into(),
            reason: error.to_string(),
        })
}

pub(super) fn attach_qp_outputs(
    qp: &PrivateQpProgram,
    layout: &[QpOutputSpan],
    program: &mut coker_bytecode::Program,
    postsolve_id: Option<usize>,
) -> Result<(), CompileError> {
    let local_output_base = private_qp_layer(program)?.output_region.byte_offset / 4;
    program.output_specs.clear();
    let layer = private_qp_layer(program)?;
    layer.direct_output_nodes = qp.direct_output_nodes.clone();
    layer.output_frame_offset = local_output_base;
    layer.public_output_bindings.clear();
    if postsolve_id.is_none() {
        for &node in &qp.direct_output_nodes {
            let span =
                layout
                    .iter()
                    .find(|span| span.node == node)
                    .ok_or(CompileError::InvalidField {
                        field: "direct_output_nodes",
                        reason: "output requires ordinary postsolve reconstruction",
                    })?;
            let destination_offset = local_output_base + span.canonical_offset;
            program.output_specs.push(coker_bytecode::OutputSpec {
                workspace_offset: destination_offset,
                length: u16::try_from(span.width).map_err(|_| CompileError::InvalidField {
                    field: "direct_output_nodes",
                    reason: "selected output width exceeds u16",
                })?,
            });
        }
        let layer = private_qp_layer(program)?;
        // Bind each physical value only once even if public outputs repeat it.
        for &node in &qp.direct_output_nodes {
            let span = layout
                .iter()
                .find(|span| span.node == node)
                .expect("validated canonical output");
            for offset in span.canonical_offset..span.canonical_offset + span.width {
                if !layer
                    .public_output_bindings
                    .iter()
                    .any(|binding| binding.source_offset == offset)
                {
                    layer
                        .public_output_bindings
                        .push(coker_bytecode::QpOutputBinding {
                            source_offset: offset,
                            destination_offset: local_output_base + offset,
                        });
                }
            }
        }
        return Ok(());
    }
    layer.public_output_bindings = (0..layer.n + 1)
        .map(|offset| coker_bytecode::QpOutputBinding {
            source_offset: offset,
            destination_offset: local_output_base + offset,
        })
        .collect();
    let postsolve_id = postsolve_id.expect("postsolve target");
    let mut input_bindings = Vec::new();
    for input in qp_postsolve_inputs(qp, layout) {
        let offset = if let Some(index) = qp
            .declaration
            .parameter_inputs
            .iter()
            .position(|&node| node == input.node)
        {
            program
                .input_specs
                .get(index)
                .ok_or(CompileError::InvalidField {
                    field: "parameter_inputs",
                    reason: "coefficient evaluator parameter ABI mismatch",
                })?
                .workspace_offset
        } else {
            local_output_base
                + layout
                    .iter()
                    .find(|span| span.node == input.node)
                    .expect("canonical postsolve input")
                    .canonical_offset
        };
        input_bindings.push(coker_bytecode::EvaluateInputBinding::Workspace { offset });
    }
    let mut output_bindings = Vec::with_capacity(qp.direct_output_nodes.len());
    for &node in &qp.direct_output_nodes {
        let width = qp_node_width(qp, node)?;
        let length = u16::try_from(width).map_err(|_| CompileError::InvalidField {
            field: "direct_output_nodes",
            reason: "selected output width exceeds u16",
        })?;
        let destination_offset = program.local_scalar_slots;
        program.local_scalar_slots =
            destination_offset
                .checked_add(width)
                .ok_or(CompileError::InvalidField {
                    field: "workspace",
                    reason: "postsolve output frame overflow",
                })?;
        program.output_specs.push(coker_bytecode::OutputSpec {
            workspace_offset: destination_offset,
            length,
        });
        output_bindings.push(coker_bytecode::EvaluateOutputBinding { destination_offset });
    }
    program
        .intermediate_layers
        .push(coker_bytecode::Layer::Evaluate(
            coker_bytecode::EvaluateLayer {
                callee_function_id: u16::try_from(postsolve_id).map_err(|_| {
                    CompileError::InvalidField {
                        field: "programs",
                        reason: "postsolve executable ID exceeds u16",
                    }
                })?,
                input_bindings,
                output_bindings,
            },
        ));
    Ok(())
}
