//! Order-independent source collection for canonical layer emission.

use crate::typed_dag::{Builder, BuilderCapacities, StaticMapping};
use crate::CompileError;
use std::collections::HashMap;

/// One source operation accepted in reverse-frontier order.
#[derive(Clone, Debug)]
pub struct SourceNode {
    pub operation_tag: u8,
    pub operands: Vec<u32>,
    pub shape: Vec<u32>,
    pub constant_reference: Option<u32>,
    pub function_reference: Option<u32>,
    pub mapping: Option<StaticMapping>,
}

/// One labelled source boundary.
#[derive(Clone, Debug)]
pub struct SourceBoundary {
    pub label: String,
    pub node: u32,
}

struct PackedSourceNode {
    source_index: u32,
    operation_tag: u8,
    operand_start: usize,
    operand_count: usize,
    shape_start: usize,
    shape_count: usize,
    constant_reference: Option<u32>,
    function_reference: Option<u32>,
    mapping: Option<StaticMapping>,
}

struct PackedNodes {
    entries: Vec<PackedSourceNode>,
    slots: HashMap<u32, usize>,
    operands: Vec<u32>,
    shapes: Vec<u32>,
}

impl PackedNodes {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
            slots: HashMap::new(),
            operands: Vec::new(),
            shapes: Vec::new(),
        }
    }

    fn push(&mut self, source_index: u32, node: SourceNode) -> Result<(), CompileError> {
        if self.slots.contains_key(&source_index) {
            return Err(CompileError::InvalidField {
                field: "node",
                reason: "duplicate source node",
            });
        }
        let operand_start = self.operands.len();
        self.operands.extend(node.operands);
        let shape_start = self.shapes.len();
        self.shapes.extend(node.shape);
        let slot = self.entries.len();
        self.entries.push(PackedSourceNode {
            source_index,
            operation_tag: node.operation_tag,
            operand_start,
            operand_count: self.operands.len() - operand_start,
            shape_start,
            shape_count: self.shapes.len() - shape_start,
            constant_reference: node.constant_reference,
            function_reference: node.function_reference,
            mapping: node.mapping,
        });
        self.slots.insert(source_index, slot);
        Ok(())
    }
}

/// Collects source nodes independently of their arrival order.
///
/// Callers may walk a tape backwards from its labelled outputs and submit
/// nodes in highest-index-first order. `finish_tape` reconstitutes the
/// source-indexed typed DAG; `finish` additionally invokes canonical emission.
pub struct LayerModelBuilder {
    nodes: PackedNodes,
    constants: Vec<(Vec<f64>, Vec<u32>)>,
    inputs: Vec<SourceBoundary>,
    outputs: Vec<SourceBoundary>,
}

impl LayerModelBuilder {
    /// Creates an empty, independently owned source collector.
    pub fn new() -> Self {
        Self {
            nodes: PackedNodes::new(),
            constants: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
        }
    }

    pub fn push_constant(&mut self, values: Vec<f64>, shape: Vec<u32>) -> u32 {
        let index = u32::try_from(self.constants.len()).expect("constant count exceeds u32");
        self.constants.push((values, shape));
        index
    }

    /// Stores a source node. Nodes may arrive in any order, exactly once.
    pub fn push_node(&mut self, index: u32, node: SourceNode) -> Result<(), CompileError> {
        self.nodes.push(index, node)
    }

    pub fn push_mapping(&mut self, index: u32, mapping: StaticMapping) -> Result<(), CompileError> {
        let slot = *self
            .nodes
            .slots
            .get(&index)
            .ok_or(CompileError::InvalidField {
                field: "mapping",
                reason: "source node was not submitted",
            })?;
        let node = &mut self.nodes.entries[slot];
        if node.mapping.replace(mapping).is_some() {
            return Err(CompileError::InvalidField {
                field: "mapping",
                reason: "source node already has a mapping",
            });
        }
        Ok(())
    }

    pub fn push_input(&mut self, label: String, node: u32) {
        self.inputs.push(SourceBoundary { label, node });
    }

    /// Records an output boundary in contiguous public output order.
    pub fn push_output(&mut self, label: String, node: u32) {
        self.outputs.push(SourceBoundary { label, node });
    }

    /// Consumes this collector and returns the owned typed DAG.
    pub fn finish_tape(self) -> Result<crate::typed_dag::TypedDag, CompileError> {
        let LayerModelBuilder {
            mut nodes,
            constants,
            inputs,
            outputs,
        } = self;
        nodes.entries.sort_unstable_by_key(|node| node.source_index);
        if nodes
            .entries
            .iter()
            .enumerate()
            .any(|(index, node)| node.source_index != index as u32)
        {
            return Err(CompileError::InvalidField {
                field: "nodes",
                reason: "source node indices must be contiguous",
            });
        }
        let capacities = BuilderCapacities {
            nodes: nodes.entries.len(),
            operands: nodes.operands.len(),
            constants: constants.len(),
            scalars: nodes.shapes.len()
                + constants
                    .iter()
                    .map(|(values, shape)| values.len() + shape.len())
                    .sum::<usize>(),
            inputs: inputs.len(),
            outputs: outputs.len(),
            calls: nodes
                .entries
                .iter()
                .filter(|node| node.function_reference.is_some())
                .count(),
        };
        let mut builder = Builder::new(capacities);
        for (values, shape) in constants {
            builder
                .push_constant(&values, &shape)
                .map_err(|_| CompileError::InvalidField {
                    field: "constant",
                    reason: "invalid source constant",
                })?;
        }
        let PackedNodes {
            entries,
            operands,
            shapes,
            ..
        } = nodes;
        for (index, node) in entries.into_iter().enumerate() {
            let operands = &operands[node.operand_start..node.operand_start + node.operand_count];
            let shape = &shapes[node.shape_start..node.shape_start + node.shape_count];
            builder
                .push_node(
                    index as u32,
                    node.operation_tag,
                    operands,
                    shape,
                    node.constant_reference,
                    node.function_reference,
                )
                .map_err(|_| CompileError::InvalidField {
                    field: "node",
                    reason: "invalid source node",
                })?;
            if let Some(mapping) = node.mapping {
                builder.push_mapping(index as u32, mapping).map_err(|_| {
                    CompileError::InvalidField {
                        field: "mapping",
                        reason: "invalid source mapping",
                    }
                })?;
            }
        }
        for input in inputs {
            builder.push_input(input.label, input.node).map_err(|_| {
                CompileError::InvalidField {
                    field: "input",
                    reason: "invalid source input",
                }
            })?;
        }
        for output in outputs {
            builder
                .push_output(output.label, output.node)
                .map_err(|_| CompileError::InvalidField {
                    field: "output",
                    reason: "invalid source output",
                })?;
        }
        builder
            .finish_tape()
            .map_err(|_| CompileError::InvalidField {
                field: "source",
                reason: "incomplete source model",
            })
    }
}

impl Default for LayerModelBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar_node(
        operation_tag: u8,
        operands: &[u32],
        constant_reference: Option<u32>,
    ) -> SourceNode {
        SourceNode {
            operation_tag,
            operands: operands.to_vec(),
            shape: vec![],
            constant_reference,
            function_reference: None,
            mapping: None,
        }
    }

    #[test]
    fn collector_accepts_reverse_source_order() {
        let mut builder = LayerModelBuilder::new();
        builder.push_constant(vec![1.0], vec![]);
        builder.push_node(1, scalar_node(19, &[0], None)).unwrap();
        builder.push_node(0, scalar_node(0, &[], Some(0))).unwrap();
        builder.push_input("x".into(), 0);
        builder.push_output("y".into(), 1);

        let dag = builder.finish_tape().unwrap();
        assert_eq!(dag.operations.len(), 2);
        assert_eq!(dag.operand_indices, vec![0]);
    }

    #[test]
    fn collector_rejects_sparse_source_indices_at_finish() {
        let mut builder = LayerModelBuilder::new();
        builder.push_node(2, scalar_node(0, &[], None)).unwrap();
        let error = builder.finish_tape().unwrap_err();
        assert!(matches!(
            error,
            CompileError::InvalidField {
                field: "nodes",
                reason: "source node indices must be contiguous"
            }
        ));
    }
}
