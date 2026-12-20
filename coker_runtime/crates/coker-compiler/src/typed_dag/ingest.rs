//! Capacity-checked wire/tape ingestion for [`super::TypedDag`].

use super::{Dimension, LabelledNode, OperationTag, StaticMapping, TypedDag, NO_REFERENCE};
use thiserror::Error;

/// Declared storage requirements for one [`Builder`].
/// The builder reserves exactly these capacities and [`Builder::finish_tape`]
/// rejects a partially supplied tape. A caller must therefore count the tape
/// before constructing the builder rather than relying on vector growth during
/// ingestion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuilderCapacities {
    /// Number of nodes in source order.
    pub nodes: usize,
    /// Number of flattened operand indices across all nodes.
    pub operands: usize,
    /// Number of constants.
    pub constants: usize,
    /// Number of scalar constant values and dimension extents.
    pub scalars: usize,
    /// Number of labelled inputs.
    pub inputs: usize,
    /// Number of labelled outputs.
    pub outputs: usize,
    /// Number of nested-function references.
    pub calls: usize,
}

/// A capacity or validation error raised while ingesting a tape.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum BuilderError {
    /// A caller supplied an operation tag not understood by this compiler.
    #[error("unsupported operation tag {tag}")]
    UnsupportedOperation { tag: u8 },
    /// An append would exceed a declared capacity.
    #[error("{field} capacity exceeded: declared {capacity}, attempted {attempted}")]
    CapacityExceeded {
        /// Logical storage field.
        field: &'static str,
        /// Declared maximum element count.
        capacity: usize,
        /// Attempted element count.
        attempted: usize,
    },
    /// Nodes must arrive in source order.
    #[error("node index {actual} is out of order; expected {expected}")]
    NodeOutOfOrder {
        /// Next valid node index.
        expected: u32,
        /// Supplied node index.
        actual: u32,
    },
    /// An operand refers to a node not yet supplied.
    #[error("node {node} operand {operand_position} has forward reference {operand}")]
    ForwardReference {
        /// Node being ingested.
        node: u32,
        /// Operand position within the node.
        operand_position: usize,
        /// Invalid referenced node.
        operand: u32,
    },
    /// A dimension contains a zero extent.
    #[error("{field} dimension {dimension_index} has zero extent")]
    ZeroExtent {
        /// Owning field.
        field: &'static str,
        /// Zero extent position.
        dimension_index: usize,
    },
    /// A node refers to a constant not yet supplied.
    #[error("node {node} references unavailable constant {constant}")]
    UnknownConstant {
        /// Node being ingested.
        node: u32,
        /// Constant index.
        constant: u32,
    },
    /// A labelled boundary references an unavailable node.
    #[error("{kind} label {label:?} references unavailable node {node}")]
    UnknownLabelNode {
        /// `input` or `output`.
        kind: &'static str,
        /// Copied label.
        label: String,
        /// Invalid node index.
        node: u32,
    },
    /// Mapping parameters are checked before they can reach emission.
    #[error("invalid static mapping: {0}")]
    InvalidMapping(&'static str),
    /// Input replacement does not match the source input boundary.
    #[error("invalid input specialization at node {node}: {reason}")]
    InvalidSpecialization {
        /// Source node selected for replacement.
        node: u32,
        /// Validation failure.
        reason: &'static str,
    },
    /// `finish_tape` found an incompletely filled declared storage field.
    #[error("incomplete {field}: declared {declared}, received {received}")]
    Incomplete {
        /// Logical storage field.
        field: &'static str,
        /// Declared element count.
        declared: usize,
        /// Received element count.
        received: usize,
    },
}

/// Capacity-checked owner used to construct a [`TypedDag`] in source order.
#[derive(Debug)]
pub struct Builder {
    capacities: BuilderCapacities,
    dag: TypedDag,
    call_count: usize,
}

impl Builder {
    /// Allocates all storage required for a tape with `capacities`.
    pub fn new(capacities: BuilderCapacities) -> Self {
        Self {
            capacities,
            dag: TypedDag {
                operations: Vec::with_capacity(capacities.nodes),
                operand_starts: Vec::with_capacity(capacities.nodes),
                operand_counts: Vec::with_capacity(capacities.nodes),
                operand_indices: Vec::with_capacity(capacities.operands),
                dimensions: Vec::with_capacity(capacities.nodes),
                constant_references: Vec::with_capacity(capacities.nodes),
                function_references: Vec::with_capacity(capacities.nodes),
                constant_starts: Vec::with_capacity(capacities.constants),
                constant_lengths: Vec::with_capacity(capacities.constants),
                constant_dimensions: Vec::with_capacity(capacities.constants),
                constant_scalars: Vec::with_capacity(capacities.scalars),
                shape_scalars: Vec::with_capacity(capacities.scalars),
                inputs: Vec::with_capacity(capacities.inputs),
                outputs: Vec::with_capacity(capacities.outputs),
                mappings: Vec::with_capacity(capacities.nodes),
            },
            call_count: 0,
        }
    }

    /// Copies one constant and its shape into compiler-owned storage.
    pub fn push_constant(&mut self, values: &[f64], shape: &[u32]) -> Result<u32, BuilderError> {
        self.require_capacity(
            "constants",
            self.dag.constant_starts.len() + 1,
            self.capacities.constants,
        )?;
        self.require_shape("constant", shape)?;
        self.require_capacity(
            "scalars",
            self.dag.constant_scalars.len()
                + self.dag.shape_scalars.len()
                + values.len()
                + shape.len(),
            self.capacities.scalars,
        )?;
        let start =
            u32::try_from(self.dag.constant_scalars.len()).expect("declared capacity exceeds u32");
        self.dag.constant_starts.push(start);
        self.dag
            .constant_lengths
            .push(u32::try_from(values.len()).expect("declared capacity exceeds u32"));
        self.dag.constant_scalars.extend_from_slice(values);
        let dimension = self.push_dimension(shape)?;
        self.dag.constant_dimensions.push(dimension);
        Ok(u32::try_from(self.dag.constant_starts.len() - 1)
            .expect("declared capacity exceeds u32"))
    }

    /// Appends one source-order node and validates every index immediately.
    pub fn push_node(
        &mut self,
        index: u32,
        operation_tag: u8,
        operands: &[u32],
        shape: &[u32],
        constant_reference: Option<u32>,
        function_reference: Option<u32>,
    ) -> Result<(), BuilderError> {
        let expected =
            u32::try_from(self.dag.operations.len()).expect("declared capacity exceeds u32");
        if index != expected {
            return Err(BuilderError::NodeOutOfOrder {
                expected,
                actual: index,
            });
        }
        self.require_capacity(
            "nodes",
            self.dag.operations.len() + 1,
            self.capacities.nodes,
        )?;
        self.require_capacity(
            "operands",
            self.dag.operand_indices.len() + operands.len(),
            self.capacities.operands,
        )?;
        self.require_shape("node", shape)?;
        if let Some(constant) = constant_reference {
            if usize::try_from(constant).expect("u32 fits usize") >= self.dag.constant_starts.len()
            {
                return Err(BuilderError::UnknownConstant {
                    node: index,
                    constant,
                });
            }
        }
        for (operand_position, &operand) in operands.iter().enumerate() {
            if operand >= index {
                return Err(BuilderError::ForwardReference {
                    node: index,
                    operand_position,
                    operand,
                });
            }
        }
        if function_reference.is_some() {
            self.require_capacity("calls", self.call_count + 1, self.capacities.calls)?;
            self.call_count += 1;
        }
        self.dag
            .operations
            .push(OperationTag::try_from(operation_tag)?);
        self.dag.operand_starts.push(
            u32::try_from(self.dag.operand_indices.len()).expect("declared capacity exceeds u32"),
        );
        self.dag
            .operand_counts
            .push(
                u16::try_from(operands.len()).map_err(|_| BuilderError::CapacityExceeded {
                    field: "node operands",
                    capacity: usize::from(u16::MAX),
                    attempted: operands.len(),
                })?,
            );
        self.dag.operand_indices.extend_from_slice(operands);
        let dimension = self.push_dimension(shape)?;
        self.dag.dimensions.push(dimension);
        self.dag.mappings.push(None);
        self.dag
            .constant_references
            .push(constant_reference.unwrap_or(NO_REFERENCE));
        self.dag
            .function_references
            .push(function_reference.unwrap_or(NO_REFERENCE));
        Ok(())
    }

    /// Attaches and validates an explicit static mapping to an existing node.
    pub fn push_mapping(&mut self, node: u32, mapping: StaticMapping) -> Result<(), BuilderError> {
        let index = usize::try_from(node).expect("u32 fits usize");
        let output = self
            .dag
            .dimensions
            .get(index)
            .ok_or(BuilderError::InvalidMapping("node index"))?;
        let start = output.start as usize;
        let shape = &self.dag.shape_scalars[start..start + output.rank as usize];
        mapping.validate(shape)?;
        let slot = self
            .dag
            .mappings
            .get_mut(index)
            .ok_or(BuilderError::InvalidMapping("node index"))?;
        if slot.is_some() {
            return Err(BuilderError::InvalidMapping("duplicate mapping"));
        }
        *slot = Some(mapping);
        Ok(())
    }

    /// Appends a labelled input boundary in source order.
    pub fn push_input(&mut self, label: String, node: u32) -> Result<(), BuilderError> {
        self.push_label("input", label, node, true)
    }

    /// Appends a labelled output boundary in source order.
    pub fn push_output(&mut self, label: String, node: u32) -> Result<(), BuilderError> {
        self.push_label("output", label, node, false)
    }

    /// Verifies every declared count and returns the pure Rust tape.
    pub fn finish_tape(self) -> Result<TypedDag, BuilderError> {
        self.require_complete("nodes", self.capacities.nodes, self.dag.operations.len())?;
        self.require_complete(
            "operands",
            self.capacities.operands,
            self.dag.operand_indices.len(),
        )?;
        self.require_complete(
            "constants",
            self.capacities.constants,
            self.dag.constant_starts.len(),
        )?;
        self.require_complete(
            "scalars",
            self.capacities.scalars,
            self.dag.constant_scalars.len() + self.dag.shape_scalars.len(),
        )?;
        self.require_complete("outputs", self.capacities.outputs, self.dag.outputs.len())?;
        self.require_complete("calls", self.capacities.calls, self.call_count)?;
        Ok(self.dag)
    }

    fn push_label(
        &mut self,
        kind: &'static str,
        label: String,
        node: u32,
        input: bool,
    ) -> Result<(), BuilderError> {
        if usize::try_from(node).expect("u32 fits usize") >= self.dag.operations.len() {
            return Err(BuilderError::UnknownLabelNode { kind, label, node });
        }
        let (length, capacity) = if input {
            (self.dag.inputs.len(), self.capacities.inputs)
        } else {
            (self.dag.outputs.len(), self.capacities.outputs)
        };
        self.require_capacity(
            if input { "inputs" } else { "outputs" },
            length + 1,
            capacity,
        )?;
        let labelled = LabelledNode { label, node };
        if input {
            self.dag.inputs.push(labelled);
        } else {
            self.dag.outputs.push(labelled);
        }
        Ok(())
    }

    fn push_dimension(&mut self, shape: &[u32]) -> Result<Dimension, BuilderError> {
        let start =
            u32::try_from(self.dag.shape_scalars.len()).expect("declared capacity exceeds u32");
        self.dag.shape_scalars.extend_from_slice(shape);
        Ok(Dimension {
            start,
            rank: u16::try_from(shape.len()).expect("declared rank exceeds u16"),
        })
    }

    fn require_shape(&self, field: &'static str, shape: &[u32]) -> Result<(), BuilderError> {
        for (dimension_index, &extent) in shape.iter().enumerate() {
            if extent == 0 {
                return Err(BuilderError::ZeroExtent {
                    field,
                    dimension_index,
                });
            }
        }
        self.require_capacity(
            "scalars",
            self.dag.constant_scalars.len() + self.dag.shape_scalars.len() + shape.len(),
            self.capacities.scalars,
        )
    }

    fn require_capacity(
        &self,
        field: &'static str,
        attempted: usize,
        capacity: usize,
    ) -> Result<(), BuilderError> {
        if attempted > capacity {
            return Err(BuilderError::CapacityExceeded {
                field,
                capacity,
                attempted,
            });
        }
        Ok(())
    }

    fn require_complete(
        &self,
        field: &'static str,
        declared: usize,
        received: usize,
    ) -> Result<(), BuilderError> {
        if declared != received {
            return Err(BuilderError::Incomplete {
                field,
                declared,
                received,
            });
        }
        Ok(())
    }
}
