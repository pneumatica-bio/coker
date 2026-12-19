//! Compiler-side DAG synthesis and append operations.

use super::{
    BuilderError, Dimension, LabelledNode, OperationTag, StaticMapping, TypedDag, NO_REFERENCE,
};

impl TypedDag {
    /// Returns a copy whose selected input values are replaced by constants.
    ///
    /// `replacements` contains source input-node IDs and flattened values. Each
    /// replacement must name a declared input and exactly match that node's
    /// flattened shape. The returned DAG keeps every unspecialized input and
    /// all source nodes, mappings, and outputs unchanged.
    pub fn specialize_inputs(&self, replacements: &[(u32, &[f64])]) -> Result<Self, BuilderError> {
        let mut specialized = self.clone();
        for &(node, values) in replacements {
            let index = usize::try_from(node).expect("u32 fits usize");
            if !self.inputs.iter().any(|input| input.node == node) {
                return Err(BuilderError::InvalidSpecialization {
                    node,
                    reason: "node is not a declared input",
                });
            }
            let dimension =
                self.dimensions
                    .get(index)
                    .ok_or(BuilderError::InvalidSpecialization {
                        node,
                        reason: "node index",
                    })?;
            let shape = &self.shape_scalars
                [dimension.start as usize..dimension.start as usize + dimension.rank as usize];
            let width = shape
                .iter()
                .try_fold(1usize, |width, &extent| width.checked_mul(extent as usize));
            if width != Some(values.len()) {
                return Err(BuilderError::InvalidSpecialization {
                    node,
                    reason: "constant length does not match input shape",
                });
            }
            let constant = u32::try_from(specialized.constant_starts.len())
                .expect("constant count exceeds u32");
            specialized.constant_starts.push(
                u32::try_from(specialized.constant_scalars.len())
                    .expect("scalar count exceeds u32"),
            );
            specialized
                .constant_lengths
                .push(u32::try_from(values.len()).expect("constant length exceeds u32"));
            specialized.constant_dimensions.push(*dimension);
            specialized.constant_scalars.extend_from_slice(values);
            specialized.constant_references[index] = constant;
        }
        specialized
            .inputs
            .retain(|input| !replacements.iter().any(|(node, _)| *node == input.node));
        Ok(specialized)
    }

    /// Replaces the output boundary while retaining the source node storage.
    ///
    /// This is used by compiler synthesis passes that append or select
    /// coefficient expressions from a specialized source DAG.
    pub fn with_outputs(mut self, outputs: Vec<LabelledNode>) -> Result<Self, BuilderError> {
        if outputs
            .iter()
            .any(|output| output.node as usize >= self.operations.len())
        {
            return Err(BuilderError::InvalidMapping("output node index"));
        }
        self.outputs = outputs;
        Ok(self)
    }

    /// Rebinds existing expressions as ordered external inputs.
    /// Their original dependencies are removed, while descendants retain their
    /// source node identities, shapes, and ordinary call references.
    pub fn with_rebound_inputs(mut self, inputs: Vec<LabelledNode>) -> Result<Self, BuilderError> {
        let mut seen = std::collections::BTreeSet::new();
        for input in &inputs {
            let node = input.node as usize;
            if node >= self.operations.len() || !seen.insert(input.node) {
                return Err(BuilderError::InvalidMapping("rebound input node"));
            }
            self.operations[node] = OperationTag::Value;
            self.operand_counts[node] = 0;
            self.constant_references[node] = NO_REFERENCE;
            self.function_references[node] = NO_REFERENCE;
            self.mappings[node] = None;
        }
        self.inputs = inputs;
        Ok(self)
    }
    /// Appends a scalar constant expression for compiler synthesis.
    pub fn append_scalar_constant(&mut self, value: f64) -> u32 {
        let constant =
            u32::try_from(self.constant_starts.len()).expect("constant count exceeds u32");
        self.constant_starts
            .push(u32::try_from(self.constant_scalars.len()).expect("scalar count exceeds u32"));
        self.constant_lengths.push(1);
        self.constant_dimensions
            .push(Dimension { start: 0, rank: 0 });
        self.constant_scalars.push(value);
        self.append_node(OperationTag::Value, &[], Some(constant))
    }
    /// Appends a fixed-width one-dimensional constant vector.
    ///
    /// The vector width is retained in the node shape, including for an empty
    /// vector, so callers can materialize canonical zero-width output regions
    /// without introducing a concatenate mapping.
    pub fn append_vector_constant(&mut self, values: &[f64]) -> u32 {
        let width = u32::try_from(values.len()).expect("constant length exceeds u32");
        self.append_constant_node(values, &[width])
    }

    /// Appends a scalar operation whose operands already belong to this DAG.
    ///
    /// Synthesis callers use this for coefficient identities after specializing
    /// source decision inputs. Vector and mapped expressions remain source DAG
    /// nodes; this method is deliberately restricted to scalar glue.
    pub fn append_scalar_operation(
        &mut self,
        operation: OperationTag,
        operands: &[u32],
    ) -> Result<u32, BuilderError> {
        if operands
            .iter()
            .any(|&operand| operand as usize >= self.operations.len())
        {
            return Err(BuilderError::InvalidMapping("synthetic operand index"));
        }
        Ok(self.append_node(operation, operands, None))
    }

    /// Appends a labelled output boundary for a synthesized scalar expression.
    pub fn append_output(&mut self, label: String, node: u32) -> Result<(), BuilderError> {
        if node as usize >= self.operations.len() {
            return Err(BuilderError::UnknownLabelNode {
                kind: "output",
                label,
                node,
            });
        }
        self.outputs.push(LabelledNode { label, node });
        Ok(())
    }

    fn append_node(
        &mut self,
        operation: OperationTag,
        operands: &[u32],
        constant: Option<u32>,
    ) -> u32 {
        let node = u32::try_from(self.operations.len()).expect("node count exceeds u32");
        self.operations.push(operation);
        self.operand_starts
            .push(u32::try_from(self.operand_indices.len()).expect("operand count exceeds u32"));
        self.operand_counts
            .push(u16::try_from(operands.len()).expect("operand count exceeds u16"));
        self.operand_indices.extend_from_slice(operands);
        self.dimensions.push(Dimension { start: 0, rank: 0 });
        self.mappings.push(None);
        self.constant_references
            .push(constant.unwrap_or(NO_REFERENCE));
        self.function_references.push(NO_REFERENCE);
        node
    }

    /// Appends a shaped arithmetic operation for compiler-generated evaluator
    /// expressions. Operands must already belong to this DAG.
    pub fn append_shaped_operation(
        &mut self,
        operation: OperationTag,
        operands: &[u32],
        shape: &[u32],
    ) -> Result<u32, BuilderError> {
        if operands
            .iter()
            .any(|&operand| operand as usize >= self.operations.len())
        {
            return Err(BuilderError::InvalidMapping("synthetic operand index"));
        }
        Ok(self.append_shaped_node(operation, operands, shape, None))
    }

    /// Appends a flattened concatenation using the emitter's explicit gather
    /// mapping. The input shapes define the output shape and operand layout.
    pub fn append_concatenate(
        &mut self,
        operands: &[u32],
        input_shapes: Vec<Vec<u32>>,
    ) -> Result<u32, BuilderError> {
        if operands.len() != input_shapes.len() || operands.is_empty() {
            return Err(BuilderError::InvalidMapping("concatenate operands"));
        }
        let mut output_shape = input_shapes[0].clone();
        if output_shape.is_empty()
            || input_shapes.iter().any(|shape| {
                shape.len() != output_shape.len()
                    || shape
                        .iter()
                        .skip(1)
                        .zip(output_shape.iter().skip(1))
                        .any(|(a, b)| a != b)
            })
        {
            return Err(BuilderError::InvalidMapping("concatenate shapes"));
        }
        output_shape[0] = input_shapes
            .iter()
            .try_fold(0u32, |total, shape| total.checked_add(shape[0]))
            .ok_or(BuilderError::InvalidMapping("concatenate extent"))?;
        let node = self.append_shaped_operation(OperationTag::Neg, operands, &output_shape)?;
        self.mappings[node as usize] = Some(StaticMapping::Concatenate {
            axis: 0,
            input_shapes,
        });
        Ok(node)
    }

    /// Appends a flattened vector view of a source expression.
    ///
    /// Scalar expressions become one-element vectors so synthesized QP regions
    /// can use one concatenate path for scalar and vector constraints.
    pub fn append_flatten(&mut self, operand: u32) -> Result<u32, BuilderError> {
        let source_shape = self.node_shape(operand)?.to_vec();
        let width = source_shape
            .iter()
            .try_fold(1u32, |width, &extent| width.checked_mul(extent))
            .ok_or(BuilderError::InvalidMapping("flatten extent"))?;
        let target_shape = vec![width];
        let node = self.append_shaped_operation(OperationTag::Neg, &[operand], &target_shape)?;
        self.mappings[node as usize] = Some(StaticMapping::Reshape {
            source_shape,
            target_shape,
        });
        Ok(node)
    }

    /// Appends a one-element view of a flattened vector.
    pub fn append_element(&mut self, operand: u32, index: u32) -> Result<u32, BuilderError> {
        let source_shape = self.node_shape(operand)?.to_vec();
        let width = source_shape
            .iter()
            .try_fold(1u32, |value, &extent| value.checked_mul(extent))
            .ok_or(BuilderError::InvalidMapping("element extent"))?;
        if index >= width {
            return Err(BuilderError::InvalidMapping("element index"));
        }
        let node = self.append_shaped_operation(OperationTag::Neg, &[operand], &[1])?;
        self.mappings[node as usize] = Some(StaticMapping::Slice {
            starts: vec![index],
            limits: vec![index + 1],
            steps: vec![1],
        });
        Ok(node)
    }

    /// Appends a source DAG with selected inputs rebound to constants or
    /// already-existing nodes, returning its source-to-destination node map.
    ///
    /// This is the composition primitive for QP scenario synthesis: parameter
    /// inputs can be shared across scenarios while each decision input becomes
    /// a scenario-specific constant. All source operation, shape, mapping, and
    /// constant tables are copied into this DAG.
    pub fn append_clone(
        &mut self,
        source: &TypedDag,
        constants: &[(u32, &[f64])],
        shared_inputs: &[(u32, u32)],
    ) -> Result<Vec<u32>, BuilderError> {
        let mut remap = vec![u32::MAX; source.operations.len()];
        let mut bound_inputs = std::collections::BTreeSet::new();
        for &(source_node, destination) in shared_inputs {
            if !bound_inputs.insert(source_node)
                || !source.inputs.iter().any(|input| input.node == source_node)
                || destination as usize >= self.operations.len()
                || source.node_shape(source_node)? != self.node_shape(destination)?
            {
                return Err(BuilderError::InvalidSpecialization {
                    node: source_node,
                    reason: "invalid shared input",
                });
            }
            remap[source_node as usize] = destination;
        }
        for &(source_node, values) in constants {
            if !bound_inputs.insert(source_node)
                || !source.inputs.iter().any(|input| input.node == source_node)
            {
                return Err(BuilderError::InvalidSpecialization {
                    node: source_node,
                    reason: "node is not a declared input",
                });
            }
            let shape = source.node_shape(source_node)?;
            let width = shape
                .iter()
                .try_fold(1usize, |width, &extent| width.checked_mul(extent as usize));
            if width != Some(values.len()) {
                return Err(BuilderError::InvalidSpecialization {
                    node: source_node,
                    reason: "constant length does not match input shape",
                });
            }
            remap[source_node as usize] = self.append_constant_node(values, shape);
        }
        if source
            .inputs
            .iter()
            .any(|input| !bound_inputs.contains(&input.node))
        {
            return Err(BuilderError::InvalidMapping("unbound clone input"));
        }
        for source_node in 0..source.operations.len() {
            if source.function_references[source_node] != NO_REFERENCE {
                return Err(BuilderError::InvalidMapping("nested clone call"));
            }
        }
        for source_node in 0..source.operations.len() {
            if remap[source_node] != u32::MAX {
                continue;
            }
            let start = source.operand_starts[source_node] as usize;
            let count = source.operand_counts[source_node] as usize;
            let operands = source.operand_indices[start..start + count]
                .iter()
                .map(|&node| remap[node as usize])
                .collect::<Vec<_>>();
            if operands.contains(&u32::MAX) {
                return Err(BuilderError::InvalidMapping("clone operand remap"));
            }
            let constant = if source.constant_references[source_node] == NO_REFERENCE {
                None
            } else {
                let constant = source.constant_references[source_node] as usize;
                Some(self.append_constant(
                    &source.constant_scalars[source.constant_starts[constant] as usize
                        ..source.constant_starts[constant] as usize
                            + source.constant_lengths[constant] as usize],
                    source.constant_shape(constant)?,
                ))
            };
            let node = self.append_shaped_node(
                source.operations[source_node],
                &operands,
                source.node_shape(source_node as u32)?,
                constant,
            );
            if let Some(mapping) = &source.mappings[source_node] {
                self.mappings[node as usize] = Some(mapping.clone());
            }
            remap[source_node] = node;
        }
        Ok(remap)
    }

    fn node_shape(&self, node: u32) -> Result<&[u32], BuilderError> {
        let dimension = self
            .dimensions
            .get(node as usize)
            .ok_or(BuilderError::InvalidMapping("node index"))?;
        Ok(&self.shape_scalars
            [dimension.start as usize..dimension.start as usize + dimension.rank as usize])
    }

    fn constant_shape(&self, constant: usize) -> Result<&[u32], BuilderError> {
        let dimension = self
            .constant_dimensions
            .get(constant)
            .ok_or(BuilderError::InvalidMapping("constant index"))?;
        Ok(&self.shape_scalars
            [dimension.start as usize..dimension.start as usize + dimension.rank as usize])
    }

    fn append_constant(&mut self, values: &[f64], shape: &[u32]) -> u32 {
        let constant =
            u32::try_from(self.constant_starts.len()).expect("constant count exceeds u32");
        let start = u32::try_from(self.constant_scalars.len()).expect("scalar count exceeds u32");
        let shape_start = u32::try_from(self.shape_scalars.len()).expect("shape count exceeds u32");
        self.constant_starts.push(start);
        self.constant_lengths
            .push(u32::try_from(values.len()).expect("constant length exceeds u32"));
        self.constant_dimensions.push(Dimension {
            start: shape_start,
            rank: u16::try_from(shape.len()).expect("rank exceeds u16"),
        });
        self.constant_scalars.extend_from_slice(values);
        self.shape_scalars.extend_from_slice(shape);
        constant
    }

    fn append_constant_node(&mut self, values: &[f64], shape: &[u32]) -> u32 {
        let constant = self.append_constant(values, shape);
        self.append_shaped_node(OperationTag::Value, &[], shape, Some(constant))
    }

    fn append_shaped_node(
        &mut self,
        operation: OperationTag,
        operands: &[u32],
        shape: &[u32],
        constant: Option<u32>,
    ) -> u32 {
        let node = self.append_node(operation, operands, constant);
        let dimension = &mut self.dimensions[node as usize];
        dimension.start = u32::try_from(self.shape_scalars.len()).expect("shape count exceeds u32");
        dimension.rank = u16::try_from(shape.len()).expect("rank exceeds u16");
        self.shape_scalars.extend_from_slice(shape);
        node
    }
}
