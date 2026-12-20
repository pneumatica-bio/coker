//! Reusable typed DAG owners and the manual source-node builder Python API.
use crate::{artifact_error, frontend};
use coker_compiler::{
    emitter::{LayerModelBuilder, SourceNode},
    typed_dag::{StaticMapping, TypedDag},
};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

#[pyclass(name = "TypedDag")]
pub(super) struct PyTypedDag {
    pub(super) dag: Option<TypedDag>,
    pub(super) source_map: Option<std::collections::HashMap<u32, u32>>,
    pub(super) import_info: Option<frontend::ImportInfo>,
}

#[pymethods]
impl PyTypedDag {
    /// Returns copied structural counts for diagnostics.
    fn counts(&self) -> PyResult<(usize, usize, usize, usize, usize)> {
        let dag = self.dag_ref()?;
        Ok((
            dag.operations.len(),
            dag.operand_indices.len(),
            dag.constant_starts.len(),
            dag.inputs.len(),
            dag.outputs.len(),
        ))
    }

    fn source_node(&self, source_index: u32) -> PyResult<u32> {
        let dag = self.dag_ref()?;
        let node = match &self.source_map {
            Some(map) => map.get(&source_index).copied(),
            None => ((source_index as usize) < dag.operations.len()).then_some(source_index),
        };
        node.ok_or_else(|| {
            artifact_error(format!(
                "source node {source_index} has no executable numeric representation"
            ))
        })
    }

    fn import_info<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.dag_ref()?;
        self.import_info
            .as_ref()
            .map(|info| info.render(py))
            .transpose()
    }

    /// Replaces one `Evaluate` target after a manual module assigns IDs.
    fn set_function_reference(&mut self, node: usize, target: u32) -> PyResult<()> {
        let dag = self
            .dag
            .as_mut()
            .ok_or_else(|| artifact_error("TypedDag ownership was transferred"))?;
        let reference = dag
            .function_references
            .get_mut(node)
            .filter(|reference| **reference != u32::MAX)
            .ok_or_else(|| artifact_error("Evaluate node has no function reference"))?;
        *reference = target;
        Ok(())
    }

    fn function_references(&self) -> PyResult<Vec<u32>> {
        Ok(self.dag_ref()?.function_references.clone())
    }

    fn output_labels(&self) -> PyResult<Vec<String>> {
        Ok(self
            .dag_ref()?
            .outputs
            .iter()
            .map(|output| output.label.clone())
            .collect())
    }
}

impl PyTypedDag {
    pub(super) fn dag_ref(&self) -> PyResult<&TypedDag> {
        self.dag
            .as_ref()
            .ok_or_else(|| artifact_error("TypedDag ownership was transferred"))
    }

    pub(super) fn imported(source: frontend::ImportedDag) -> Self {
        Self {
            dag: Some(source.dag),
            source_map: Some(source.source_map),
            import_info: Some(source.info),
        }
    }
}

#[pyclass(name = "FunctionLayerModelBuilder", unsendable)]
pub(super) struct PyFunctionLayerModelBuilder {
    builder: Option<LayerModelBuilder>,
}

#[pymethods]
impl PyFunctionLayerModelBuilder {
    #[new]
    fn new() -> Self {
        Self {
            builder: Some(LayerModelBuilder::new()),
        }
    }

    fn push_constant(&mut self, values: Vec<f64>, shape: Vec<u32>) -> PyResult<u32> {
        Ok(self.builder_mut()?.push_constant(values, shape))
    }

    #[pyo3(signature = (index, operation_tag, operands, shape, constant_reference=None, function_reference=None))]
    fn push_node(
        &mut self,
        index: u32,
        operation_tag: u8,
        operands: Vec<u32>,
        shape: Vec<u32>,
        constant_reference: Option<u32>,
        function_reference: Option<u32>,
    ) -> PyResult<()> {
        self.builder_mut()?
            .push_node(
                index,
                SourceNode {
                    operation_tag,
                    operands,
                    shape,
                    constant_reference,
                    function_reference,
                    mapping: None,
                },
            )
            .map_err(artifact_error)
    }

    fn push_mapping(&mut self, node: u32, kind: String, parameters: Vec<u32>) -> PyResult<()> {
        let mapping = match kind.as_str() {
            "select" => StaticMapping::Select {
                indices: parameters,
            },
            "reshape" => {
                let rank = *parameters
                    .first()
                    .ok_or_else(|| PyValueError::new_err("missing mapping rank"))?
                    as usize;
                let end = 1 + rank;
                let source_shape = parameters
                    .get(1..end)
                    .ok_or_else(|| PyValueError::new_err("missing mapping shape"))?
                    .to_vec();
                let target_rank = *parameters
                    .get(end)
                    .ok_or_else(|| PyValueError::new_err("missing target rank"))?
                    as usize;
                let target_shape = parameters
                    .get(end + 1..end + 1 + target_rank)
                    .ok_or_else(|| PyValueError::new_err("missing target shape"))?
                    .to_vec();
                StaticMapping::Reshape {
                    source_shape,
                    target_shape,
                }
            }
            "concatenate" | "concat" => {
                let axis = *parameters
                    .first()
                    .ok_or_else(|| PyValueError::new_err("missing concatenate axis"))?
                    as u16;
                let rank = *parameters
                    .get(1)
                    .ok_or_else(|| PyValueError::new_err("missing concatenate rank"))?
                    as usize;
                let count = *parameters
                    .get(2)
                    .ok_or_else(|| PyValueError::new_err("missing concatenate count"))?
                    as usize;
                let mut cursor = 3;
                let mut input_shapes = Vec::with_capacity(count);
                for _ in 0..count {
                    let shape_rank = *parameters
                        .get(cursor)
                        .ok_or_else(|| PyValueError::new_err("missing input rank"))?
                        as usize;
                    cursor += 1;
                    input_shapes.push(
                        parameters
                            .get(cursor..cursor + shape_rank)
                            .ok_or_else(|| PyValueError::new_err("missing input shape"))?
                            .to_vec(),
                    );
                    cursor += shape_rank;
                }
                if input_shapes.iter().any(|shape| shape.len() != rank) {
                    return Err(PyValueError::new_err("concatenate shape rank mismatch"));
                }
                StaticMapping::Concatenate { axis, input_shapes }
            }
            _ => return Err(PyValueError::new_err("unsupported static mapping kind")),
        };
        self.builder_mut()?
            .push_mapping(node, mapping)
            .map_err(artifact_error)
    }

    fn push_input(&mut self, label: String, node: u32) -> PyResult<()> {
        self.builder_mut()?.push_input(label, node);
        Ok(())
    }

    fn push_output(&mut self, label: String, node: u32) -> PyResult<()> {
        self.builder_mut()?.push_output(label, node);
        Ok(())
    }

    fn finish_tape(&mut self) -> PyResult<PyTypedDag> {
        self.builder
            .take()
            .ok_or_else(|| PyValueError::new_err("builder already finished"))?
            .finish_tape()
            .map(|dag| PyTypedDag {
                dag: Some(dag),
                source_map: None,
                import_info: None,
            })
            .map_err(artifact_error)
    }
}

impl PyFunctionLayerModelBuilder {
    fn builder_mut(&mut self) -> PyResult<&mut LayerModelBuilder> {
        self.builder
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("builder already finished"))
    }
}
