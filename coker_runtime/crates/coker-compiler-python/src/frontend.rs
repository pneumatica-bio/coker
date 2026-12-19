//! Coker protocol import. Python objects live only inside this ownership boundary.
mod constants;
mod mappings;
pub(crate) mod qp;
mod source;

pub(crate) use source::import;
use source::{CallArgument, CallableBinding, Importer, Protocol};

use super::{artifact_error, PyMathematicalProgram};
use coker_compiler::{
    emitter::{LayerModelBuilder, SourceNode},
    typed_dag::{StaticMapping, TypedDag},
    ModuleComposition, PrivateQpProgram,
};
use constants::{read_constant, ConstantData, ImportStats, SparseConstant};
use pyo3::{
    exceptions::{PyNotImplementedError, PyValueError},
    prelude::*,
    types::{PyDict, PyTuple},
};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Default)]
pub(crate) struct ImportInfo {
    stats: ImportStats,
    pub source_nodes: usize,
    pub dag_nodes: usize,
    pub ordinary_programs: usize,
    pub private_programs: usize,
}
impl ImportInfo {
    fn merge(&mut self, other: &Self) {
        self.stats.buffer_borrows += other.stats.buffer_borrows;
        self.stats.buffer_normalizations += other.stats.buffer_normalizations;
        self.stats.dense_constant_elements += other.stats.dense_constant_elements;
        self.stats.sparse_nonzeros += other.stats.sparse_nonzeros;
        self.stats.owned_constant_bytes += other.stats.owned_constant_bytes;
        self.stats.selector_index_elements += other.stats.selector_index_elements;
        self.source_nodes += other.source_nodes;
        self.dag_nodes += other.dag_nodes;
    }
    pub fn render<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let info = PyDict::new(py);
        info.set_item("buffer_borrows", self.stats.buffer_borrows)?;
        info.set_item("buffer_normalizations", self.stats.buffer_normalizations)?;
        info.set_item(
            "dense_constant_elements",
            self.stats.dense_constant_elements,
        )?;
        info.set_item("sparse_nonzeros", self.stats.sparse_nonzeros)?;
        info.set_item("owned_constant_bytes", self.stats.owned_constant_bytes)?;
        info.set_item(
            "selector_index_elements",
            self.stats.selector_index_elements,
        )?;
        info.set_item("source_nodes", self.source_nodes)?;
        info.set_item("dag_nodes", self.dag_nodes)?;
        info.set_item("ordinary_programs", self.ordinary_programs)?;
        info.set_item("private_programs", self.private_programs)?;
        Ok(info)
    }
}
pub(crate) struct ImportedDag {
    pub dag: TypedDag,
    pub source_map: HashMap<u32, u32>,
    pub info: ImportInfo,
}
pub(crate) struct ImportedModule {
    pub dags: Vec<ImportedDag>,
    pub private: Vec<PrivateQpProgram>,
}
impl ImportedModule {
    pub fn into_composition(self) -> ModuleComposition {
        ModuleComposition {
            ordinary_programs: self.dags.into_iter().map(|dag| dag.dag).collect(),
            qp_programs: self.private,
        }
    }
}
fn values<'py>(value: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    value.try_iter()?.collect()
}
fn invalid(message: impl Into<String>) -> PyErr {
    PyValueError::new_err(message.into())
}
fn unsupported(message: impl Into<String>) -> PyErr {
    PyNotImplementedError::new_err(message.into())
}
fn width(shape: &[u32]) -> PyResult<usize> {
    shape
        .iter()
        .try_fold(1usize, |size, &extent| size.checked_mul(extent as usize))
        .ok_or_else(|| invalid("numeric shape width overflows usize"))
}
fn operation_tag(name: &str) -> PyResult<u8> {
    Ok(match name {
        "VALUE" => 0,
        "ADD" => 1,
        "SUB" => 2,
        "MUL" => 3,
        "DIV" => 4,
        "MATMUL" => 5,
        "INT_PWR" => 6,
        "PWR" => 7,
        "EXP" => 8,
        "SIN" => 9,
        "COS" => 10,
        "TAN" => 11,
        "ARCSIN" => 12,
        "ARCCOS" => 13,
        "ARCTAN" => 14,
        "SQRT" => 15,
        "DOT" => 16,
        "CROSS" => 17,
        "TRANSPOSE" => 18,
        "NEG" => 19,
        "ABS" => 20,
        "CASE" => 21,
        "EQUAL" => 22,
        "ARCTAN2" => 23,
        "LESS_THAN" => 24,
        "LESS_EQUAL" => 25,
        "EVALUATE" => 26,
        "LOG" => 27,
        _ => return Err(unsupported(format!("unsupported Coker operation {name}"))),
    })
}
struct SparseOperand<'a> {
    constant: &'a SparseConstant,
    source_index: usize,
}

enum SparseProductKind {
    LeftMatmul,
    RightMatmul,
    Dot,
}

struct FunctionGraph<'py> {
    tape: Bound<'py, PyAny>,
    nodes: Bound<'py, PyAny>,
    dims: Vec<Bound<'py, PyAny>>,
    input_indices: Vec<i64>,
    input_names: Vec<String>,
    function_inputs: HashSet<usize>,
    bindings: HashMap<usize, CallableBinding<'py>>,
    declared_inputs: HashSet<usize>,
    source_map: HashMap<u32, u32>,
    lowering: HashSet<usize>,
    constants: HashMap<usize, ConstantData>,
    builder: LayerModelBuilder,
    next: u32,
    stats: ImportStats,
}
impl<'py> FunctionGraph<'py> {
    fn new(function: &Bound<'py, PyAny>, protocol: &Protocol<'py>) -> PyResult<Self> {
        Self::from_tape(function.getattr("tape")?, protocol)
    }
    fn from_tape(tape: Bound<'py, PyAny>, protocol: &Protocol<'py>) -> PyResult<Self> {
        let nodes = tape.getattr("nodes")?;
        let dims = values(&tape.getattr("dim")?)?;
        if nodes.len()? != dims.len() {
            return Err(invalid("tape nodes and dimensions have different lengths"));
        }
        if dims.len() > u32::MAX as usize {
            return Err(invalid("source node count exceeds u32"));
        }
        let input_indices = tape.getattr("input_indicies")?.extract::<Vec<i64>>()?;
        let input_names = tape.getattr("input_names")?.extract::<Vec<String>>()?;
        if input_indices.len() != input_names.len() {
            return Err(invalid("input indices and names have different lengths"));
        }
        let mut declared_inputs = HashSet::new();
        let mut function_inputs = HashSet::new();
        for &index in &input_indices {
            if index < 0 {
                continue;
            }
            let index = index as usize;
            declared_inputs.insert(index);
            let dim = dims
                .get(index)
                .ok_or_else(|| invalid("input source index is outside tape"))?;
            if dim.is_instance(&protocol.function_space)? {
                function_inputs.insert(index);
            }
        }
        Ok(Self {
            tape,
            nodes,
            dims,
            input_indices,
            input_names,
            function_inputs,
            bindings: HashMap::new(),
            declared_inputs,
            source_map: HashMap::new(),
            lowering: HashSet::new(),
            constants: HashMap::new(),
            builder: LayerModelBuilder::new(),
            next: 0,
            stats: ImportStats::default(),
        })
    }
    fn index(&self, tracer: &Bound<'py, PyAny>, protocol: &Protocol<'py>) -> PyResult<usize> {
        if !tracer.is_instance(&protocol.tracer)? {
            return Err(invalid("numeric operand is not a Coker Tracer"));
        }
        if !tracer.getattr("tape")?.is(&self.tape) {
            return Err(invalid("source Tracer belongs to a foreign tape"));
        }
        let index = tracer.getattr("index")?.extract::<i64>()?;
        let index = usize::try_from(index).map_err(|_| invalid("source node index is negative"))?;
        if index >= self.dims.len() {
            return Err(invalid(format!("source node {index} is outside tape")));
        }
        Ok(index)
    }
    fn push(
        &mut self,
        tag: u8,
        operands: Vec<u32>,
        shape: Vec<u32>,
        constant: Option<u32>,
        function: Option<u32>,
        mapping: Option<StaticMapping>,
    ) -> PyResult<u32> {
        let node = self.next;
        self.next = node
            .checked_add(1)
            .ok_or_else(|| invalid("DAG node count exceeds u32"))?;
        self.builder
            .push_node(
                node,
                SourceNode {
                    operation_tag: tag,
                    operands,
                    shape,
                    constant_reference: constant,
                    function_reference: function,
                    mapping,
                },
            )
            .map_err(artifact_error)?;
        Ok(node)
    }
    fn literal(&mut self, value: f64) -> PyResult<u32> {
        self.stats.owned_constant_bytes += std::mem::size_of::<f64>();
        self.stats.dense_constant_elements += 1;
        let reference = self.builder.push_constant(vec![value], Vec::new());
        self.push(0, Vec::new(), Vec::new(), Some(reference), None, None)
    }
    fn select(
        &mut self,
        source: u32,
        source_shape: &[u32],
        indices: Vec<u32>,
        shape: Vec<u32>,
    ) -> PyResult<u32> {
        let mapping = mappings::select_mapping(indices, source_shape, &shape, &mut self.stats)?;
        self.push(19, vec![source], shape, None, None, Some(mapping))
    }
    fn operands(
        &mut self,
        args: &[Bound<'py, PyAny>],
        importer: &mut Importer<'py>,
        id: usize,
    ) -> PyResult<Vec<u32>> {
        args.iter()
            .map(|arg| {
                let index = self.index(arg, &importer.protocol)?;
                self.lower(index, importer, id)
            })
            .collect()
    }
    fn constant(&mut self, index: usize, importer: &Importer<'py>) -> PyResult<bool> {
        if self.constants.contains_key(&index) {
            return Ok(true);
        }
        if self.source_map.contains_key(&(index as u32)) {
            return Ok(false);
        }
        if self.declared_inputs.contains(&index) {
            return Ok(false);
        }
        let raw = self.nodes.get_item(index)?;
        let Ok(tuple) = raw.downcast::<PyTuple>() else {
            return Ok(false);
        };
        if tuple.len() != 2 {
            return Ok(false);
        }
        let operation = tuple.get_item(0)?;
        if !operation.is_instance(&importer.protocol.op)?
            || operation.getattr("name")?.extract::<String>()? != "VALUE"
        {
            return Ok(false);
        }
        let shape = importer.protocol.shape(&self.dims[index])?;
        let data = read_constant(importer.py, &tuple.get_item(1)?, &shape, &mut self.stats)?;
        self.constants.insert(index, data);
        Ok(true)
    }
    fn lower(&mut self, index: usize, importer: &mut Importer<'py>, id: usize) -> PyResult<u32> {
        if let Some(&node) = self.source_map.get(&(index as u32)) {
            return Ok(node);
        }
        if !self.lowering.insert(index) {
            return Err(invalid(format!("recursive source graph at node {index}")));
        }
        let result = self.lower_inner(index, importer, id).map_err(|error| {
            let message = format!("function {id}, source node {index}: {error}");
            if error.is_instance_of::<PyNotImplementedError>(importer.py) {
                unsupported(message)
            } else {
                invalid(message)
            }
        });
        self.lowering.remove(&index);
        if let Ok(node) = result {
            self.source_map.insert(index as u32, node);
        }
        result
    }
    fn lower_inner(
        &mut self,
        index: usize,
        importer: &mut Importer<'py>,
        id: usize,
    ) -> PyResult<u32> {
        if index >= self.dims.len() {
            return Err(invalid("source index is outside tape"));
        }
        if self.function_inputs.contains(&index) {
            return Err(unsupported(
                "function-valued source has no executable numeric representation",
            ));
        }
        let dim = self.dims[index].clone();
        if self.declared_inputs.contains(&index) {
            return self.push(
                0,
                Vec::new(),
                importer.protocol.shape(&dim)?,
                None,
                None,
                None,
            );
        }
        let raw = self.nodes.get_item(index)?;
        let tuple = raw
            .downcast::<PyTuple>()
            .map_err(|_| unsupported("unsupported ordinary tape node"))?;
        if tuple.is_empty() {
            return Err(invalid("empty operation tuple"));
        }
        let operation = tuple.get_item(0)?;
        let args = tuple.iter().skip(1).collect::<Vec<_>>();
        if operation.is_instance(&importer.protocol.select)? {
            if args.len() != 1 {
                return Err(invalid("SELECT requires exactly one bundle operand"));
            }
            let source_index = self.index(&args[0], &importer.protocol)?;
            let bundle_dim = self.dims[source_index].clone();
            if !bundle_dim.is_instance(&importer.protocol.bundle)? {
                return Err(invalid("SELECT operand is not a result bundle"));
            }
            let outputs = values(&bundle_dim.getattr("outputs")?)?;
            let selected = operation.getattr("index")?.extract::<usize>()?;
            let output = outputs
                .get(selected)
                .ok_or_else(|| invalid("SELECT index outside result bundle"))?;
            let shape = importer.protocol.shape(output)?;
            let mut offset = 0usize;
            for previous in &outputs[..selected] {
                if !previous.is_none() {
                    offset += width(&importer.protocol.shape(previous)?)?;
                }
            }
            let source_shape = importer.protocol.result_shape(&bundle_dim)?;
            let source = self.lower(source_index, importer, id)?;
            let indices = (offset..offset + width(&shape)?)
                .map(|index| u32::try_from(index).map_err(|_| invalid("selector index overflow")))
                .collect::<PyResult<Vec<_>>>()?;
            return self.select(source, &source_shape, indices, shape);
        }
        if operation.is_instance(&importer.protocol.qp_call)? {
            let reference = importer.register_qp(&operation.getattr("metadata")?, None)?;
            let operands = self.operands(&args, importer, id)?;
            let node = self.push(
                26,
                operands,
                importer.protocol.shape(&dim)?,
                None,
                Some(0),
                None,
            )?;
            importer.pending.push((id, node, reference));
            return Ok(node);
        }
        if operation.is_instance(&importer.protocol.reshape)? {
            if args.len() != 1 {
                return Err(invalid("reshape requires one operand"));
            }
            let source_index = self.index(&args[0], &importer.protocol)?;
            let source_shape = importer.protocol.shape(&self.dims[source_index])?;
            let target_shape = importer.protocol.shape(&dim)?;
            let source = self.lower(source_index, importer, id)?;
            return self.push(
                19,
                vec![source],
                target_shape.clone(),
                None,
                None,
                Some(StaticMapping::Reshape {
                    source_shape,
                    target_shape,
                }),
            );
        }
        if operation.is_instance(&importer.protocol.concatenate)? {
            let shape = importer.protocol.shape(&dim)?;
            let axis = operation.getattr("axis")?.extract::<i64>()?;
            let axis = if axis < 0 {
                axis + shape.len() as i64
            } else {
                axis
            };
            let axis = u16::try_from(axis).map_err(|_| invalid("concatenate axis outside rank"))?;
            let mut shapes = Vec::new();
            let mut operands = Vec::new();
            for argument in &args {
                let source_index = self.index(argument, &importer.protocol)?;
                let source_shape = importer.protocol.shape(&self.dims[source_index])?;
                let mut node = self.lower(source_index, importer, id)?;
                // Coker concatenates scalars and vectors along their sole axis.
                let source_shape = if source_shape.is_empty() {
                    let target_shape = vec![1];
                    node = self.push(
                        19,
                        vec![node],
                        target_shape.clone(),
                        None,
                        None,
                        Some(StaticMapping::Reshape {
                            source_shape,
                            target_shape: target_shape.clone(),
                        }),
                    )?;
                    target_shape
                } else {
                    source_shape
                };
                shapes.push(source_shape);
                operands.push(node);
            }
            return self.push(
                19,
                operands,
                shape,
                None,
                None,
                Some(StaticMapping::Concatenate {
                    axis,
                    input_shapes: shapes,
                }),
            );
        }
        if !operation.is_instance(&importer.protocol.op)? {
            return Err(unsupported(format!(
                "unsupported ordinary operation {}",
                operation.get_type().name()?
            )));
        }
        let name = operation.getattr("name")?.extract::<String>()?;
        if name == "FUNCTION" || name == "BIND" {
            return Err(unsupported(
                "graph-only function source has no numeric representation",
            ));
        }
        if name == "VALUE" {
            if !self.constant(index, importer)? {
                return Err(invalid("VALUE requires one numeric constant"));
            }
            let data = self
                .constants
                .remove(&index)
                .ok_or_else(|| invalid("missing constant snapshot"))?;
            let shape = importer.protocol.shape(&dim)?;
            let dense = match data {
                ConstantData::Dense(values) => values,
                ConstantData::Sparse(sparse) => self.materialize(&sparse, &shape)?,
            };
            let reference = self.builder.push_constant(dense, shape.clone());
            return self.push(0, Vec::new(), shape, Some(reference), None, None);
        }
        if name == "EVALUATE" {
            let callee = args
                .first()
                .ok_or_else(|| invalid("EVALUATE missing callee"))?;
            let mut seen = HashSet::new();
            let binding = self.resolve(callee.clone(), importer, id, &mut seen)?;
            let mut expanded = args[1..]
                .iter()
                .map(|argument| self.argument(argument.clone(), importer, id, &mut seen))
                .collect::<PyResult<Vec<_>>>()?;
            for (position, capture) in binding.captures {
                if position > expanded.len() {
                    return Err(invalid("BIND position is outside evaluated arguments"));
                }
                expanded.insert(position, capture);
            }
            let private = importer.private_reference(&binding.target)?;
            let (reference, operands) = if let Some(reference) = private {
                let operands = expanded
                    .into_iter()
                    .map(|argument| match argument {
                        CallArgument::Numeric { node, .. } => Ok(node),
                        _ => Err(invalid("private QP call requires numeric operands")),
                    })
                    .collect::<PyResult<Vec<_>>>()?;
                (reference, operands)
            } else {
                self.ordinary_call(&binding.target, expanded, importer)?
            };
            let node = self.push(
                26,
                operands,
                importer.protocol.result_shape(&dim)?,
                None,
                Some(reference),
                None,
            )?;
            if private.is_some() {
                importer.pending.push((id, node, reference as usize));
            }
            return Ok(node);
        }
        let tag = operation_tag(&name)?;
        let shape = importer.protocol.shape(&dim)?;
        if (name == "MATMUL" || name == "DOT") && args.len() == 2 {
            for side in 0..2 {
                let source_index = self.index(&args[side], &importer.protocol)?;
                if self.constant(source_index, importer)? {
                    if let Some(ConstantData::Sparse(_)) = self.constants.get(&source_index) {
                        let Some(ConstantData::Sparse(sparse)) =
                            self.constants.remove(&source_index)
                        else {
                            unreachable!()
                        };
                        let result = self.sparse_product(
                            SparseOperand {
                                constant: &sparse,
                                source_index,
                            },
                            &args[1 - side],
                            if name == "DOT" {
                                SparseProductKind::Dot
                            } else if side == 0 {
                                SparseProductKind::LeftMatmul
                            } else {
                                SparseProductKind::RightMatmul
                            },
                            &shape,
                            importer,
                            id,
                        );
                        self.constants
                            .insert(source_index, ConstantData::Sparse(sparse));
                        return result;
                    }
                }
            }
        }
        let operands = self.operands(&args, importer, id)?;
        self.push(tag, operands, shape, None, None, None)
    }
    fn materialize(&mut self, sparse: &SparseConstant, shape: &[u32]) -> PyResult<Vec<f64>> {
        let mut dense = vec![0.0; width(shape)?];
        let columns = *shape
            .last()
            .ok_or_else(|| invalid("sparse scalar constant unsupported"))?
            as usize;
        for row in 0..sparse.row_offsets.len() - 1 {
            for entry in sparse.row_offsets[row]..sparse.row_offsets[row + 1] {
                dense[row * columns + sparse.columns[entry] as usize] += sparse.values[entry];
            }
        }
        self.stats.dense_constant_elements += dense.len();
        self.stats.owned_constant_bytes += dense.len() * std::mem::size_of::<f64>();
        Ok(dense)
    }
    fn sparse_product(
        &mut self,
        operand: SparseOperand<'_>,
        other: &Bound<'py, PyAny>,
        kind: SparseProductKind,
        output_shape: &[u32],
        importer: &mut Importer<'py>,
        id: usize,
    ) -> PyResult<u32> {
        let SparseOperand {
            constant: sparse,
            source_index: sparse_index,
        } = operand;
        let left = matches!(kind, SparseProductKind::LeftMatmul);
        let dot = matches!(kind, SparseProductKind::Dot);
        let sparse_shape = importer.protocol.shape(&self.dims[sparse_index])?;
        let other_index = self.index(other, &importer.protocol)?;
        let other_shape = importer.protocol.shape(&self.dims[other_index])?;
        if other_index != sparse_index {
            self.constant(other_index, importer)?;
        }
        let other_sparse = if other_index == sparse_index {
            Some(sparse)
        } else {
            match self.constants.get(&other_index) {
                Some(ConstantData::Sparse(other)) => Some(other),
                _ => None,
            }
        };
        let sparse_other = if let Some(other) = other_sparse {
            let mut entries = HashMap::<usize, f64>::new();
            let other_columns = *other_shape
                .last()
                .ok_or_else(|| invalid("sparse scalar operand unsupported"))?
                as usize;
            for row in 0..other.row_offsets.len() - 1 {
                for entry in other.row_offsets[row]..other.row_offsets[row + 1] {
                    *entries
                        .entry(row * other_columns + other.columns[entry] as usize)
                        .or_default() += other.values[entry];
                }
            }
            Some(entries)
        } else {
            None
        };
        let other_node = if sparse_other.is_some() {
            None
        } else {
            Some(self.lower(other_index, importer, id)?)
        };
        if left && !dot && other_shape.len() == 1 {
            if let Some(other_node) = other_node {
                if let Some(mapping) = mappings::sparse_selector_mapping(
                    sparse,
                    &other_shape,
                    output_shape,
                    &mut self.stats,
                )? {
                    return self.push(
                        19,
                        vec![other_node],
                        output_shape.to_vec(),
                        None,
                        None,
                        Some(mapping),
                    );
                }
            }
        }
        let columns = *sparse_shape
            .last()
            .ok_or_else(|| invalid("sparse product requires vector or matrix"))?
            as usize;
        let sparse_rows = if sparse_shape.len() == 1 {
            1
        } else {
            sparse_shape[0] as usize
        };
        let right_vector = !left && !dot && sparse_shape.len() == 1;
        let output_width = width(output_shape)?;
        let mut sums = vec![None; output_width];
        if dot {
            if width(&other_shape)? != width(&sparse_shape)? || output_width != 1 {
                return Err(invalid("sparse DOT shape mismatch"));
            }
        } else if left {
            if sparse_shape.len() != 2
                || other_shape.first().copied() != Some(columns as u32)
                || output_width != sparse_rows * width(&other_shape[1..])?
            {
                return Err(invalid("sparse left MATMUL shape mismatch"));
            }
        } else if right_vector {
            if other_shape.last().copied() != Some(columns as u32)
                || output_width != width(&other_shape[..other_shape.len().saturating_sub(1)])?
            {
                return Err(invalid("sparse right-vector MATMUL shape mismatch"));
            }
        } else if other_shape.last().copied() != Some(sparse_rows as u32)
            || output_width != width(&other_shape[..other_shape.len().saturating_sub(1)])? * columns
        {
            return Err(invalid("sparse right MATMUL shape mismatch"));
        }
        let trailing = if dot {
            1
        } else if left {
            width(&other_shape[1..])?
        } else {
            width(&other_shape[..other_shape.len() - 1])?
        };
        for row in 0..sparse_rows {
            for entry in sparse.row_offsets[row]..sparse.row_offsets[row + 1] {
                let column = sparse.columns[entry] as usize;
                let coefficient = self.literal(sparse.values[entry])?;
                for outer in 0..trailing {
                    let (target, source) = if dot {
                        (0, row * columns + column)
                    } else if left {
                        (row * trailing + outer, column * trailing + outer)
                    } else if right_vector {
                        (outer, outer * columns + column)
                    } else {
                        (outer * columns + column, outer * sparse_rows + row)
                    };
                    let selected = if let Some(entries) = &sparse_other {
                        self.literal(entries.get(&source).copied().unwrap_or(0.0))?
                    } else {
                        let source = u32::try_from(source)
                            .map_err(|_| invalid("sparse operand index overflow"))?;
                        self.select(
                            other_node.ok_or_else(|| invalid("missing sparse operand node"))?,
                            &other_shape,
                            vec![source],
                            Vec::new(),
                        )?
                    };
                    let term =
                        self.push(3, vec![coefficient, selected], Vec::new(), None, None, None)?;
                    sums[target] = Some(match sums[target] {
                        Some(sum) => self.push(1, vec![sum, term], Vec::new(), None, None, None)?,
                        None => term,
                    });
                }
            }
        }
        let mut rows = Vec::with_capacity(output_width);
        for sum in sums {
            let mut node = match sum {
                Some(node) => node,
                None => self.literal(0.0)?,
            };
            if output_shape.is_empty() {
                return Ok(node);
            }
            node = self.push(
                19,
                vec![node],
                vec![1],
                None,
                None,
                Some(StaticMapping::Reshape {
                    source_shape: Vec::new(),
                    target_shape: vec![1],
                }),
            )?;
            rows.push(node);
        }
        let flat_shape =
            vec![u32::try_from(output_width).map_err(|_| invalid("sparse result width overflow"))?];
        let shapes = vec![vec![1]; rows.len()];
        let flat = self.push(
            19,
            rows,
            flat_shape.clone(),
            None,
            None,
            Some(StaticMapping::Concatenate {
                axis: 0,
                input_shapes: shapes,
            }),
        )?;
        if output_shape == flat_shape {
            return Ok(flat);
        }
        self.push(
            19,
            vec![flat],
            output_shape.to_vec(),
            None,
            None,
            Some(StaticMapping::Reshape {
                source_shape: flat_shape,
                target_shape: output_shape.to_vec(),
            }),
        )
    }
}
pub(crate) fn rebase_ordinary_references(dag: &mut TypedDag, base: usize) -> PyResult<()> {
    let base = u32::try_from(base).map_err(|_| invalid("program count exceeds u32"))?;
    for (operation, reference) in dag.operations.iter().zip(&mut dag.function_references) {
        if matches!(operation, coker_compiler::typed_dag::OperationTag::Evaluate) {
            *reference = reference
                .checked_add(base)
                .ok_or_else(|| invalid("program reference exceeds u32"))?;
        }
    }
    Ok(())
}

/// Detach precisely the ordinary closure needed by an independently reusable QP.
pub(crate) fn isolate_qp_callees(
    program: &mut PrivateQpProgram,
    ordinary: &[ImportedDag],
) -> PyResult<(Vec<TypedDag>, Vec<u32>)> {
    let mut targets = Vec::<u32>::new();
    let mut ids = HashMap::<u32, u32>::new();
    let mut callees = Vec::new();
    let mut scan = 0;
    let discover =
        |dag: &TypedDag, targets: &mut Vec<u32>, ids: &mut HashMap<u32, u32>| -> PyResult<()> {
            for (operation, &target) in dag.operations.iter().zip(&dag.function_references) {
                if !matches!(operation, coker_compiler::typed_dag::OperationTag::Evaluate) {
                    continue;
                }
                if target as usize >= ordinary.len() {
                    return Err(unsupported(
                        "nested private QPs inside QP source expressions are unsupported",
                    ));
                }
                if let std::collections::hash_map::Entry::Vacant(entry) = ids.entry(target) {
                    let id = u32::try_from(targets.len())
                        .map_err(|_| invalid("program count overflow"))?;
                    entry.insert(id);
                    targets.push(target);
                }
            }
            Ok(())
        };
    discover(&program.dag, &mut targets, &mut ids)?;
    while scan < targets.len() {
        let dag = ordinary[targets[scan] as usize].dag.clone();
        discover(&dag, &mut targets, &mut ids)?;
        callees.push(dag);
        scan += 1;
    }
    for dag in std::iter::once(&mut program.dag).chain(callees.iter_mut()) {
        for (operation, target) in dag.operations.iter().zip(&mut dag.function_references) {
            if matches!(operation, coker_compiler::typed_dag::OperationTag::Evaluate) {
                *target = ids[&*target];
            }
        }
    }
    Ok((callees, targets))
}
