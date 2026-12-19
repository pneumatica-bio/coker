//! Owned QP source snapshot and metadata, using the ordinary tape importer.
use super::*;
use coker_bytecode::EmbeddedQpSettings;
use coker_compiler::{
    CanonicalRowProvenance, ConstraintSourceSide, QpBoundSource, QpConstraintSource,
};
use pyo3::types::PyList;

#[derive(Clone)]
pub(crate) struct SourceBinding {
    pub index: u32,
    pub shape: Vec<u32>,
    pub start: usize,
    pub stop: usize,
}
#[derive(Clone)]
pub(crate) struct SourceOutput {
    pub index: u32,
    pub shape: Vec<u32>,
    pub start: usize,
    pub length: usize,
}
#[derive(Clone)]
pub(crate) struct QpSourceInfo {
    pub cost_node: u32,
    pub decision_bindings: Vec<SourceBinding>,
    pub parameter_bindings: Vec<SourceBinding>,
    pub outputs: Vec<SourceOutput>,
    pub rows: Vec<CanonicalRowProvenance>,
    pub constraint_row_offsets: Vec<u32>,
}
impl QpSourceInfo {
    pub fn render<'py>(
        &self,
        py: Python<'py>,
        info: Bound<'py, PyDict>,
    ) -> PyResult<Bound<'py, PyDict>> {
        info.set_item(
            "n",
            self.decision_bindings
                .last()
                .map_or(0, |binding| binding.stop),
        )?;
        info.set_item("m", self.rows.len())?;
        info.set_item("cost_node", self.cost_node)?;
        for (name, bindings) in [
            ("decision_bindings", &self.decision_bindings),
            ("parameter_bindings", &self.parameter_bindings),
        ] {
            let list = PyList::empty(py);
            for binding in bindings {
                let item = PyDict::new(py);
                item.set_item("index", binding.index)?;
                item.set_item("shape", &binding.shape)?;
                item.set_item("start", binding.start)?;
                item.set_item("stop", binding.stop)?;
                list.append(item)?;
            }
            info.set_item(name, list)?;
        }
        let outputs = PyList::empty(py);
        for output in &self.outputs {
            let item = PyDict::new(py);
            item.set_item("index", output.index)?;
            item.set_item("shape", &output.shape)?;
            item.set_item("start", output.start)?;
            item.set_item("length", output.length)?;
            outputs.append(item)?;
        }
        info.set_item("outputs", outputs)?;
        let rows = PyList::empty(py);
        for row in &self.rows {
            let item = PyDict::new(py);
            item.set_item("constraint_index", row.constraint_index)?;
            item.set_item("row", row.row)?;
            item.set_item(
                "side",
                match row.side {
                    ConstraintSourceSide::Equality => "equality",
                    ConstraintSourceSide::Lower => "lower",
                    ConstraintSourceSide::Upper => "upper",
                },
            )?;
            item.set_item("node", row.node)?;
            item.set_item("label", &row.label)?;
            rows.append(item)?;
        }
        info.set_item("canonical_rows", rows)?;
        info.set_item("constraint_row_offsets", &self.constraint_row_offsets)?;
        Ok(info)
    }
}

fn binding<'py>(
    index: usize,
    graph: &FunctionGraph<'py>,
    protocol: &Protocol<'py>,
    start: &mut usize,
) -> PyResult<SourceBinding> {
    let shape = protocol.shape(&graph.dims[index])?;
    let stop = start
        .checked_add(width(&shape)?)
        .ok_or_else(|| invalid("QP input width overflow"))?;
    let result = SourceBinding {
        index: index as u32,
        shape,
        start: *start,
        stop,
    };
    *start = stop;
    Ok(result)
}
fn bound<'py>(
    value: &Bound<'py, PyAny>,
    graph: &mut FunctionGraph<'py>,
    importer: &mut Importer<'py>,
) -> PyResult<QpBoundSource> {
    if value.is_instance(&importer.protocol.tracer)? {
        let index = graph.index(value, &importer.protocol)?;
        Ok(QpBoundSource::Node(graph.lower(index, importer, 0)?))
    } else {
        Ok(QpBoundSource::Literal(constants::read_bound(
            importer.py,
            value,
            &mut graph.stats,
        )?))
    }
}

pub(crate) fn import<'py>(
    py: Python<'py>,
    cost: &Bound<'py, PyAny>,
    constraints: &Bound<'py, PyAny>,
    parameters: &Bound<'py, PyAny>,
    outputs: &Bound<'py, PyAny>,
    settings: EmbeddedQpSettings,
) -> PyResult<PyMathematicalProgram> {
    let protocol = Protocol::new(py)?;
    if !cost.is_instance(&protocol.tracer)? {
        return Err(invalid("QP cost must be a numeric Coker Tracer"));
    }
    let mut graph = FunctionGraph::from_tape(cost.getattr("tape")?, &protocol)?;
    let cost_source = graph.index(cost, &protocol)?;
    if width(&protocol.shape(&graph.dims[cost_source])?)? != 1 {
        return Err(invalid("QP cost must be scalar"));
    }
    if !graph.function_inputs.is_empty() || graph.input_indices.iter().any(|&index| index < 0) {
        return Err(invalid("QP declared inputs must all be numeric"));
    }
    let mut parameter_sources = Vec::new();
    let mut parameter_set = HashSet::new();
    let mut parameter_bindings = Vec::new();
    let mut offset = 0;
    for parameter in values(parameters)? {
        let index = graph.index(&parameter, &protocol)?;
        if !graph.declared_inputs.contains(&index) {
            return Err(invalid(format!(
                "QP parameter source node {index} is not a declared input"
            )));
        }
        if !parameter_set.insert(index) {
            return Err(invalid(format!(
                "duplicate QP parameter source node {index}"
            )));
        }
        parameter_bindings.push(binding(index, &graph, &protocol, &mut offset)?);
        parameter_sources.push(index);
    }
    let mut decision_sources = Vec::new();
    let mut decision_bindings = Vec::new();
    let mut input_set = HashSet::new();
    offset = 0;
    for &index in &graph.input_indices {
        let index = index as usize;
        if !input_set.insert(index) {
            return Err(invalid("duplicate declared QP input"));
        }
        if !parameter_set.contains(&index) {
            decision_sources.push(index);
            decision_bindings.push(binding(index, &graph, &protocol, &mut offset)?);
        }
    }
    let bounded = py
        .import("coker.toolkits.codesign.optimisation")?
        .getattr("BoundedConstraint")?;
    let mut importer = Importer::new(py, protocol, PyDict::new(py));
    // Slot zero belongs to the QP source tape, not an ordinary callee.
    importer.dags.push(None);
    // Retain the declared tape ABI even for inputs unused by every requested node.
    for position in 0..graph.input_indices.len() {
        let index = graph.input_indices[position] as usize;
        let node = graph.lower(index, &mut importer, 0)?;
        graph
            .builder
            .push_input(graph.input_names[position].clone(), node);
    }
    let cost_node = graph.lower(cost_source, &mut importer, 0)?;
    let mut source_constraints = Vec::new();
    for (position, constraint) in values(constraints)?.iter().enumerate() {
        let parsed = (|| {
            if constraint.is_instance(&bounded)? {
                let residual = graph.index(&constraint.getattr("residual")?, &importer.protocol)?;
                let residual = graph.lower(residual, &mut importer, 0)?;
                let lower = bound(
                    &constraint.getattr("lower_bound")?,
                    &mut graph,
                    &mut importer,
                )?;
                let upper = bound(
                    &constraint.getattr("upper_bound")?,
                    &mut graph,
                    &mut importer,
                )?;
                Ok(QpConstraintSource::Bounded {
                    residual,
                    lower,
                    upper,
                })
            } else {
                let index = graph.index(constraint, &importer.protocol)?;
                let raw = graph.nodes.get_item(index)?;
                let tuple = raw.downcast::<PyTuple>().map_err(|_| {
                    invalid("QP constraint must be a comparison or BoundedConstraint")
                })?;
                if tuple.len() != 3 {
                    return Err(invalid("QP comparison requires two operands"));
                }
                let operation = tuple.get_item(0)?;
                if !operation.is_instance(&importer.protocol.op)? {
                    return Err(invalid("QP constraint must be a comparison"));
                }
                let name = operation.getattr("name")?.extract::<String>()?;
                if !matches!(name.as_str(), "EQUAL" | "LESS_THAN" | "LESS_EQUAL") {
                    return Err(invalid("QP constraint must be a comparison"));
                }
                let lhs = graph.index(&tuple.get_item(1)?, &importer.protocol)?;
                let rhs = graph.index(&tuple.get_item(2)?, &importer.protocol)?;
                Ok(QpConstraintSource::Comparison {
                    lhs: graph.lower(lhs, &mut importer, 0)?,
                    rhs: graph.lower(rhs, &mut importer, 0)?,
                    equality: name == "EQUAL",
                    strict: name == "LESS_THAN",
                })
            }
        })()
        .map_err(|error: PyErr| invalid(format!("QP constraint {position}: {error}")))?;
        source_constraints.push(parsed);
    }
    let mut requested = Vec::new();
    let mut source_outputs = Vec::new();
    offset = 0;
    for output in values(outputs)? {
        let index = graph.index(&output, &importer.protocol)?;
        let shape = importer.protocol.shape(&graph.dims[index])?;
        let length = width(&shape)?;
        source_outputs.push(SourceOutput {
            index: index as u32,
            shape,
            start: offset,
            length,
        });
        offset = offset
            .checked_add(length)
            .ok_or_else(|| invalid("QP output width overflow"))?;
        requested.push(graph.lower(index, &mut importer, 0)?);
    }
    if !importer.private.is_empty() {
        return Err(unsupported(
            "nested private QPs inside QP source expressions are unsupported",
        ));
    }
    let decision_inputs = decision_sources
        .iter()
        .map(|&index| graph.source_map[&(index as u32)])
        .collect();
    let parameter_inputs = parameter_sources
        .iter()
        .map(|&index| graph.source_map[&(index as u32)])
        .collect();
    let mut dag = graph.builder.finish_tape().map_err(artifact_error)?;
    let source_info = ImportInfo {
        stats: graph.stats,
        source_nodes: graph.source_map.len(),
        dag_nodes: dag.operations.len(),
        ordinary_programs: 0,
        private_programs: 1,
    };
    importer.info.merge(&source_info);
    let mut ordinary_callees = importer
        .dags
        .into_iter()
        .skip(1)
        .map(|dag| {
            dag.map(|dag| dag.dag)
                .ok_or_else(|| invalid("QP ordinary callee import did not finish"))
        })
        .collect::<PyResult<Vec<_>>>()?;
    for program in std::iter::once(&mut dag).chain(ordinary_callees.iter_mut()) {
        for (operation, reference) in program
            .operations
            .iter()
            .zip(&mut program.function_references)
        {
            if matches!(operation, coker_compiler::typed_dag::OperationTag::Evaluate) {
                *reference = reference
                    .checked_sub(1)
                    .ok_or_else(|| invalid("recursive QP source call"))?;
            }
        }
    }
    importer.info.ordinary_programs = ordinary_callees.len();
    importer.info.private_programs = 1;
    let canonical = py
        .allow_threads(|| {
            coker_compiler::canonicalise_qp(
                dag,
                decision_inputs,
                parameter_inputs,
                cost_node,
                source_constraints,
            )
        })
        .map_err(artifact_error)?;
    Ok(PyMathematicalProgram {
        program: PrivateQpProgram {
            dag: canonical.dag,
            declaration: canonical.declaration,
            direct_output_nodes: requested,
            settings: Some(settings),
        },
        ordinary_callees,
        composition_callee_targets: None,
        import_info: Some(importer.info),
        source_info: Some(QpSourceInfo {
            cost_node: cost_source as u32,
            decision_bindings,
            parameter_bindings,
            outputs: source_outputs,
            rows: canonical.rows,
            constraint_row_offsets: canonical.constraint_row_offsets,
        }),
    })
}
