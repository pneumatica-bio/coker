//! Python source protocol, callable specialization and module ownership import.
use super::*;

pub(super) struct Protocol<'py> {
    pub(super) function: Bound<'py, PyAny>,
    pub(super) bound_callable: Bound<'py, PyAny>,
    pub(super) tracer: Bound<'py, PyAny>,
    pub(super) symbol: Bound<'py, PyAny>,
    pub(super) dimension: Bound<'py, PyAny>,
    pub(super) function_space: Bound<'py, PyAny>,
    pub(super) bundle: Bound<'py, PyAny>,
    pub(super) op: Bound<'py, PyAny>,
    pub(super) reshape: Bound<'py, PyAny>,
    pub(super) concatenate: Bound<'py, PyAny>,
    pub(super) select: Bound<'py, PyAny>,
    pub(super) qp_call: Bound<'py, PyAny>,
    pub(super) qp_module: Bound<'py, PyAny>,
    pub(super) mathematical: Bound<'py, PyAny>,
}
impl<'py> Protocol<'py> {
    pub(super) fn new(py: Python<'py>) -> PyResult<Self> {
        let functions = py.import("coker.algebra.function")?;
        let graph = py.import("coker.algebra.graph")?;
        let dimensions = py.import("coker.algebra.dimensions")?;
        let ops = py.import("coker.algebra.ops")?;
        let module = py.import("coker_backend.module")?;
        Ok(Self {
            function: functions.getattr("Function")?,
            bound_callable: functions.getattr("BoundCallable")?,
            tracer: graph.getattr("Tracer")?,
            symbol: graph.getattr("FunctionSymbol")?,
            dimension: dimensions.getattr("Dimension")?,
            function_space: dimensions.getattr("FunctionSpace")?,
            bundle: dimensions.getattr("ResultBundleDimension")?,
            op: ops.getattr("OP")?,
            reshape: ops.getattr("ReshapeOP")?,
            concatenate: ops.getattr("ConcatenateOP")?,
            select: ops.getattr("SelectOP")?,
            qp_call: module.getattr("QpModuleCallOp")?,
            qp_module: module.getattr("CokerModule")?,
            mathematical: py
                .import("coker.toolkits.codesign")?
                .getattr("MathematicalProgram")?,
        })
    }
    pub(super) fn shape(&self, dim: &Bound<'py, PyAny>) -> PyResult<Vec<u32>> {
        if !dim.is_instance(&self.dimension)? {
            return Err(unsupported(
                "compiler cannot import a non-numeric dimension",
            ));
        }
        let shape = dim.getattr("dim")?;
        let shape = if shape.is_none() {
            Vec::new()
        } else {
            shape.extract::<Vec<u32>>()?
        };
        width(&shape)?;
        Ok(shape)
    }
    pub(super) fn result_shape(&self, dim: &Bound<'py, PyAny>) -> PyResult<Vec<u32>> {
        if dim.is_instance(&self.bundle)? {
            let mut total = 0usize;
            for output in values(&dim.getattr("outputs")?)? {
                if output.is_none() {
                    continue;
                }
                total = total
                    .checked_add(width(&self.shape(&output)?)?)
                    .ok_or_else(|| invalid("bundle width overflow"))?;
            }
            Ok(vec![
                u32::try_from(total).map_err(|_| invalid("bundle width exceeds u32"))?
            ])
        } else {
            self.shape(dim)
        }
    }
}
// Numeric captures become hidden inputs; only static callable structure belongs
// in the specialization key, never caller node IDs or captured numeric values.
#[derive(Clone)]
pub(super) enum CallArgument<'py> {
    Absent,
    Numeric { node: u32, shape: Vec<u32> },
    Callable(CallableBinding<'py>),
}
#[derive(Clone)]
pub(super) struct CallableBinding<'py> {
    pub(super) target: Bound<'py, PyAny>,
    pub(super) captures: Vec<(usize, CallArgument<'py>)>,
}
#[derive(PartialEq, Eq, Hash)]
enum ArgumentKey {
    Absent,
    Numeric(Vec<u32>),
    Callable(CallableKey),
}
#[derive(PartialEq, Eq, Hash)]
struct CallableKey {
    target: usize,
    captures: Vec<(usize, ArgumentKey)>,
}
impl CallableBinding<'_> {
    fn key(&self) -> CallableKey {
        CallableKey {
            target: self.target.as_ptr() as usize,
            captures: self
                .captures
                .iter()
                .map(|(position, argument)| {
                    let key = match argument {
                        CallArgument::Absent => ArgumentKey::Absent,
                        CallArgument::Numeric { shape, .. } => ArgumentKey::Numeric(shape.clone()),
                        CallArgument::Callable(binding) => ArgumentKey::Callable(binding.key()),
                    };
                    (*position, key)
                })
                .collect(),
        }
    }
    fn numeric_captures(&self, operands: &mut Vec<u32>) {
        for (_, argument) in &self.captures {
            match argument {
                CallArgument::Absent => {}
                CallArgument::Numeric { node, .. } => operands.push(*node),
                CallArgument::Callable(binding) => binding.numeric_captures(operands),
            }
        }
    }
}
#[derive(PartialEq, Eq, Hash)]
struct SpecializationKey {
    function: usize,
    bindings: Vec<(usize, CallableKey)>,
}
pub(super) struct Importer<'py> {
    pub(super) py: Python<'py>,
    pub(super) protocol: Protocol<'py>,
    pub(super) bound: Bound<'py, PyDict>,
    ids: HashMap<SpecializationKey, usize>,
    building: HashSet<usize>,
    pub(super) dags: Vec<Option<ImportedDag>>,
    qp_ids: Bound<'py, PyDict>,
    pub(super) private: Vec<PrivateQpProgram>,
    pub(super) pending: Vec<(usize, u32, usize)>,
    pub(super) info: ImportInfo,
}
impl<'py> Importer<'py> {
    pub(super) fn new(py: Python<'py>, protocol: Protocol<'py>, bound: Bound<'py, PyDict>) -> Self {
        Self {
            py,
            protocol,
            bound,
            ids: HashMap::new(),
            building: HashSet::new(),
            dags: Vec::new(),
            qp_ids: PyDict::new(py),
            private: Vec::new(),
            pending: Vec::new(),
            info: ImportInfo::default(),
        }
    }

    pub(super) fn build(
        &mut self,
        function: &Bound<'py, PyAny>,
        labels: Option<&[String]>,
        mut bindings: HashMap<usize, CallableBinding<'py>>,
        mut graph: FunctionGraph<'py>,
    ) -> PyResult<usize> {
        let identity = function.as_ptr() as usize;
        if self.building.contains(&identity) {
            return Err(invalid("recursive ordinary calls are unsupported"));
        }
        let key = SpecializationKey {
            function: identity,
            bindings: graph
                .input_indices
                .iter()
                .filter_map(|&index| {
                    usize::try_from(index).ok().and_then(|index| {
                        bindings.get(&index).map(|binding| (index, binding.key()))
                    })
                })
                .collect(),
        };
        if let Some(&id) = self.ids.get(&key) {
            return Ok(id);
        }
        let id = self.dags.len();
        self.ids.insert(key, id);
        self.building.insert(identity);
        self.dags.push(None);
        let outputs = values(&function.getattr("output")?)?;
        if let Some(labels) = labels {
            if labels.len() != outputs.len() {
                return Err(invalid("output_labels must match declared output count"));
            }
        }
        // Preserve all declared numeric inputs, including unused QP role inputs.
        for position in 0..graph.input_indices.len() {
            let index = graph.input_indices[position];
            if index >= 0 && !graph.function_inputs.contains(&(index as usize)) {
                if width(&self.protocol.shape(&graph.dims[index as usize])?)? == 0 {
                    continue;
                }
                let node = graph.lower(index as usize, self, id)?;
                graph
                    .builder
                    .push_input(graph.input_names[position].clone(), node);
            }
        }
        // Match the caller's deterministic capture operand order. Repeated
        // compatible bindings share this DAG while supplying their own values.
        for position in 0..graph.input_indices.len() {
            let index = graph.input_indices[position];
            if let Ok(index) = usize::try_from(index) {
                if let Some(mut binding) = bindings.remove(&index) {
                    graph.lift_binding(&mut binding)?;
                    graph.bindings.insert(index, binding);
                }
            }
        }
        for (position, output) in outputs.iter().enumerate() {
            if output.is_none() {
                continue;
            }
            if !output.is_instance(&self.protocol.tracer)? {
                return Err(unsupported(
                    "ordinary function outputs must be numeric Coker Tracers or absent",
                ));
            }
            let source = graph.index(output, &self.protocol)?;
            if width(&self.protocol.shape(&graph.dims[source])?)? == 0 {
                continue;
            }
            let node = graph.lower(source, self, id)?;
            graph.builder.push_output(
                labels.map_or_else(|| position.to_string(), |labels| labels[position].clone()),
                node,
            );
        }
        let dag = graph.builder.finish_tape().map_err(artifact_error)?;
        let info = ImportInfo {
            stats: graph.stats,
            source_nodes: graph.source_map.len(),
            dag_nodes: dag.operations.len(),
            ordinary_programs: 1,
            private_programs: 0,
        };
        self.info.merge(&info);
        self.dags[id] = Some(ImportedDag {
            dag,
            source_map: graph.source_map,
            info,
        });
        self.building.remove(&identity);
        Ok(id)
    }
    pub(super) fn register_qp(
        &mut self,
        metadata: &Bound<'py, PyAny>,
        output_count: Option<usize>,
    ) -> PyResult<usize> {
        // A public mathematical program omits private parameter captures;
        // its underlying module can still expose the complete output layout.
        let identity =
            (metadata.getattr("identity")?, output_count).into_pyobject(metadata.py())?;
        if let Some(id) = self.qp_ids.get_item(&identity)? {
            return id.extract();
        }
        let program_object = metadata.getattr("program")?;
        let program = program_object.extract::<PyRef<'_, PyMathematicalProgram>>()?;
        let mut owned = program.program.clone();
        if let Some(count) = output_count {
            if count > owned.direct_output_nodes.len() {
                return Err(invalid("public QP output count exceeds module outputs"));
            }
            owned.direct_output_nodes.truncate(count);
        }
        let base = self.dags.len();
        for callee in &program.ordinary_callees {
            let mut dag = callee.clone();
            rebase_ordinary_references(&mut dag, base)?;
            self.dags.push(Some(ImportedDag {
                dag,
                source_map: HashMap::new(),
                info: ImportInfo::default(),
            }));
        }
        rebase_ordinary_references(&mut owned.dag, base)?;
        if let Some(info) = &program.import_info {
            self.info.merge(info);
        }
        let id = self.private.len();
        self.private.push(owned);
        self.qp_ids.set_item(&identity, id)?;
        Ok(id)
    }
    pub(super) fn private_reference(
        &mut self,
        target: &Bound<'py, PyAny>,
    ) -> PyResult<Option<u32>> {
        let (target, output_count) = if target.is_instance(&self.protocol.mathematical)? {
            (
                target.getattr("_optimisation_module")?,
                Some(target.getattr("result_shape")?.len()?),
            )
        } else {
            (target.clone(), None)
        };
        if target.is_instance(&self.protocol.qp_module)? {
            let id = self.register_qp(&target.getattr("_qp_metadata")?, output_count)?;
            return Ok(Some(
                u32::try_from(id).map_err(|_| invalid("private program count overflow"))?,
            ));
        }
        Ok(None)
    }
}

impl<'py> FunctionGraph<'py> {
    pub(super) fn lift_binding(&mut self, binding: &mut CallableBinding<'py>) -> PyResult<()> {
        for (_, argument) in &mut binding.captures {
            match argument {
                CallArgument::Absent => {}
                CallArgument::Numeric { node, shape } => {
                    *node = self.push(0, Vec::new(), shape.clone(), None, None, None)?;
                    self.builder.push_input(format!("$capture:{node}"), *node);
                }
                CallArgument::Callable(captured) => {
                    self.lift_binding(captured)?;
                }
            }
        }
        Ok(())
    }
    pub(super) fn argument(
        &mut self,
        value: Bound<'py, PyAny>,
        importer: &mut Importer<'py>,
        id: usize,
        seen: &mut HashSet<(bool, usize)>,
    ) -> PyResult<CallArgument<'py>> {
        if value.is_none() {
            return Ok(CallArgument::Absent);
        }
        if value.is_instance(&importer.protocol.tracer)? {
            let index = self.index(&value, &importer.protocol)?;
            if !self.dims[index].is_instance(&importer.protocol.function_space)? {
                let shape = importer.protocol.shape(&self.dims[index])?;
                return Ok(CallArgument::Numeric {
                    node: self.lower(index, importer, id)?,
                    shape,
                });
            }
        }
        Ok(CallArgument::Callable(
            self.resolve(value, importer, id, seen)?,
        ))
    }
    pub(super) fn resolve(
        &mut self,
        value: Bound<'py, PyAny>,
        importer: &mut Importer<'py>,
        id: usize,
        seen: &mut HashSet<(bool, usize)>,
    ) -> PyResult<CallableBinding<'py>> {
        let tracer = value.is_instance(&importer.protocol.tracer)?;
        let identity = if tracer {
            self.index(&value, &importer.protocol)?
        } else {
            value.as_ptr() as usize
        };
        if !seen.insert((tracer, identity)) {
            return Err(invalid(
                "recursive FUNCTION/BIND capture chain is unsupported",
            ));
        }
        let result = self.resolve_inner(value, importer, id, seen);
        seen.remove(&(tracer, identity));
        result
    }
    fn resolve_inner(
        &mut self,
        value: Bound<'py, PyAny>,
        importer: &mut Importer<'py>,
        id: usize,
        seen: &mut HashSet<(bool, usize)>,
    ) -> PyResult<CallableBinding<'py>> {
        if value.is_instance(&importer.protocol.symbol)? {
            return self.resolve(value.getattr("target")?, importer, id, seen);
        }
        if value.is_instance(&importer.protocol.function)?
            || value.is_instance(&importer.protocol.qp_module)?
            || value.is_instance(&importer.protocol.mathematical)?
        {
            return Ok(CallableBinding {
                target: value,
                captures: Vec::new(),
            });
        }
        if value.is_instance(&importer.protocol.bound_callable)? {
            let position = value.getattr("public_space")?.getattr("arguments")?.len()?;
            let captures = values(&value.getattr("bound_arguments")?)?;
            let mut binding = self.resolve(value.getattr("target")?, importer, id, seen)?;
            // Direct BoundCallable values have the same outer-to-inner BIND
            // insertion order as their emitted symbolic representation.
            let mut bound = Vec::with_capacity(captures.len() + binding.captures.len());
            for capture in captures.into_iter().rev() {
                bound.push((position, self.argument(capture, importer, id, seen)?));
            }
            bound.append(&mut binding.captures);
            binding.captures = bound;
            return Ok(binding);
        }
        let index = self.index(&value, &importer.protocol)?;
        if self.function_inputs.contains(&index) {
            if let Some(binding) = self.bindings.get(&index) {
                return Ok(binding.clone());
            }
            // Explicit Python bindings are the root ABI only. Nested functions
            // must receive their own statically propagated caller bindings.
            if id == 0 {
                let position = self
                    .input_indices
                    .iter()
                    .position(|&input| input == index as i64)
                    .ok_or_else(|| invalid("function input has no declaration"))?;
                let bound = match importer.bound.get_item(index)? {
                    Some(bound) => Some(bound),
                    None => importer.bound.get_item(&self.input_names[position])?,
                };
                if let Some(bound) = bound {
                    return self.resolve(bound, importer, id, seen);
                }
            }
            return Err(invalid(
                "function input was evaluated without a bound Function",
            ));
        }
        let raw = self.nodes.get_item(index)?;
        let tuple = raw
            .cast::<PyTuple>()
            .map_err(|_| unsupported("callee source is not FUNCTION or BIND"))?;
        let operation = tuple.get_item(0)?;
        if !operation.is_instance(&importer.protocol.op)? {
            return Err(unsupported("callee source is not FUNCTION or BIND"));
        }
        match operation.getattr("name")?.extract::<String>()?.as_str() {
            "FUNCTION" if tuple.len() == 2 => self.resolve(tuple.get_item(1)?, importer, id, seen),
            "BIND" if tuple.len() == 4 => {
                let position = tuple.get_item(3)?;
                if !position.is_exact_instance_of::<pyo3::types::PyInt>() {
                    return Err(invalid("BIND position must be an integer"));
                }
                let position = position.extract::<usize>()?;
                let capture = self.argument(tuple.get_item(2)?, importer, id, seen)?;
                let mut binding = self.resolve(tuple.get_item(1)?, importer, id, seen)?;
                binding.captures.insert(0, (position, capture));
                Ok(binding)
            }
            _ => Err(unsupported("callee source is not a valid FUNCTION or BIND")),
        }
    }
    pub(super) fn ordinary_call(
        &mut self,
        target: &Bound<'py, PyAny>,
        arguments: Vec<CallArgument<'py>>,
        importer: &mut Importer<'py>,
    ) -> PyResult<(u32, Vec<u32>)> {
        if !target.is_instance(&importer.protocol.function)? {
            return Err(unsupported("native graph import requires a Coker Function"));
        }
        let target_graph = FunctionGraph::new(target, &importer.protocol)?;
        if arguments.len() != target_graph.input_indices.len() {
            return Err(invalid(
                "ordinary call argument count does not match target",
            ));
        }
        let mut operands = Vec::new();
        let mut bindings = HashMap::new();
        for (argument, &index) in arguments.into_iter().zip(&target_graph.input_indices) {
            let Ok(index) = usize::try_from(index) else {
                continue;
            };
            if target_graph.function_inputs.contains(&index) {
                let CallArgument::Callable(binding) = argument else {
                    return Err(invalid("function input requires a static callable binding"));
                };
                bindings.insert(index, binding);
            } else {
                let CallArgument::Numeric { node, shape } = argument else {
                    return Err(invalid("numeric input requires a numeric call operand"));
                };
                if shape != importer.protocol.shape(&target_graph.dims[index])? {
                    return Err(invalid(
                        "ordinary call numeric input shape does not match target",
                    ));
                }
                operands.push(node);
            }
        }
        for &index in &target_graph.input_indices {
            if let Ok(index) = usize::try_from(index) {
                if let Some(binding) = bindings.get(&index) {
                    binding.numeric_captures(&mut operands);
                }
            }
        }
        let reference = importer.build(target, None, bindings, target_graph)?;
        Ok((
            u32::try_from(reference).map_err(|_| invalid("ordinary program count overflow"))?,
            operands,
        ))
    }
}

pub(crate) fn import<'py>(
    py: Python<'py>,
    function: &Bound<'py, PyAny>,
    output_labels: Option<Vec<String>>,
    bound_functions: Option<&Bound<'py, PyDict>>,
) -> PyResult<ImportedModule> {
    let mut importer = Importer::new(
        py,
        Protocol::new(py)?,
        bound_functions.cloned().unwrap_or_else(|| PyDict::new(py)),
    );
    if !function.is_instance(&importer.protocol.function)? {
        return Err(unsupported("native graph import requires a Coker Function"));
    }
    let graph = FunctionGraph::new(function, &importer.protocol)?;
    importer.build(function, output_labels.as_deref(), HashMap::new(), graph)?;
    let ordinary_count = importer.dags.len();
    for (program, node, private) in importer.pending {
        let target = u32::try_from(
            ordinary_count
                .checked_add(private)
                .ok_or_else(|| invalid("program count overflow"))?,
        )
        .map_err(|_| invalid("program count exceeds u32"))?;
        importer.dags[program]
            .as_mut()
            .ok_or_else(|| invalid("ordinary import did not finish"))?
            .dag
            .function_references[node as usize] = target;
    }
    let mut dags = importer
        .dags
        .into_iter()
        .map(|dag| dag.ok_or_else(|| invalid("ordinary import did not finish")))
        .collect::<PyResult<Vec<_>>>()?;
    importer.info.ordinary_programs = ordinary_count;
    importer.info.private_programs = importer.private.len();
    dags[0].info = importer.info;
    Ok(ImportedModule {
        dags,
        private: importer.private,
    })
}
