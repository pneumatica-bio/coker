//! Serialization of completed canonical layer programs.

use super::*;

impl LayerBuilder<'_> {
    pub(super) fn emit_evaluate(
        &mut self,
        node: u32,
        args: &[u32],
    ) -> Result<Vec<Poly>, CompileError> {
        let callee = *self
            .dag
            .function_references
            .get(node as usize)
            .ok_or_else(|| contextual(node, "missing callee reference"))?;
        if callee == u32::MAX {
            return Err(contextual(node, "Evaluate requires callee reference"));
        }
        let callee = usize::try_from(callee).map_err(|_| contextual(node, "invalid callee"))?;
        if callee >= self.function_count {
            return Err(contextual(node, "callee is outside emitted module"));
        }
        if args.len() != self.function_io[callee].0.len() {
            return Err(contextual(
                node,
                "Evaluate input count does not match callee",
            ));
        }
        let mut input_bindings = Vec::with_capacity(args.len());
        for (index, &arg) in args.iter().enumerate() {
            let expected = self.function_io[callee].0[index];
            if self.dag.operations[arg as usize] == OperationTag::Value
                && self.dag.constant_references[arg as usize] != u32::MAX
            {
                let value = Self::constant_values(self.dag, arg)?;
                if value.len() != expected {
                    return Err(contextual(node, "Evaluate constant width mismatch"));
                }
                let start = u32::try_from(self.constants.len())
                    .map_err(|_| invalid("constants", "constant pool overflow"))?;
                self.constants.extend(value.iter().map(|&x| x as f32));
                input_bindings.push(EvaluateInputBinding::Constant { start });
                continue;
            }
            let poly = self.eval(arg)?;
            if poly.len() != expected {
                return Err(contextual(node, "Evaluate input width mismatch"));
            }
            let offset = if let Some(offset) = self.materialized[arg as usize] {
                offset
            } else if self.input_offsets[arg as usize] != u32::MAX {
                self.input_offsets[arg as usize]
            } else {
                self.materialize(arg, poly)?
            };
            if offset == u32::MAX {
                return Err(contextual(node, "Evaluate input was not materialized"));
            }
            input_bindings.push(EvaluateInputBinding::Workspace { offset });
        }
        let output_widths = &self.function_io[callee].1;
        let output_width = output_widths
            .iter()
            .try_fold(0usize, |total, &width| total.checked_add(width))
            .ok_or_else(|| invalid("workspace", "Evaluate output width overflow"))?;
        if output_width == 0 || self.width(node)? != output_width {
            return Err(contextual(node, "Evaluate output width mismatch"));
        }
        let output =
            u32::try_from(self.cursor).map_err(|_| invalid("workspace", "offset overflow"))?;
        self.cursor = self
            .cursor
            .checked_add(output_width)
            .ok_or_else(|| invalid("workspace", "slot overflow"))?;
        let mut output_bindings = Vec::with_capacity(output_widths.len());
        let mut destination = output;
        for &width in output_widths {
            output_bindings.push(EvaluateOutputBinding {
                destination_offset: destination,
            });
            destination = destination
                .checked_add(
                    u32::try_from(width)
                        .map_err(|_| invalid("workspace", "Evaluate output width exceeds u32"))?,
                )
                .ok_or_else(|| invalid("workspace", "Evaluate output offset overflow"))?;
        }
        self.layers.push(Layer::Evaluate(EvaluateLayer {
            callee_function_id: u16::try_from(callee)
                .map_err(|_| invalid("function_reference", "callee exceeds u16"))?,
            input_bindings,
            output_bindings,
        }));
        self.materialized[node as usize] = Some(output);
        Ok((0..output_width)
            .map(|i| vec![(vec![self.value(node, i)], 1.0)])
            .collect())
    }

    fn constant_values(dag: &TypedDag, node: u32) -> Result<&[f64], CompileError> {
        let reference = dag.constant_references[node as usize];
        if reference == u32::MAX {
            return Err(contextual(node, "Value without literal"));
        }
        let start = dag.constant_starts[reference as usize] as usize;
        let len = dag.constant_lengths[reference as usize] as usize;
        dag.constant_scalars
            .get(start..start + len)
            .ok_or_else(|| contextual(node, "invalid constant range"))
    }
    pub(super) fn emit_case(&mut self, node: u32, args: &[u32]) -> Result<Vec<Poly>, CompileError> {
        if args.len() != 3 {
            return Err(contextual(node, "Case arity"));
        }
        let comparison = args[0] as usize;
        let comparison_op = match self.dag.operations.get(comparison).copied() {
            Some(OperationTag::Equal) => CaseOp::Equal,
            Some(OperationTag::LessThan) => CaseOp::LessThan,
            Some(OperationTag::LessEqual) => CaseOp::LessEqual,
            _ => return Err(contextual(node, "Case condition is not a comparison")),
        };
        let cmp_args = operands(self.dag, comparison)?;
        if cmp_args.len() != 2 {
            return Err(contextual(node, "comparison arity"));
        }
        let width = self.width(node)?;
        let mut values = Vec::with_capacity(4);
        for &operand in &[cmp_args[0], cmp_args[1], args[1], args[2]] {
            values.push(self.case_references(operand, width)?);
        }
        let mut first = u32::MAX;
        let mut last = 0;
        for refs in &values {
            for &reference in refs {
                if reference != u32::MAX {
                    first = first.min(reference);
                    last = last.max(reference);
                }
            }
        }
        let input_length = if first == u32::MAX {
            0
        } else {
            last.checked_sub(first)
                .and_then(|span| span.checked_add(1))
                .ok_or_else(|| invalid("workspace", "case input span overflow"))?
        };
        let output =
            u32::try_from(self.cursor).map_err(|_| invalid("workspace", "offset overflow"))?;
        let relative = |reference: u32| -> Result<u16, CompileError> {
            if reference == u32::MAX {
                return Ok(H);
            }
            u16::try_from(
                reference
                    .checked_sub(first)
                    .ok_or_else(|| invalid("workspace", "case input span"))?,
            )
            .map_err(|_| invalid("workspace", "case index exceeds u16"))
        };
        let rows = (0..width)
            .map(|i| {
                Ok(CaseRow {
                    comparison: comparison_op,
                    left: relative(values[0][i % values[0].len()])?,
                    right: relative(values[1][i % values[1].len()])?,
                    then_value: relative(values[2][i % values[2].len()])?,
                    else_value: relative(values[3][i % values[3].len()])?,
                })
            })
            .collect::<Result<Vec<_>, CompileError>>()?;
        let layer = CaseLayer {
            in_offset: if first == u32::MAX { 0 } else { first },
            out_offset: output,
            in_length: u16::try_from(input_length)
                .map_err(|_| invalid("workspace", "case input exceeds u16"))?,
            out_length: u16::try_from(width)
                .map_err(|_| invalid("workspace", "case output exceeds u16"))?,
            rows,
        };
        self.push_case(layer);
        self.cursor = self
            .cursor
            .checked_add(width)
            .ok_or_else(|| invalid("workspace", "slot overflow"))?;
        self.materialized[node as usize] = Some(output);
        Ok((0..width)
            .map(|i| vec![(vec![self.value(node, i)], 1.0)])
            .collect())
    }
    /// Combines adjacent Case layers only when they use the same input frame
    /// and contiguous output rows.  A merged layer still evaluates each row
    /// in its original order and retains each row's own branch references.
    fn push_case(&mut self, mut layer: CaseLayer) {
        let can_merge = match self.layers.last() {
            Some(Layer::Case(previous)) => {
                previous.in_offset == layer.in_offset
                    && previous.in_length == layer.in_length
                    && previous
                        .out_offset
                        .checked_add(u32::from(previous.out_length))
                        == Some(layer.out_offset)
                    && u32::from(previous.out_length)
                        .checked_add(u32::from(layer.out_length))
                        .is_some_and(|length| u16::try_from(length).is_ok())
            }
            _ => false,
        };
        if !can_merge {
            self.layers.push(Layer::Case(layer));
            return;
        }
        let Some(Layer::Case(previous)) = self.layers.last_mut() else {
            unreachable!("merge precondition checked above");
        };
        previous.rows.append(&mut layer.rows);
        previous.out_length = previous
            .out_length
            .checked_add(layer.out_length)
            .expect("checked case output length");
    }

    fn case_references(&mut self, node: u32, width: usize) -> Result<Vec<u32>, CompileError> {
        let poly = self.eval(node)?;
        let mut refs = Vec::with_capacity(width);
        for i in 0..width {
            let value = &poly[i % poly.len()];
            let reference = if value.len() == 1 && value[0].0.len() == 1 && value[0].1 == 1.0 {
                self.resolve_value(value[0].0[0])?
            } else {
                let offset = if let Some(offset) = self.materialized[node as usize] {
                    offset
                } else {
                    self.materialize(node, poly.clone())?
                };
                offset + (i % poly.len()) as u32
            };
            refs.push(reference);
        }
        Ok(refs)
    }
}

/// Lowers ordinary DAGs into one composed module while reserving callable
/// executable IDs for already-assembled programs.
///
/// The appended I/O entries are used only to validate `Evaluate` bindings;
/// their program bodies are added by the caller after emission.
pub(crate) fn emit_canonical_module_with_appended_io(
    dags: &[TypedDag],
    appended_io: &[(Vec<usize>, Vec<usize>)],
) -> Result<BytecodeModule, CompileError> {
    if dags.is_empty() {
        return Err(invalid("dags", "expected at least one function"));
    }
    let count = dags
        .len()
        .checked_add(appended_io.len())
        .ok_or_else(|| invalid("dags", "function count overflow"))?;
    let mut io: Vec<(Vec<usize>, Vec<usize>)> = dags
        .iter()
        .map(|dag| {
            let inputs = dag
                .inputs
                .iter()
                .map(|input| flat_width(dag, input.node))
                .collect::<Result<_, _>>()?;
            let outputs = dag
                .outputs
                .iter()
                .map(|output| flat_width(dag, output.node))
                .collect::<Result<_, _>>()?;
            Ok((inputs, outputs))
        })
        .collect::<Result<_, CompileError>>()?;
    io.extend(appended_io.iter().cloned());
    let mut constants = Vec::new();
    let mut executables = Vec::with_capacity(count);
    let mut workspace_bytes = 0usize;
    for dag in dags {
        let mut state = LayerBuilder::new(dag, count, &io, &mut constants)?;
        state.plan_materializations()?;
        state.batch_contiguous_bilinear_runs()?;
        let outputs = dag
            .outputs
            .iter()
            .map(|output| {
                let offset = state.materialized[output.node as usize]
                    .or_else(|| {
                        let offset = state.input_offsets[output.node as usize];
                        (offset != u32::MAX).then_some(offset)
                    })
                    .ok_or_else(|| contextual(output.node, "output was not materialized"))?;
                Ok(OutputSpec {
                    workspace_offset: offset,
                    length: u16::try_from(state.width(output.node)?)
                        .map_err(|_| invalid("output", "length exceeds u16"))?,
                })
            })
            .collect::<Result<Vec<_>, CompileError>>()?;
        workspace_bytes = workspace_bytes
            .checked_add(
                state
                    .cursor
                    .checked_mul(core::mem::size_of::<f32>())
                    .ok_or_else(|| invalid("workspace", "byte length overflow"))?,
            )
            .ok_or_else(|| invalid("workspace", "byte length overflow"))?;
        if std::env::var_os("COKER_FUSION_PROFILE").is_some() {
            eprintln!(
                "bilinear_barriers input_frame={} output_noncontiguous={} dependency_overlap={} csr_limit={} other={}",
                state.merge_barriers[0],
                state.merge_barriers[1],
                state.merge_barriers[2],
                state.merge_barriers[3],
                state.merge_barriers[4],
            );
        }
        executables.push(Executable::Program(Program::new(
            u32::try_from(state.cursor).map_err(|_| invalid("workspace", "slot count overflow"))?,
            state.inputs,
            outputs,
            state.layers,
        )));
    }
    let module = BytecodeModule::from_executables_with_constants(
        WorkspaceRequirements {
            byte_len: u32::try_from(workspace_bytes)
                .map_err(|_| invalid("workspace", "byte length exceeds u32"))?,
            alignment: core::mem::align_of::<f32>() as u16,
        },
        constants,
        executables,
    );
    if appended_io.is_empty() {
        module.validate_semantics()?;
    }
    Ok(module)
}

/// Lowers ordinary DAGs into one composed module.
///
/// DAG zero is the public entry executable; all later DAGs retain their
/// source-order IDs and are callable only through `EvaluateLayer`.
pub fn emit_canonical_module(dags: &[TypedDag]) -> Result<BytecodeModule, CompileError> {
    emit_canonical_module_with_appended_io(dags, &[])
}
