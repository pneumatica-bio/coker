use super::extract::{extract_direct_qp_coefficients, DirectQpCoefficients};
use super::support::reachable_nodes;
use super::{invalid, SymbolicModule, SymbolicOutputRole, SymbolicQpDeclaration, SymbolicQpOutput};
use crate::qp::PendingQpDescriptor;
use crate::typed_dag::OperationTag;
use crate::CompileError;
use coker_bytecode::QpCoefficientTarget;
use std::collections::BTreeSet;
/// Coalesces only source/destination runs with one-to-one scalar correspondence.
///
/// A packed descriptor represents a contiguous source slice. Repeated affine
/// terms must remain separate descriptors: grouping them would make the
/// runtime read subsequent source elements instead of rereading the same one.
fn coalesce_packed_descriptors(
    target: QpCoefficientTarget,
    terms: impl IntoIterator<Item = (u32, super::extract::PackedQpSource)>,
) -> Vec<PendingQpDescriptor> {
    let mut descriptors = terms
        .into_iter()
        .map(|(destination, source)| PendingQpDescriptor {
            target,
            source_input: source.source_input,
            source_start: source.source_index,
            destinations: vec![destination],
            scale: source.scale as f32,
            sign: source.sign,
            accumulate: true,
        })
        .collect::<Vec<_>>();
    descriptors.sort_by_key(|descriptor| {
        (
            descriptor.destinations[0],
            descriptor.source_input,
            descriptor.source_start,
            descriptor.scale.to_bits(),
            descriptor.sign,
        )
    });

    if target == QpCoefficientTarget::Q {
        return descriptors;
    }
    let mut coalesced = Vec::with_capacity(descriptors.len());
    for descriptor in descriptors {
        let can_extend = coalesced
            .last()
            .is_some_and(|previous: &PendingQpDescriptor| {
                descriptor.destinations.len() == 1
                    && previous
                        .source_start
                        .saturating_add(previous.destinations.len() as u32)
                        == descriptor.source_start
                    && previous.destinations.last().is_some_and(|&destination| {
                        destination.saturating_add(1) == descriptor.destinations[0]
                    })
                    && previous.source_input == descriptor.source_input
                    && previous.scale.to_bits() == descriptor.scale.to_bits()
                    && previous.sign == descriptor.sign
                    && previous.accumulate == descriptor.accumulate
            });
        if can_extend {
            coalesced
                .last_mut()
                .expect("checked above")
                .destinations
                .push(descriptor.destinations[0]);
        } else {
            coalesced.push(descriptor);
        }
    }
    coalesced
}

impl SymbolicModule {
    /// Rejects graphs whose public cost or constraints exceed the supported
    /// decision-degree limits, reporting the output label and source node.
    pub fn validate_decision_degree(&self) -> Result<(), CompileError> {
        let decision: BTreeSet<u32> = self.decision_inputs.iter().copied().collect();
        let cost_node = self.outputs.iter().find_map(|output| {
            matches!(output.role, SymbolicOutputRole::Cost)
                .then_some((output.label.as_str(), output.node))
        });
        let residuals = self
            .outputs
            .iter()
            .filter_map(|output| {
                if let SymbolicOutputRole::Constraint { .. } = output.role {
                    Some((output.label.as_str(), output.node))
                } else {
                    None
                }
            })
            .collect::<Vec<_>>();
        let reachable = reachable_nodes(
            &self.dag,
            cost_node.map_or(u32::MAX, |(_, node)| node),
            &residuals.iter().map(|&(_, node)| node).collect::<Vec<_>>(),
        )?;
        let mut degree = vec![0u8; self.dag.operations.len()];
        for node in 0..self.dag.operations.len() {
            if !reachable[node] {
                continue;
            }
            let start = self.dag.operand_starts[node] as usize;
            let count = self.dag.operand_counts[node] as usize;
            let operands = &self.dag.operand_indices[start..start + count];
            let d = match self.dag.operations[node] {
                OperationTag::Value => u8::from(decision.contains(&(node as u32))),
                OperationTag::Add
                | OperationTag::Sub
                | OperationTag::Neg
                | OperationTag::Transpose => operands
                    .iter()
                    .map(|&x| degree[x as usize])
                    .max()
                    .unwrap_or(0),
                OperationTag::Mul
                | OperationTag::MatMul
                | OperationTag::Dot
                | OperationTag::Cross => operands
                    .iter()
                    .map(|&x| degree[x as usize])
                    .try_fold(0u8, u8::checked_add)
                    .ok_or_else(|| invalid("source", "decision degree overflow"))?,
                OperationTag::Div => {
                    if operands
                        .get(1)
                        .map(|&x| degree[x as usize] != 0)
                        .unwrap_or(true)
                    {
                        return Err(
                            self.source_operation_error(node, "decision-dependent division")
                        );
                    }
                    operands.first().map(|&x| degree[x as usize]).unwrap_or(0)
                }
                OperationTag::IntPower => {
                    let input_degree = operands.first().map(|&x| degree[x as usize]).unwrap_or(0);
                    let reference = self.dag.constant_references[node];
                    if reference == u32::MAX {
                        return Err(invalid(
                            "source",
                            "IntPower requires a scalar literal exponent",
                        ));
                    }
                    let reference = reference as usize;
                    let start = self.dag.constant_starts[reference] as usize;
                    if self.dag.constant_lengths[reference] != 1 {
                        return Err(invalid(
                            "source",
                            "IntPower requires a scalar literal exponent",
                        ));
                    }
                    let exponent = self.dag.constant_scalars[start];
                    if !exponent.is_finite() || exponent < 0.0 || exponent.fract() != 0.0 {
                        return Err(invalid(
                            "source",
                            "IntPower exponent must be a nonnegative integer",
                        ));
                    }
                    if exponent > f64::from(u8::MAX) {
                        return Err(invalid("source", "decision degree overflow"));
                    }
                    let exponent = exponent as u8;
                    input_degree
                        .checked_mul(exponent)
                        .ok_or_else(|| invalid("source", "decision degree overflow"))?
                }
                OperationTag::Evaluate => {
                    return Err(self.source_operation_error(node,
                        "ordinary Evaluate calls are supported in requested outputs, not in QP objectives or constraints"));
                }
                _ => {
                    if operands.iter().any(|&x| degree[x as usize] != 0) {
                        return Err(
                            self.source_operation_error(node, "nonlinear decision operation")
                        );
                    }
                    0
                }
            };
            degree[node] = d;
        }
        if let Some((label, node)) = cost_node {
            let observed = degree.get(node as usize).copied().unwrap_or(3);
            if observed > 2 {
                return Err(CompileError::NotImplemented(format!(
                    "output {label} source node {node}: decision degree {observed} exceeds limit 2"
                )));
            }
        }
        for output in self
            .outputs
            .iter()
            .filter(|output| matches!(output.role, SymbolicOutputRole::Constraint { .. }))
        {
            let SymbolicOutputRole::Constraint {
                constraint_index,
                row,
                side,
            } = &output.role
            else {
                unreachable!();
            };
            let observed = degree.get(output.node as usize).copied().unwrap_or(2);
            if observed > 1 {
                return Err(CompileError::NotImplemented(format!(
                    "constraint {} index {} row {} side {:?} source node {}: observed decision degree {} exceeds limit 1",
                    output.label, constraint_index, row, side, output.node, observed
                )));
            }
        }
        Ok(())
    }

    fn source_operation_error(&self, node: usize, reason: &str) -> CompileError {
        let output = self.outputs.iter().find(|output| {
            reachable_nodes(&self.dag, output.node, &[])
                .is_ok_and(|reachable| reachable.get(node).copied().unwrap_or(false))
        });
        let context = match output {
            Some(output) => match &output.role {
                SymbolicOutputRole::Cost => format!("objective {} source node {node}", output.label),
                SymbolicOutputRole::Constraint { constraint_index, row, side } => format!(
                    "constraint {} index {constraint_index} row {row} side {side:?} source node {node}", output.label),
            },
            None => format!("source node {node}"),
        };
        CompileError::InvalidQpSource {
            context,
            reason: reason.into(),
        }
    }
    /// Compiles this metadata-bearing graph into the canonical direct-QP artifact.
    pub fn compile(
        &self,
        settings: coker_bytecode::EmbeddedQpSettings,
    ) -> Result<coker_bytecode::CompiledArtifact, CompileError> {
        self.compile_profiled(settings)
            .map(|(artifact, _)| artifact)
    }

    /// Compiles the graph and returns deterministic phase timings and structure counters.
    pub fn compile_profiled(
        &self,
        settings: coker_bytecode::EmbeddedQpSettings,
    ) -> Result<
        (
            coker_bytecode::CompiledArtifact,
            crate::diagnostics::CompilerDiagnostics,
        ),
        CompileError,
    > {
        let crate::DirectQpBuild {
            module,
            diagnostics,
        } = self.compile_lowered(settings)?;
        crate::emitter::finalize_emitted_model(crate::diagnostics::EmittedModel {
            module,
            diagnostics,
        })
    }

    /// Lowers the graph into an owned direct-QP program before archive finalization.
    #[cfg(test)]
    pub(crate) fn compile_program(
        &self,
        settings: coker_bytecode::EmbeddedQpSettings,
    ) -> Result<coker_bytecode::Program, CompileError> {
        let module = self.compile_lowered(settings)?.module;
        match module.executables.into_iter().next() {
            Some(coker_bytecode::Executable::Program(program)) => Ok(program),
            _ => Err(invalid("module", "direct QP lowering produced no program")),
        }
    }

    pub(crate) fn compile_lowered(
        &self,
        settings: coker_bytecode::EmbeddedQpSettings,
    ) -> Result<crate::DirectQpBuild, CompileError> {
        let validation_started = std::time::Instant::now();
        self.validate_decision_degree()?;
        if self.decision_inputs.is_empty() {
            return Err(invalid(
                "decision_inputs",
                "at least one decision input is required",
            ));
        }
        let source_inputs: BTreeSet<u32> = self.dag.inputs.iter().map(|input| input.node).collect();
        let decisions: BTreeSet<u32> = self.decision_inputs.iter().copied().collect();
        let parameters: BTreeSet<u32> = self.parameter_inputs.iter().copied().collect();
        if decisions.len() != self.decision_inputs.len()
            || parameters.len() != self.parameter_inputs.len()
            || !decisions.is_disjoint(&parameters)
            || decisions
                .union(&parameters)
                .copied()
                .collect::<BTreeSet<_>>()
                != source_inputs
        {
            return Err(invalid(
                "inputs",
                "source inputs must be uniquely classified as decisions or parameters",
            ));
        }
        let width = |node: u32| -> Result<usize, CompileError> {
            self.dag
                .shape_checked(node)
                .map_err(|_| invalid("source", "input node shape"))?
                .iter()
                .try_fold(1usize, |v, &x| v.checked_mul(x as usize))
                .ok_or_else(|| invalid("source", "shape overflow"))
        };
        let n = self
            .decision_inputs
            .iter()
            .try_fold(0usize, |total, &node| {
                total
                    .checked_add(width(node)?)
                    .ok_or_else(|| invalid("decision_inputs", "flattened width exceeds u32"))
            })?;
        let n = u32::try_from(n)
            .map_err(|_| invalid("decision_inputs", "flattened width exceeds u32"))?;
        let m = self
            .outputs
            .iter()
            .filter(|output| matches!(output.role, SymbolicOutputRole::Constraint { .. }))
            .count();
        let m = u32::try_from(m).map_err(|_| invalid("outputs", "constraint count exceeds u32"))?;
        let symbolic_validation_ns = crate::elapsed_ns(validation_started);
        let zero_values: Vec<(u32, Vec<f64>)> = self
            .decision_inputs
            .iter()
            .map(|&node| width(node).map(|width| (node, vec![0.0; width])))
            .collect::<Result<_, _>>()?;
        let zero_constants: Vec<(u32, &[f64])> = zero_values
            .iter()
            .map(|(node, values)| (*node, values.as_slice()))
            .collect();
        let mut synthesized = self
            .dag
            .specialize_inputs(&zero_constants)
            .map_err(|e| CompileError::NotImplemented(e.to_string()))?
            .with_outputs(Vec::new())
            .map_err(|e| CompileError::NotImplemented(e.to_string()))?;
        // The declaration, not surviving source-tape order, defines the call ABI.
        synthesized.inputs = self
            .parameter_inputs
            .iter()
            .map(|&node| {
                self.dag
                    .inputs
                    .iter()
                    .find(|input| input.node == node)
                    .expect("validated parameter input")
                    .clone()
            })
            .collect();
        let equality_count = self
            .outputs
            .iter()
            .filter(|output| {
                matches!(
                    output.role,
                    SymbolicOutputRole::Constraint {
                        side: super::ConstraintSide::Equality,
                        ..
                    }
                )
            })
            .count() as u32;
        let DirectQpCoefficients {
            p_entries,
            p,
            p_sources,
            p_base,
            e_entries,
            e,
            e_sources,
            e_base,
            g_entries,
            g,
            g_sources,
            g_base,
            q,
            q_sources,
            q_base,
            d,
            d_sources,
            d_base,
            h,
            h_sources,
            h_base,
            r,
            r_source,
            r_base,
            coefficient_traversal_ns,
            scalar_synthesis_ns: extraction_synthesis_ns,
            source_dag_nodes,
            synthesized_dag_nodes,
            coefficient_elements,
            literal_constant_elements,
            parameter_elements,
            scalar_operation_count,
            scalar_operation_categories,
            scalar_cache_hits,
            discarded_zero_terms,
        } = extract_direct_qp_coefficients(&mut synthesized, &self.dag, self, equality_count, m)?;
        let synthesis_started = std::time::Instant::now();
        let mut packed = Vec::<PendingQpDescriptor>::new();
        let mut outputs = Vec::new();
        let mut labels = Vec::new();
        let mut start = 0u32;
        let mut partition = |target: QpCoefficientTarget,
                             nodes: Vec<u32>,
                             sources: Vec<Option<super::extract::PackedQpProvenance>>|
         -> Vec<u32> {
            // Literal-only coefficients must remain ordinary outputs so their
            // synthesized value is not replaced by the zero fallback.
            if sources
                .iter()
                .flatten()
                .all(|provenance| provenance.terms.is_empty())
            {
                return nodes;
            }
            if sources.len() != nodes.len() || sources.iter().any(Option::is_none) {
                return nodes;
            }
            let terms = sources
                .iter()
                .enumerate()
                .flat_map(|(destination, provenance)| {
                    provenance
                        .as_ref()
                        .expect("checked above")
                        .terms
                        .iter()
                        .map(move |source| (destination as u32, *source))
                });
            packed.extend(coalesce_packed_descriptors(target, terms));
            Vec::new()
        };
        for (label, target, nodes, sources) in [
            ("P", QpCoefficientTarget::P, p, p_sources),
            ("E", QpCoefficientTarget::E, e, e_sources),
            ("G", QpCoefficientTarget::G, g, g_sources),
            ("q", QpCoefficientTarget::Q, q, q_sources),
            ("d", QpCoefficientTarget::D, d, d_sources),
            ("h", QpCoefficientTarget::H, h, h_sources),
            ("r", QpCoefficientTarget::R, vec![r], vec![r_source]),
        ] {
            let nodes = partition(target, nodes, sources);
            let expected_len = match target {
                QpCoefficientTarget::P => p_entries.len(),
                QpCoefficientTarget::E => e_entries.len(),
                QpCoefficientTarget::G => g_entries.len(),
                QpCoefficientTarget::Q => n as usize,
                QpCoefficientTarget::D => equality_count as usize,
                QpCoefficientTarget::H => (m - equality_count) as usize,
                QpCoefficientTarget::R => 1,
            };
            let len = if nodes.is_empty() {
                // Keep the evaluator's labelled node shape equal to its
                // canonical sparse slice, even when every coefficient is
                // supplied by packed updates.  A scalar placeholder used to
                // be paired with an nnz-sized declaration (notably G), so
                // emission later saw a width/count mismatch.
                let node = if expected_len == 1 {
                    synthesized.append_scalar_constant(0.0)
                } else {
                    synthesized.append_vector_constant(&vec![0.0; expected_len])
                };
                labels.push(crate::typed_dag::LabelledNode {
                    label: label.to_string(),
                    node,
                });
                expected_len as u32
            } else {
                let flattened = nodes
                    .iter()
                    .map(|&node| synthesized.append_flatten(node))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| CompileError::NotImplemented(e.to_string()))?;
                let node = synthesized
                    .append_concatenate(&flattened, vec![vec![1]; flattened.len()])
                    .map_err(|e| CompileError::NotImplemented(e.to_string()))?;
                labels.push(crate::typed_dag::LabelledNode {
                    label: label.to_string(),
                    node,
                });
                flattened.len() as u32
            };
            outputs.push(SymbolicQpOutput {
                label: label.to_string(),
                start,
                length: len,
                emitted: !nodes.is_empty(),
            });
            start += len;
        }
        let dag = synthesized
            .with_outputs(labels)
            .map_err(|e| CompileError::NotImplemented(e.to_string()))?;
        let output_synthesis_ns = crate::elapsed_ns(synthesis_started);
        let mut build = crate::compile_direct_qp_profiled(
            &dag,
            &SymbolicQpDeclaration {
                n,
                m,
                equality_count,
                inequality_count: m - equality_count,
                p_entries,
                e_entries,
                g_entries,
                outputs,
            },
            &std::iter::once(
                self.outputs
                    .iter()
                    .find(|output| matches!(output.role, SymbolicOutputRole::Cost))
                    .ok_or_else(|| invalid("outputs", "missing cost output"))?
                    .node,
            )
            .chain(self.decision_inputs.iter().copied())
            .collect::<Vec<_>>(),
            settings,
            packed,
            [p_base, e_base, g_base, q_base, d_base, h_base],
            r_base,
            symbolic_validation_ns,
            coefficient_traversal_ns,
            extraction_synthesis_ns.saturating_add(output_synthesis_ns),
            source_dag_nodes,
            synthesized_dag_nodes,
            coefficient_elements,
            literal_constant_elements,
            parameter_elements,
            scalar_operation_count,
            scalar_operation_categories,
            scalar_cache_hits,
            discarded_zero_terms,
        )?;
        build.diagnostics.dag_nodes = self.dag.operations.len();
        Ok(build)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        extract, ConstraintOutputMetadata, ConstraintSide, MathematicalProgramDeclaration,
    };
    use super::coalesce_packed_descriptors;
    use crate::tests::{dag_fixture, dag_with_constants};
    use crate::typed_dag::OperationTag;
    use coker_bytecode::QpCoefficientTarget;

    #[test]
    fn packed_descriptors_preserve_repeated_source_reads() {
        let source = |source_index| extract::PackedQpSource {
            source_input: 1,
            source_index,
            scale: 1.0,
            sign: -1,
        };
        let descriptors = coalesce_packed_descriptors(
            QpCoefficientTarget::Q,
            [
                (0, source(0)),
                (0, source(0)),
                (1, source(1)),
                (1, source(1)),
            ],
        );
        assert_eq!(descriptors.len(), 4);
        assert!(descriptors
            .iter()
            .all(|descriptor| descriptor.destinations.len() == 1));
        assert_eq!(
            descriptors
                .iter()
                .map(|descriptor| (descriptor.source_start, descriptor.destinations[0]))
                .collect::<Vec<_>>(),
            vec![(0, 0), (0, 0), (1, 1), (1, 1)]
        );
        assert!(descriptors.iter().all(|descriptor| descriptor.accumulate));
    }

    #[test]
    fn packed_descriptors_coalesce_only_contiguous_destinations() {
        let source = |source_index| extract::PackedQpSource {
            source_input: 7,
            source_index,
            scale: 2.0,
            sign: 1,
        };
        for (name, updates, expected) in [
            (
                "adjacent after sorting",
                &[(4, 3), (2, 1), (3, 2)][..],
                vec![vec![2, 3, 4]],
            ),
            (
                "destination gap",
                &[(2, 1), (4, 2)][..],
                vec![vec![2], vec![4]],
            ),
        ] {
            let descriptors = coalesce_packed_descriptors(
                QpCoefficientTarget::E,
                updates
                    .iter()
                    .map(|&(destination, index)| (destination, source(index))),
            );
            assert_eq!(descriptors[0].source_start, 1, "{name}");
            assert_eq!(descriptors.len(), expected.len(), "{name}");
            for (descriptor, destinations) in descriptors.iter().zip(expected) {
                assert_eq!(descriptor.destinations, destinations, "{name}");
            }
        }
    }

    #[test]
    fn symbolic_module_rejects_int_power_cubic_cost() {
        let dag = dag_with_constants(
            &[
                (OperationTag::Value, &[], &[]),
                (OperationTag::IntPower, &[0], &[]),
            ],
            &[(0, "x")],
            &[(1, "objective")],
            &[(1, &[3.0], &[])],
        );
        let declaration = MathematicalProgramDeclaration {
            decision_inputs: vec![0],
            parameter_inputs: Vec::new(),
            cost_output: "objective".into(),
            constraint_metadata: Vec::new(),
        };
        let module = declaration.symbolic_module(&dag).unwrap();
        let error = module.validate_decision_degree().unwrap_err();
        assert!(error.to_string().contains("decision degree 3"));
    }

    #[test]
    fn symbolic_module_rejects_quadratic_constraint_with_contextual_diagnostic() {
        let dag = dag_fixture(
            &[
                (OperationTag::Value, &[], &[]),
                (OperationTag::Mul, &[0, 0], &[]),
            ],
            &[(0, "x")],
            &[(0, "objective"), (1, "bound")],
        );
        let declaration = MathematicalProgramDeclaration {
            decision_inputs: vec![0],
            parameter_inputs: Vec::new(),
            cost_output: "objective".into(),
            constraint_metadata: vec![ConstraintOutputMetadata {
                label: "bound".into(),
                constraint_index: 7,
                row: 3,
                side: ConstraintSide::Upper,
            }],
        };
        let module = declaration.symbolic_module(&dag).unwrap();
        let error = module.validate_decision_degree().unwrap_err().to_string();
        assert!(error.contains("bound"));
        assert!(error.contains("index 7"));
        assert!(error.contains("row 3"));
        assert!(error.contains("side Upper"));
        assert!(error.contains("source node 1"));
        assert!(error.contains("observed decision degree 2"));
    }
    #[test]
    fn symbolic_module_extracts_parameter_dependent_cubic_hessian_entry() {
        let dag = dag_with_constants(
            &[
                (OperationTag::Value, &[], &[]),
                (OperationTag::Value, &[], &[]),
                (OperationTag::IntPower, &[1], &[]),
                (OperationTag::Mul, &[0, 0], &[]),
                (OperationTag::Mul, &[2, 3], &[]),
            ],
            &[(0, "x"), (1, "p")],
            &[(4, "objective")],
            &[(2, &[3.0], &[])],
        );
        let declaration = MathematicalProgramDeclaration {
            decision_inputs: vec![0],
            parameter_inputs: vec![1],
            cost_output: "objective".into(),
            constraint_metadata: Vec::new(),
        };
        let module = declaration.symbolic_module(&dag).unwrap();
        let zero = [0.0];
        let mut synthesized = module
            .dag
            .specialize_inputs(&[(0, zero.as_slice())])
            .unwrap();
        let extracted = crate::symbolic_qp::extract::extract_direct_qp_coefficients(
            &mut synthesized,
            &dag,
            &module,
            0,
            0,
        )
        .unwrap();
        assert_eq!(extracted.p_entries, vec![(0, 0)]);

        let p = extracted.p[0] as usize;
        assert_eq!(synthesized.operations[p], OperationTag::Mul);
        let coefficient =
            synthesized.operand_indices[synthesized.operand_starts[p] as usize] as usize;
        assert_eq!(synthesized.operations[coefficient], OperationTag::Mul);
        let cubic =
            synthesized.operand_indices[synthesized.operand_starts[coefficient] as usize] as usize;
        assert_eq!(synthesized.operations[cubic], OperationTag::Mul);
    }

    #[test]
    fn direct_qp_diagnostics_match_emitted_layer() {
        let dag = dag_fixture(
            &[
                (OperationTag::Value, &[], &[]),
                (OperationTag::Mul, &[0, 0], &[]),
            ],
            &[(0, "x")],
            &[(1, "objective"), (0, "bound")],
        );
        let declaration = MathematicalProgramDeclaration {
            decision_inputs: vec![0],
            parameter_inputs: Vec::new(),
            cost_output: "objective".into(),
            constraint_metadata: vec![ConstraintOutputMetadata {
                label: "bound".into(),
                constraint_index: 0,
                row: 0,
                side: ConstraintSide::Upper,
            }],
        };
        let module = declaration.symbolic_module(&dag).unwrap();
        let (artifact, diagnostics) = module.compile_profiled(Default::default()).unwrap();

        assert!(diagnostics.symbolic_validation_ns > 0);
        assert!(diagnostics.coefficient_traversal_ns > 0);
        assert!(diagnostics.scalar_synthesis_ns > 0);
        assert!(diagnostics.ordinary_emission_ns > 0);
        assert!(diagnostics.qp_pattern_planning_ns > 0);
        assert!(diagnostics.qp_workspace_planning_ns > 0);
        assert!(diagnostics.archive_finalization_ns > 0);
        assert_eq!(diagnostics.qp_layers, 1);

        let view = artifact.view().unwrap();
        let program = view.entry_program().unwrap();
        let qp = program
            .intermediate_layers()
            .iter()
            .find_map(|layer| match layer {
                coker_bytecode::ArchivedLayer::Qp(layer) => Some(layer),
                _ => None,
            })
            .expect("direct QP layer");
        assert_eq!(diagnostics.qp_p_nnz, qp.p_pattern.nnz() as usize);
        assert_eq!(diagnostics.qp_e_nnz, qp.e_pattern.nnz() as usize);
        assert_eq!(
            diagnostics.qp_kkt_nnz,
            qp.solver_plan.ldl_plan().kkt_pattern().nnz() as usize
        );
        assert_eq!(
            diagnostics.qp_workspace_bytes,
            view.workspace.byte_len.to_native() as usize
        );
        assert_eq!(
            diagnostics.qp_arena_bytes,
            qp.solver_plan.total_bytes.to_native() as usize
        );
        assert_eq!(diagnostics.qp_variables, qp.n.to_native() as usize);
        assert_eq!(diagnostics.qp_constraints, qp.m.to_native() as usize);
    }
}
