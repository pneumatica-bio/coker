use crate::OwnedModel;
use coker_bytecode::PhaseKind;

/// Compiler metadata describing source graphs, emitted tables and measured stages.
///
/// Structural counters cover every emitted executable, not dynamic call counts.
/// Stage durations are measured in nanoseconds; zero means a stage was not timed.
/// Composed QP extraction measurements are summed without replacing source or
/// final-module counters with intermediate coefficient-evaluator counts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CompilerDiagnostics {
    /// Number of original source DAG nodes, before QP coefficient synthesis.
    pub dag_nodes: usize,
    /// Number of B (bilinear) phases.
    pub b_phases: usize,
    /// Number of gather phases.
    pub gather_phases: usize,
    /// Number of N (nonlinear) phases.
    pub n_phases: usize,
    /// Number of Case phases.
    pub case_phases: usize,
    /// Number of Call phases.
    pub call_phases: usize,
    /// Number of residual phases.
    pub residual_phases: usize,
    /// Number of emitted bilinear terms.
    pub b_terms: usize,
    /// Number of emitted N operation rows.
    pub n_rows: usize,
    /// Number of gather rows.
    pub gathers: usize,
    /// Complete selected-profile workspace size in scalar elements.
    pub workspace_span: usize,
    /// Envelope of emitted output specs as `(start, length)` in executable-local
    /// scalar offsets; this is not the public entry's packed output length.
    pub evaluator_output_region: (usize, usize),
    /// Serialized archive size in bytes, when measured after finalization.
    pub archive_bytes: usize,
    /// Sum of measured QP validation, traversal and synthesis durations.
    pub analysis_ns: u64,
    /// Duration of direct-QP symbolic validation in nanoseconds.
    pub symbolic_validation_ns: u64,
    /// Duration of source-DAG traversal and coefficient assembly, excluding
    /// scalar DAG node creation through `ScalarSynth`.
    pub coefficient_traversal_ns: u64,
    /// Duration of scalar DAG node creation during extraction and output assembly.
    pub scalar_synthesis_ns: u64,
    /// Duration of ordinary bytecode emission in nanoseconds.
    pub ordinary_emission_ns: u64,
    /// Duration of direct-QP pattern and KKT planning in nanoseconds.
    pub qp_pattern_planning_ns: u64,
    /// Duration of direct-QP workspace planning in nanoseconds.
    pub qp_workspace_planning_ns: u64,
    /// Duration of archive finalization in nanoseconds.
    pub archive_finalization_ns: u64,
    /// Sum of measured QP and autodiff workspace planning in nanoseconds.
    pub workspace_plan_ns: u64,
    /// Duration of bytecode emission in nanoseconds (legacy alias).
    pub emission_ns: u64,
    /// Duration of archive finalization in nanoseconds (legacy alias).
    pub finalization_ns: u64,
    /// Duration of static-mapping gather construction in nanoseconds.
    pub static_mapping_ns: u64,
    /// Compiler heap buffers retained for static-mapping gather rows.
    pub static_mapping_index_allocations: usize,
    /// Sum of variable counts across emitted QP layers.
    pub qp_variables: usize,
    /// Sum of constraint counts across emitted QP layers.
    pub qp_constraints: usize,
    /// Sum of QP coefficient evaluator DAG sizes, including synthesized nodes.
    pub qp_coefficient_evaluator_nodes: usize,
    /// Number of emitted QP layers (not dynamic executions).
    pub qp_layers: usize,
    /// Sum of nonzero entries in P patterns.
    pub qp_p_nnz: usize,
    /// Sum of nonzero entries in canonical E patterns.
    pub qp_e_nnz: usize,
    /// Sum of nonzero entries in canonical G patterns.
    pub qp_g_nnz: usize,
    /// Sum of nonzero entries in KKT patterns.
    pub qp_kkt_nnz: usize,
    /// Sum of bytes reserved for solver arenas, including retained coefficients.
    pub qp_arena_bytes: usize,
    /// Maximum solver arena alignment required by emitted QP layers.
    pub qp_workspace_alignment: usize,
    /// Sum of bytes reserved for direct solver states.
    pub qp_state_bytes: usize,
    /// Complete selected-profile workspace bytes, or zero without QP layers.
    pub qp_workspace_bytes: usize,
    /// Source and synthesized DAG sizes attributed to coefficient extraction.
    pub extraction_source_nodes: usize,
    pub extraction_synthesized_nodes: usize,
    /// P/E/G/q/d/h/r coefficient element counts.
    pub extraction_category_elements: [usize; 7],
    pub extraction_literal_constant_elements: usize,
    pub extraction_parameter_elements: usize,
    pub extraction_scalar_operations: usize,
    pub extraction_scalar_cache_hits: usize,
    pub extraction_discarded_zero_terms: usize,
    /// Cache-miss scalar operation counts in Add, Mul, and other order.
    pub extraction_scalar_operation_categories: [usize; 3],
}

/// Compiler-owned mapped tables together with their lowering measurements.
///
/// The model remains compiler-owned until archive finalization. Diagnostics are
/// metadata only and are never read by mapped runtime execution.
#[derive(Debug, Clone, PartialEq)]
pub struct EmittedModel {
    /// Lowered canonical executable module awaiting archive finalization.
    pub module: coker_bytecode::BytecodeModule,
    /// Measurements and deterministic counters for this lowering.
    pub diagnostics: CompilerDiagnostics,
}

impl CompilerDiagnostics {
    /// Collects deterministic table counters from an emitted model.
    ///
    /// `dag_nodes` is intentionally provided by the caller because an emitted
    /// model does not retain the immutable source DAG. `archive_bytes` may be
    /// supplied from the finalized artifact; pass zero before finalization.
    pub fn from_model(model: &OwnedModel, dag_nodes: usize, archive_bytes: usize) -> Self {
        let mut diagnostics = Self {
            dag_nodes,
            b_terms: model.term_coeff.len(),
            n_rows: model.n_opcode.len(),
            gathers: model.gather_length.len(),
            workspace_span: model
                .program_headers
                .iter()
                .map(|header| header.workspace_size as usize)
                .max()
                .unwrap_or(0),
            archive_bytes,
            ..Self::default()
        };
        for phase in &model.phase_headers {
            match phase.kind {
                x if x == PhaseKind::Overwrite as u8 => diagnostics.b_phases += 1,
                x if x == PhaseKind::Residual as u8 => diagnostics.residual_phases += 1,
                x if x == PhaseKind::Gather as u8 => diagnostics.gather_phases += 1,
                x if x == PhaseKind::Nonlinear as u8 => diagnostics.n_phases += 1,
                x if x == PhaseKind::Evaluate as u8 => diagnostics.call_phases += 1,
                x if x == PhaseKind::Case as u8 => diagnostics.case_phases += 1,
                _ => {}
            }
        }
        let mut start = usize::MAX;
        let mut end = 0;
        for spec in &model.output_specs {
            let spec_start = spec.workspace_offset as usize;
            start = start.min(spec_start);
            end = end.max(spec_start.saturating_add(spec.length as usize));
        }
        diagnostics.evaluator_output_region = if start == usize::MAX {
            (0, 0)
        } else {
            (start, end.saturating_sub(start))
        };
        diagnostics
    }
    /// Collects deterministic counters from an in-memory bytecode module.
    pub fn from_module(
        module: &coker_bytecode::BytecodeModule,
        dag_nodes: usize,
        archive_bytes: usize,
    ) -> Self {
        let mut diagnostics = Self {
            dag_nodes,
            archive_bytes,
            workspace_span: (module.workspace.byte_len as usize / std::mem::size_of::<f32>()),
            ..Self::default()
        };
        for executable in &module.executables {
            let coker_bytecode::Executable::Program(program) = executable;
            for layer in &program.intermediate_layers {
                match layer {
                    coker_bytecode::Layer::Bilinear(layer) => {
                        diagnostics.b_phases += 1;
                        diagnostics.b_terms += layer.terms.coefficient.len();
                    }
                    coker_bytecode::Layer::ResidualBilinear(layer) => {
                        diagnostics.residual_phases += 1;
                        diagnostics.b_terms += layer.terms.coefficient.len();
                    }
                    coker_bytecode::Layer::Gather(layer) => {
                        diagnostics.gather_phases += 1;
                        diagnostics.gathers += layer.source_offsets.len();
                    }
                    coker_bytecode::Layer::Generic(layer) => {
                        diagnostics.n_phases += 1;
                        diagnostics.n_rows += layer.ops.len();
                    }
                    coker_bytecode::Layer::Case(_) => diagnostics.case_phases += 1,
                    coker_bytecode::Layer::Evaluate(_) => diagnostics.call_phases += 1,
                    coker_bytecode::Layer::Qp(layer) => {
                        diagnostics.qp_layers += 1;
                        diagnostics.qp_variables += layer.n as usize;
                        diagnostics.qp_constraints += layer.m as usize;
                        diagnostics.qp_p_nnz += layer.p_pattern.indices.len();
                        diagnostics.qp_e_nnz += layer.e_pattern.indices.len();
                        diagnostics.qp_g_nnz += layer.g_pattern.indices.len();
                        diagnostics.qp_kkt_nnz +=
                            layer.solver_plan.ldl_plan.kkt_pattern.indices.len();
                        diagnostics.qp_arena_bytes += layer.solver_region.byte_len as usize;
                        diagnostics.qp_state_bytes += layer.state_region.byte_len as usize;
                        diagnostics.qp_workspace_alignment = diagnostics
                            .qp_workspace_alignment
                            .max(layer.solver_plan.workspace_alignment as usize);
                    }
                }
            }
        }
        if diagnostics.qp_layers != 0 {
            diagnostics.qp_workspace_bytes = module.workspace.byte_len as usize;
        }
        let mut start = usize::MAX;
        let mut end = 0;
        for executable in &module.executables {
            let coker_bytecode::Executable::Program(program) = executable;
            for spec in &program.output_specs {
                let offset = spec.workspace_offset as usize;
                start = start.min(offset);
                end = end.max(offset.saturating_add(spec.length as usize));
            }
        }
        diagnostics.evaluator_output_region = if start == usize::MAX {
            (0, 0)
        } else {
            (start, end.saturating_sub(start))
        };
        diagnostics
    }

    /// Adds measurements retained from a private QP lowering. Emitted-table and
    /// workspace counters must instead come from the final composed module.
    pub(crate) fn accumulate_lowering_measurements(&mut self, other: &Self) {
        macro_rules! sum_durations {
            ($($field:ident),+ $(,)?) => {
                $(self.$field = self.$field.saturating_add(other.$field);)+
            };
        }
        sum_durations!(
            analysis_ns,
            symbolic_validation_ns,
            coefficient_traversal_ns,
            scalar_synthesis_ns,
            ordinary_emission_ns,
            qp_pattern_planning_ns,
            qp_workspace_planning_ns,
            workspace_plan_ns,
            emission_ns,
            static_mapping_ns,
        );
        self.static_mapping_index_allocations += other.static_mapping_index_allocations;
        self.qp_coefficient_evaluator_nodes += other.qp_coefficient_evaluator_nodes;
        self.extraction_source_nodes += other.extraction_source_nodes;
        self.extraction_synthesized_nodes += other.extraction_synthesized_nodes;
        self.extraction_literal_constant_elements += other.extraction_literal_constant_elements;
        self.extraction_parameter_elements += other.extraction_parameter_elements;
        self.extraction_scalar_operations += other.extraction_scalar_operations;
        self.extraction_scalar_cache_hits += other.extraction_scalar_cache_hits;
        self.extraction_discarded_zero_terms += other.extraction_discarded_zero_terms;
        for (total, count) in self
            .extraction_category_elements
            .iter_mut()
            .zip(other.extraction_category_elements)
        {
            *total += count;
        }
        for (total, count) in self
            .extraction_scalar_operation_categories
            .iter_mut()
            .zip(other.extraction_scalar_operation_categories)
        {
            *total += count;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coker_bytecode::PhaseHeader;

    #[test]
    fn counts_gather_descriptors_and_phases_independently() {
        let model = OwnedModel {
            gather_length: vec![2, 1],
            phase_headers: vec![PhaseHeader {
                kind: PhaseKind::Gather as u8,
                row_start: 0,
                row_count: 2,
            }],
            ..OwnedModel::default()
        };

        let diagnostics = CompilerDiagnostics::from_model(&model, 0, 0);

        assert_eq!(diagnostics.gathers, 2);
        assert_eq!(diagnostics.gather_phases, 1);
    }

    #[test]
    fn counts_runtime_phase_kinds_without_relabeling() {
        let model = OwnedModel {
            phase_headers: (0..=5)
                .map(|kind| PhaseHeader {
                    kind,
                    row_start: 0,
                    row_count: 0,
                })
                .collect(),
            ..OwnedModel::default()
        };

        let diagnostics = CompilerDiagnostics::from_model(&model, 0, 0);

        assert_eq!(diagnostics.b_phases, 1);
        assert_eq!(diagnostics.residual_phases, 1);
        assert_eq!(diagnostics.gather_phases, 1);
        assert_eq!(diagnostics.n_phases, 1);
        assert_eq!(diagnostics.call_phases, 1);
        assert_eq!(diagnostics.case_phases, 1);
    }
}
