pub mod analysis;
mod composition;
pub mod diagnostics;
pub mod emitter;
mod qp;
pub mod qp_canonical;
pub mod quadratic;
pub mod reducer;
mod symbolic_qp;
#[cfg(test)]
mod tests;
pub mod typed_dag;
use coker_bytecode::EmbeddedQpSettings;
pub use coker_bytecode::{CompiledArtifact, OwnedModel, PhaseHeader};
use thiserror::Error;

pub use composition::{
    compile_module_composition, compile_module_composition_profiled,
    compile_module_composition_with_profile, compile_qp_program_profiled,
    compile_qp_program_with_settings_profiled,
};
pub use emitter::finalize_emitted_model;
pub use qp_canonical::{
    canonicalise_qp, CanonicalQp, CanonicalRowProvenance, ConstraintSourceSide, QpBoundSource,
    QpConstraintSource,
};
pub use symbolic_qp::{ConstraintOutputMetadata, ConstraintSide, MathematicalProgramDeclaration};
/// A private fixed-shape QP and its ordered numeric public result nodes.
/// Requested outputs may include arbitrary ordinary numeric expressions,
/// including duplicates; reconstruction runs natively after the solve.
#[derive(Debug, Clone)]
pub struct PrivateQpProgram {
    /// Owned source graph, retaining both coefficient and requested-output expressions.
    pub dag: typed_dag::TypedDag,
    /// Symbolic QP structure lowered from `dag`.
    pub declaration: symbolic_qp::MathematicalProgramDeclaration,
    /// Ordered numeric requested source nodes exposed through `Evaluate`.
    pub direct_output_nodes: Vec<u32>,
    /// Per-declaration settings; when absent, compilation uses caller fallback settings.
    pub settings: Option<EmbeddedQpSettings>,
}

/// Owned direct-QP lowering result before archive finalization.
pub(crate) struct DirectQpBuild {
    pub module: coker_bytecode::BytecodeModule,
    pub diagnostics: diagnostics::CompilerDiagnostics,
}

/// Deterministic composition request. Ordinary program zero is the public
/// entry; QP programs are appended after all ordinary programs.
#[derive(Debug, Clone)]
pub struct ModuleComposition {
    /// Ordinary programs in executable order, with index zero public.
    pub ordinary_programs: Vec<typed_dag::TypedDag>,
    /// Private QP programs reached by ordinary `Evaluate` nodes.
    pub qp_programs: Vec<PrivateQpProgram>,
}

/// Compiles one ordinary symbolic module as a direct QP.
///
/// `declaration` supplies the decision/parameter and cost/constraint roles;
/// the typed DAG remains the sole expression graph.
pub fn compile_mathematical_program(
    source: &typed_dag::TypedDag,
    declaration: &MathematicalProgramDeclaration,
    settings: coker_bytecode::EmbeddedQpSettings,
) -> Result<CompiledArtifact, CompileError> {
    compile_mathematical_program_profiled(source, declaration, settings)
        .map(|(artifact, _)| artifact)
}

/// Compiles a symbolic module and returns deterministic compiler diagnostics.
pub fn compile_mathematical_program_profiled(
    source: &typed_dag::TypedDag,
    declaration: &MathematicalProgramDeclaration,
    settings: coker_bytecode::EmbeddedQpSettings,
) -> Result<(CompiledArtifact, diagnostics::CompilerDiagnostics), CompileError> {
    settings.validate()?;
    declaration
        .symbolic_module(source)?
        .compile_profiled(settings)
}

fn elapsed_ns(start: std::time::Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_direct_qp_profiled(
    dag: &typed_dag::TypedDag,
    declaration: &symbolic_qp::SymbolicQpDeclaration,
    direct_output_nodes: &[u32],
    settings: coker_bytecode::EmbeddedQpSettings,
    packed: Vec<qp::PendingQpDescriptor>,
    bases: [Vec<f64>; 6],
    r_base: f64,
    symbolic_validation_ns: u64,
    coefficient_traversal_ns: u64,
    scalar_synthesis_ns: u64,
    extraction_source_nodes: usize,
    extraction_synthesized_nodes: usize,
    extraction_category_elements: [usize; 7],
    extraction_literal_constant_elements: usize,
    extraction_parameter_elements: usize,
    extraction_scalar_operations: usize,
    extraction_scalar_operation_categories: [usize; 3],
    extraction_scalar_cache_hits: usize,
    extraction_discarded_zero_terms: usize,
) -> Result<DirectQpBuild, CompileError> {
    let qp_pattern_started = std::time::Instant::now();
    let lowering = declaration.lower(dag)?;
    let lowering_ns = elapsed_ns(qp_pattern_started);
    let packed_labels = ["P", "E", "G", "q", "d", "h", "r"];
    let packed_lengths = lowering
        .outputs
        .iter()
        .map(|output| output.length as usize)
        .collect::<Vec<_>>();
    let mut emission_dag = dag.clone();
    for descriptor in &packed {
        let label = format!("__qp_packed_input.{}", descriptor.source_input);
        if emission_dag
            .outputs
            .iter()
            .all(|output| output.label != label)
        {
            emission_dag.outputs.push(typed_dag::LabelledNode {
                label,
                node: descriptor.source_input,
            });
        }
    }
    let emission_widths = emission_dag
        .operations
        .iter()
        .enumerate()
        .map(|(node, _)| {
            emission_dag
                .shape_checked(node as u32)
                .ok()
                .and_then(|shape| {
                    shape
                        .iter()
                        .try_fold(1usize, |width, &extent| width.checked_mul(extent as usize))
                })
                .unwrap_or(usize::MAX)
        })
        .collect::<Vec<_>>();
    emission_dag.outputs.retain(|output| {
        let Some(index) = packed_labels
            .iter()
            .position(|label| *label == output.label)
        else {
            return true;
        };
        if !lowering.outputs[index].emitted {
            return false;
        }
        let expected = packed_lengths[index];
        let output_width = emission_widths[output.node as usize];
        if output_width != expected {
            return false;
        }
        let mut covered = vec![false; expected];
        for descriptor in &packed {
            let target = match descriptor.target {
                coker_bytecode::QpCoefficientTarget::P => 0,
                coker_bytecode::QpCoefficientTarget::E => 1,
                coker_bytecode::QpCoefficientTarget::G => 2,
                coker_bytecode::QpCoefficientTarget::Q => 3,
                coker_bytecode::QpCoefficientTarget::D => 4,
                coker_bytecode::QpCoefficientTarget::H => 5,
                coker_bytecode::QpCoefficientTarget::R => 6,
            };
            if target == index {
                for &destination in &descriptor.destinations {
                    if let Some(slot) = covered.get_mut(destination as usize) {
                        *slot = true;
                    }
                }
            }
        }
        !covered.iter().all(|value| *value)
    });
    let ordinary_emission_started = std::time::Instant::now();
    let mut module = emitter::emit_canonical_module(core::slice::from_ref(&emission_dag))?;
    let ordinary_emission_ns = elapsed_ns(ordinary_emission_started);
    let entry = match module.executables.first() {
        Some(coker_bytecode::Executable::Program(program)) => program,
        _ => {
            return Err(CompileError::InvalidField {
                field: "module",
                reason: "ordinary module is missing entry program",
            })
        }
    };
    let qp_pattern_started = std::time::Instant::now();
    let mut layer = qp::build_symbolic_qp_layer(
        entry,
        &emission_dag,
        declaration,
        &lowering,
        settings,
        packed,
        bases,
        r_base,
    )?;
    layer.direct_output_nodes = direct_output_nodes.to_vec();
    let qp_pattern_planning_ns = lowering_ns.saturating_add(elapsed_ns(qp_pattern_started));
    let workspace_started = std::time::Instant::now();

    let scalar_end = module.workspace.byte_len as usize;
    let output_bytes = layer.output_region.byte_len as usize;
    let output_offset = align_up_workspace(scalar_end, core::mem::align_of::<f32>())?;
    let output_end = output_offset
        .checked_add(output_bytes)
        .ok_or(CompileError::InvalidField {
            field: "workspace",
            reason: "QP output region overflow",
        })?;
    let state_bytes =
        coker_bytecode::QpStateStorage::required_byte_len(layer.solver_plan.inequality_count)
            .ok_or(CompileError::InvalidField {
                field: "workspace",
                reason: "QP state length exceeds u32",
            })?;
    let state_alignment = coker_runtime::direct_qp_state_layout().1;
    let state_offset = align_up_workspace(output_end, state_alignment)?;
    let state_end =
        state_offset
            .checked_add(state_bytes as usize)
            .ok_or(CompileError::InvalidField {
                field: "workspace",
                reason: "QP state region overflow",
            })?;
    let solver_offset =
        align_up_workspace(state_end, layer.solver_plan.workspace_alignment as usize)?;
    let workspace_bytes = solver_offset
        .checked_add(layer.solver_plan.total_bytes as usize)
        .ok_or(CompileError::InvalidField {
            field: "workspace",
            reason: "QP solver region overflow",
        })?;
    layer.output_region = coker_bytecode::QpWorkspaceRegion {
        byte_offset: u32::try_from(output_offset).map_err(|_| CompileError::InvalidField {
            field: "workspace",
            reason: "QP output offset exceeds u32",
        })?,
        byte_len: layer.output_region.byte_len,
    };
    layer.state_region = coker_bytecode::QpWorkspaceRegion {
        byte_offset: u32::try_from(state_offset).map_err(|_| CompileError::InvalidField {
            field: "workspace",
            reason: "QP state offset exceeds u32",
        })?,
        byte_len: state_bytes,
    };
    layer.solver_region = coker_bytecode::QpWorkspaceRegion {
        byte_offset: u32::try_from(solver_offset).map_err(|_| CompileError::InvalidField {
            field: "workspace",
            reason: "QP solver offset exceeds u32",
        })?,
        byte_len: layer.solver_plan.total_bytes,
    };
    module.workspace.byte_len =
        u32::try_from(workspace_bytes).map_err(|_| CompileError::InvalidField {
            field: "workspace",
            reason: "QP workspace exceeds u32",
        })?;
    module.workspace.alignment = u16::try_from(
        (module.workspace.alignment as usize)
            .max(state_alignment)
            .max(layer.solver_plan.workspace_alignment as usize),
    )
    .map_err(|_| CompileError::InvalidField {
        field: "workspace",
        reason: "QP workspace alignment exceeds u16",
    })?;
    match module.executables.first_mut() {
        Some(coker_bytecode::Executable::Program(program)) => {
            let output_slots =
                u32::try_from(output_end / 4).map_err(|_| CompileError::InvalidField {
                    field: "workspace",
                    reason: "QP output region exceeds u32 scalar slots",
                })?;
            if output_end % 4 != 0 {
                return Err(CompileError::InvalidField {
                    field: "workspace",
                    reason: "QP output region is not scalar aligned",
                });
            }
            program.local_scalar_slots = program.local_scalar_slots.max(output_slots);
            program.output_specs = vec![coker_bytecode::OutputSpec {
                workspace_offset: layer.output_region.byte_offset / 4,
                length: u16::try_from(layer.output_len()).map_err(|_| {
                    CompileError::InvalidField {
                        field: "output",
                        reason: "QP output length exceeds u16",
                    }
                })?,
            }];
            program
                .intermediate_layers
                .push(coker_bytecode::Layer::Qp(layer));
        }
        _ => unreachable!("entry program checked above"),
    }
    let qp_workspace_planning_ns = elapsed_ns(workspace_started);
    let mut diagnostics =
        diagnostics::CompilerDiagnostics::from_module(&module, dag.operations.len(), 0);
    diagnostics.qp_coefficient_evaluator_nodes = dag.operations.len();
    diagnostics.analysis_ns = symbolic_validation_ns
        .saturating_add(coefficient_traversal_ns)
        .saturating_add(scalar_synthesis_ns);
    diagnostics.symbolic_validation_ns = symbolic_validation_ns;
    diagnostics.coefficient_traversal_ns = coefficient_traversal_ns;
    diagnostics.scalar_synthesis_ns = scalar_synthesis_ns;
    diagnostics.ordinary_emission_ns = ordinary_emission_ns;
    diagnostics.qp_pattern_planning_ns = qp_pattern_planning_ns;
    diagnostics.qp_workspace_planning_ns = qp_workspace_planning_ns;
    diagnostics.workspace_plan_ns = qp_workspace_planning_ns;
    diagnostics.emission_ns = ordinary_emission_ns;
    diagnostics.extraction_source_nodes = extraction_source_nodes;
    diagnostics.extraction_synthesized_nodes = extraction_synthesized_nodes;
    diagnostics.extraction_category_elements = extraction_category_elements;
    diagnostics.extraction_literal_constant_elements = extraction_literal_constant_elements;
    diagnostics.extraction_parameter_elements = extraction_parameter_elements;
    diagnostics.extraction_scalar_operations = extraction_scalar_operations;
    diagnostics.extraction_scalar_operation_categories = extraction_scalar_operation_categories;
    diagnostics.extraction_scalar_cache_hits = extraction_scalar_cache_hits;
    diagnostics.extraction_discarded_zero_terms = extraction_discarded_zero_terms;
    Ok(DirectQpBuild {
        module,
        diagnostics,
    })
}

fn align_up_workspace(value: usize, alignment: usize) -> Result<usize, CompileError> {
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(CompileError::InvalidField {
            field: "workspace",
            reason: "QP alignment must be a power of two",
        });
    }
    value
        .checked_add(alignment - 1)
        .map(|value| value & !(alignment - 1))
        .ok_or(CompileError::InvalidField {
            field: "workspace",
            reason: "QP workspace alignment overflow",
        })
}
/// Errors produced while lowering typed DAGs into validated bytecode.
#[derive(Debug, Error)]
pub enum CompileError {
    #[error("invalid field {field}: {reason}")]
    InvalidField {
        field: &'static str,
        reason: &'static str,
    },
    #[error("invalid QP source {context}: {reason}")]
    InvalidQpSource { context: String, reason: String },
    #[error("not implemented: {0}")]
    NotImplemented(String),
    #[error("bytecode validation or encoding failed: {0}")]
    Bytecode(#[from] coker_bytecode::BytecodeError),
    #[error("archive table {table} exceeds limit: actual {actual}, limit {limit}")]
    ArchiveTableLimit {
        diagnostics: Box<diagnostics::CompilerDiagnostics>,
        table: &'static str,
        actual: usize,
        limit: usize,
    },
    #[error("archive finalization failed: {error}")]
    Finalization {
        diagnostics: Box<diagnostics::CompilerDiagnostics>,
        #[source]
        error: Box<CompileError>,
    },
    #[error("nominal P validation failed: {0}")]
    NominalP(String),
}
