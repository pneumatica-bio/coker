//! Lowering of supported typed DAG nodes into mapped bilinear archive tables.

/// Ingestion stage: reverse-frontier source collection into a packed typed DAG.
mod layer_model;
/// Layer-building stage: symbolic degree-two lowering into archive layers.
mod layers;
/// Planning stage: reachability, liveness, and materialization boundaries.
mod planner;
/// Serialization stage: final archive encoding and artifact measurements.
pub mod serialization;

pub use layer_model::{LayerModelBuilder, SourceBoundary, SourceNode};
pub use layers::emit_canonical_module;
pub(crate) use layers::emit_canonical_module_with_appended_io;
pub use serialization::finalize_emitted_model;

/// Emits a complete mapped module with compiler-side measurements.
///
/// This boundary is compiler-only. Runtime execution receives only the
/// finalized archive and never observes these counters.
pub fn emit_bilinear_module_profiled(
    dags: &[crate::typed_dag::TypedDag],
) -> Result<crate::diagnostics::EmittedModel, crate::CompileError> {
    let started = std::time::Instant::now();
    let module = emit_canonical_module(dags)?;
    let emission_ns = crate::elapsed_ns(started);
    let mut diagnostics = crate::diagnostics::CompilerDiagnostics::from_module(
        &module,
        dags.iter().map(|dag| dag.operations.len()).sum(),
        0,
    );
    diagnostics.emission_ns = emission_ns;
    diagnostics.ordinary_emission_ns = emission_ns;
    Ok(crate::diagnostics::EmittedModel {
        module,
        diagnostics,
    })
}
