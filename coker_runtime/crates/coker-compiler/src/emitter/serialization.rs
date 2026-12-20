//! Final serialization of emitted modules into mapped compiler artifacts.

use crate::{diagnostics, CompileError, CompiledArtifact};

/// Finalizes emitted tables and records serialization measurements.
pub fn finalize_emitted_model(
    emitted: diagnostics::EmittedModel,
) -> Result<(CompiledArtifact, diagnostics::CompilerDiagnostics), CompileError> {
    let diagnostics::EmittedModel {
        module,
        diagnostics,
    } = emitted;
    let started = std::time::Instant::now();
    let mut diagnostics = Some(diagnostics);
    let artifact = CompiledArtifact::finalize(module).map_err(|error| {
        let mut diagnostics = diagnostics.take().expect("diagnostics available once");
        let finalization_ns = crate::elapsed_ns(started);
        diagnostics.finalization_ns = finalization_ns;
        diagnostics.archive_finalization_ns = finalization_ns;
        CompileError::Finalization {
            diagnostics: Box::new(diagnostics),
            error: Box::new(CompileError::Bytecode(error)),
        }
    })?;
    let mut diagnostics = diagnostics.expect("diagnostics available after successful finalization");
    let finalization_ns = crate::elapsed_ns(started);
    diagnostics.finalization_ns = finalization_ns;
    diagnostics.archive_finalization_ns = finalization_ns;
    diagnostics.archive_bytes = artifact.as_bytes().len();
    Ok((artifact, diagnostics))
}
