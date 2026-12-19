use crate::{EmbeddedCscPattern, EmbeddedQpSettings, QpSolverPlan};
use alloc::vec::Vec;
use rkyv::{Archive, Deserialize, Serialize};

/// Which QP numeric vector receives a mutable coefficient segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Archive, Serialize, Deserialize)]
pub enum QpCoefficientTarget {
    /// Upper-triangular P matrix values in CSC order.
    P,
    /// Linear objective vector.
    Q,
    /// Equality matrix values in CSC order.
    E,
    /// Upper-inequality matrix values in CSC order.
    G,
    /// Equality right-hand side.
    D,
    /// Upper-inequality right-hand side.
    H,
    /// Objective constant, applied once to the reported minimum cost.
    R,
}

/// A byte range reserved in the caller-owned module workspace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Archive, Serialize, Deserialize)]
pub struct QpWorkspaceRegion {
    /// Offset from the beginning of module workspace, in bytes.
    pub byte_offset: u32,
    /// Region length, in bytes.
    pub byte_len: u32,
}
/// Copies one canonical QP result scalar into a callee's local frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Archive, Serialize, Deserialize)]
pub struct QpOutputBinding {
    /// Scalar offset in the physical `[minimum_cost, decision...]` result buffer.
    pub source_offset: u32,
    /// Scalar offset in the owning program's local frame.
    pub destination_offset: u32,
}

/// Mutable coefficient segment populated by ordinary mapping layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Archive, Serialize, Deserialize)]
pub struct QpMutableCoefficient {
    /// Destination QP vector.
    pub target: QpCoefficientTarget,
    /// Offset into the module scalar workspace, in bytes.
    pub workspace_offset: u32,
    /// Number of scalar values in this destination.
    pub length: u32,
}

/// One prevalidated source-to-canonical numeric update.
///
/// Destinations are canonical CSC/vector slots in source order. The runtime
/// never interprets physical row provenance or performs sparse searches.
#[derive(Debug, Clone, PartialEq, Archive, Serialize, Deserialize)]
pub struct QpCanonicalUpdate {
    /// Byte offset of the source stream in the owning workspace.
    pub source_workspace_offset: u32,
    /// First scalar in the source stream.
    pub source_start: u32,
    /// Canonical destination slots, in source order.
    pub destinations: Vec<u32>,
    /// Multiplicative scale applied to each source value.
    pub scale: f32,
    /// Either `1` or `-1`.
    pub sign: i8,
    /// Add to the destination instead of replacing it.
    pub accumulate: bool,
}

/// Canonical coefficient streams grouped by destination buffer.
#[derive(Debug, Clone, PartialEq, Archive, Serialize, Deserialize)]
pub struct QpCanonicalUpdates {
    pub p: Vec<QpCanonicalUpdate>,
    pub e: Vec<QpCanonicalUpdate>,
    pub g: Vec<QpCanonicalUpdate>,
    pub q: Vec<QpCanonicalUpdate>,
    pub d: Vec<QpCanonicalUpdate>,
    pub h: Vec<QpCanonicalUpdate>,
    pub r: Vec<QpCanonicalUpdate>,
}
/// Fixed or mutable numeric data consumed by a direct QP solve.
#[derive(Debug, Clone, PartialEq, Archive, Serialize, Deserialize)]
pub struct QpCoefficients {
    pub p: Vec<f64>,
    pub q: Vec<f64>,
    /// Equality matrix values in CSC order.
    pub e: Vec<f64>,
    /// Upper-inequality matrix values in CSC order.
    pub g: Vec<f64>,
    /// Canonical right-hand side for `E x = d`.
    pub d: Vec<f64>,
    /// Canonical right-hand side for `G x <= h`.
    pub h: Vec<f64>,
    pub r: f64,
    pub mutable: Vec<QpMutableCoefficient>,
    /// Source updates fully expanded into canonical destination slots.
    pub updates: QpCanonicalUpdates,
}
impl QpCoefficients {
    /// Validates canonical update streams against solver storage and workspace.
    pub fn validate(
        &self,
        p_len: usize,
        n: usize,
        m: usize,
        workspace_bytes: usize,
    ) -> Result<(), &'static str> {
        let targets = [
            (&self.updates.p, p_len),
            (&self.updates.e, self.e.len()),
            (&self.updates.g, self.g.len()),
            (&self.updates.q, n),
            (&self.updates.d, m),
            (&self.updates.h, m),
        ];
        for (stream, destination_len) in targets {
            let mut replaced = Vec::new();
            for update in stream {
                if (update.sign != 1 && update.sign != -1) || !update.scale.is_finite() {
                    return Err("QP canonical update sign or scale is invalid");
                }
                if update.source_workspace_offset % 4 != 0 {
                    return Err("QP canonical source offset is not scalar aligned");
                }
                let source_end = (update.source_start as usize)
                    .checked_add(update.destinations.len())
                    .and_then(|end| end.checked_mul(4))
                    .and_then(|end| (update.source_workspace_offset as usize).checked_add(end))
                    .ok_or("QP canonical source range overflows")?;
                if source_end > workspace_bytes {
                    return Err("QP canonical source range exceeds workspace");
                }
                for &slot in &update.destinations {
                    if slot as usize >= destination_len {
                        return Err("QP canonical destination exceeds storage");
                    }
                    if !update.accumulate && replaced.contains(&slot) {
                        return Err("QP canonical update overwrites a repeated destination");
                    }
                    if !update.accumulate {
                        replaced.push(slot);
                    }
                }
            }
        }
        Ok(())
    }
}

/// Canonical direct quadratic-program layer.
///
/// The record contains only immutable solver configuration and workspace
/// requirements. Solver state, warm starts, coefficient values, and the result
/// vector are stored in the caller-provided module workspace at the declared
/// coefficient, output, state, and arena regions; no evaluator executable or
/// call indirection is involved.
#[derive(Debug, Clone, PartialEq, Archive, Serialize, Deserialize)]
pub struct QpLayer {
    pub n: u32,
    pub m: u32,
    pub p_pattern: EmbeddedCscPattern,
    pub e_pattern: EmbeddedCscPattern,
    pub g_pattern: EmbeddedCscPattern,
    pub parameters: EmbeddedQpSettings,
    /// Immutable symbolic factorization and fixed workspace plan for the selected solver.
    pub solver_plan: QpSolverPlan,
    pub coefficients: QpCoefficients,
    /// Region reserved for mutable coefficient scalar values.
    pub coefficient_region: QpWorkspaceRegion,
    /// Region reserved for the physical canonical QP result buffer,
    /// `[minimum_cost, decision...]`. This storage order is independent of
    /// the public output selection recorded in `direct_output_nodes`.
    pub output_region: QpWorkspaceRegion,
    /// Region reserved for this QP's persistent solver state.
    pub state_region: QpWorkspaceRegion,
    /// Region reserved for this QP's embedded QP arena.
    pub solver_region: QpWorkspaceRegion,
    /// Frame-relative base of the canonical result buffer in the owning
    /// program. Unlike `output_region`, this offset is not rebased into the
    /// module's persistent QP workspace.
    pub output_frame_offset: u32,
    /// Materializes selected canonical results into the owning program's local
    /// frame so ordinary `Evaluate` output handling can remain frame-relative.
    pub public_output_bindings: Vec<QpOutputBinding>,
    /// Source DAG node IDs for the requested public output positions, in
    /// requested order. The selection may be cost-only, decision-only, or
    /// reordered; it need not follow the physical canonical result order. An
    /// empty vector denotes legacy metadata.
    pub direct_output_nodes: Vec<u32>,
    /// Index into autodiff QP derivative metadata, present only in autodiff archives.
    pub derivative_plan_index: Option<u16>,
}

impl QpLayer {
    /// Constructs a direct layer from immutable QP configuration and regions.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n: u32,
        m: u32,
        p_pattern: EmbeddedCscPattern,
        e_pattern: EmbeddedCscPattern,
        g_pattern: EmbeddedCscPattern,
        settings: EmbeddedQpSettings,
        solver_plan: QpSolverPlan,
        coefficients: QpCoefficients,
        coefficient_region: QpWorkspaceRegion,
        output_region: QpWorkspaceRegion,
        state_region: QpWorkspaceRegion,
        solver_region: QpWorkspaceRegion,
    ) -> Self {
        Self {
            n,
            m,
            p_pattern,
            e_pattern,
            g_pattern,
            parameters: settings,
            solver_plan,
            coefficients,
            coefficient_region,
            output_region,
            state_region,
            solver_region,
            output_frame_offset: 0,
            public_output_bindings: Vec::new(),
            direct_output_nodes: Vec::new(),
            derivative_plan_index: None,
        }
    }
}

impl QpLayer {
    /// Number of scalars emitted by this layer (`cost` plus all decisions).
    pub const fn output_len(&self) -> u32 {
        self.n + 1
    }
}
