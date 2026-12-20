//! Primal direct-QP execution using the archived, allocation-free solver plan.

use super::*;
use coker_qp::{
    CanonicalQpProblem, CscMatrix, CscPattern, KktPlan, LdlSymbolic, Solver, Workspace,
};
use core::{mem::size_of, slice};

pub(super) unsafe fn f32_region<'a>(
    base: *mut u8,
    bytes: usize,
    offset: u32,
    len: u32,
) -> Result<&'a mut [f32], RuntimeError> {
    typed_region(base, bytes, offset, len)
}

unsafe fn u32_region<'a>(
    base: *mut u8,
    bytes: usize,
    offset: u32,
    len: u32,
) -> Result<&'a mut [u32], RuntimeError> {
    typed_region(base, bytes, offset, len)
}

unsafe fn typed_region<'a, T>(
    base: *mut u8,
    bytes: usize,
    offset: u32,
    len: u32,
) -> Result<&'a mut [T], RuntimeError> {
    let offset = offset as usize;
    let len = len as usize;
    let size = size_of::<T>();
    if size == 0
        || !len.is_multiple_of(size)
        || offset
            .checked_add(len)
            .filter(|&end| end <= bytes)
            .is_none()
        || !(base as usize + offset).is_multiple_of(core::mem::align_of::<T>())
    {
        return Err(RuntimeError::EmbeddedQpWorkspaceInvalid);
    }
    Ok(slice::from_raw_parts_mut(
        base.add(offset).cast::<T>(),
        len / size,
    ))
}

unsafe fn archived_u32(values: &rkyv::vec::ArchivedVec<rkyv::rend::u32_le>) -> &[u32] {
    // Archives are produced and consumed on the little-endian embedded ABI.
    slice::from_raw_parts(values.as_slice().as_ptr().cast::<u32>(), values.len())
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn apply_coefficients(
    layer: &coker_bytecode::ArchivedQpLayer,
    workspace: &[f32],
    frame: usize,
    p: &mut [f32],
    e: &mut [f32],
    g: &mut [f32],
    q: &mut [f32],
    d: &mut [f32],
    h: &mut [f32],
    r: &mut f32,
) -> Result<(), RuntimeError> {
    macro_rules! apply_stream {
        ($stream:expr, $target:expr) => {{
            for update in $stream.iter() {
                let source = frame
                    .checked_add(
                        update.source_workspace_offset.to_native() as usize / size_of::<f32>(),
                    )
                    .and_then(|v| v.checked_add(update.source_start.to_native() as usize))
                    .ok_or(RuntimeError::EmbeddedQpWorkspaceInvalid)?;
                let count = update.destinations.len();
                let values = workspace
                    .get(
                        source
                            ..source
                                .checked_add(count)
                                .ok_or(RuntimeError::EmbeddedQpWorkspaceInvalid)?,
                    )
                    .ok_or(RuntimeError::EmbeddedQpWorkspaceInvalid)?;
                let scale = update.scale.to_native() * f32::from(update.sign);
                for (value, destination) in values.iter().zip(update.destinations.iter()) {
                    let slot = $target
                        .get_mut(destination.to_native() as usize)
                        .ok_or(RuntimeError::EmbeddedQpWorkspaceInvalid)?;
                    let value = *value * scale;
                    if update.accumulate {
                        *slot += value;
                    } else {
                        *slot = value;
                    }
                }
            }
        }};
    }
    apply_stream!(layer.coefficients.updates.p, p);
    apply_stream!(layer.coefficients.updates.e, e);
    apply_stream!(layer.coefficients.updates.g, g);
    apply_stream!(layer.coefficients.updates.q, q);
    apply_stream!(layer.coefficients.updates.d, d);
    apply_stream!(layer.coefficients.updates.h, h);
    for update in layer.coefficients.updates.r.iter() {
        let source = frame
            .checked_add(update.source_workspace_offset.to_native() as usize / size_of::<f32>())
            .and_then(|v| v.checked_add(update.source_start.to_native() as usize))
            .ok_or(RuntimeError::EmbeddedQpWorkspaceInvalid)?;
        let values = workspace
            .get(
                source
                    ..source
                        .checked_add(update.destinations.len())
                        .ok_or(RuntimeError::EmbeddedQpWorkspaceInvalid)?,
            )
            .ok_or(RuntimeError::EmbeddedQpWorkspaceInvalid)?;
        let scale = update.scale.to_native() * f32::from(update.sign);
        for (value, destination) in values.iter().zip(update.destinations.iter()) {
            if destination.to_native() != 0 {
                return Err(RuntimeError::EmbeddedQpWorkspaceInvalid);
            }
            let value = *value * scale;
            if update.accumulate {
                *r += value;
            } else {
                *r = value;
            }
        }
    }
    Ok(())
}

/// Scale each canonical inequality row by its finite right-hand-side magnitude.
///
/// This preserves `Gx <= h`, while preventing the controller ABI's inactive
/// `±1e20` bounds from dominating the interior-point barrier initialization.
/// Coefficients are checked for finiteness before entry, and the validated archive
/// supplies the CSC row indices. Retained warm vectors are rebased from the
/// previous row coordinates before the solver consumes them.
pub(super) fn normalize_inequality_rows(
    values: &mut [f32],
    rhs: &mut [f32],
    indptr: &[u32],
    indices: &[u32],
    row_scales: &mut [f32],
    mut warm_state: Option<(&mut [f32], &mut [f32], &mut [f32])>,
) -> Result<(), RuntimeError> {
    if indptr.is_empty()
        || *indptr.last().unwrap() as usize != values.len()
        || indices.len() != values.len()
        || row_scales.len() != rhs.len()
    {
        return Err(RuntimeError::EmbeddedQpWorkspaceInvalid);
    }
    if let Some((slack, dual, inequality_y)) = warm_state.as_ref() {
        if slack.len() != rhs.len()
            || dual.len() != rhs.len()
            || inequality_y.len() != rhs.len()
            || row_scales
                .iter()
                .any(|scale| !scale.is_finite() || *scale <= 0.0)
        {
            return Err(RuntimeError::EmbeddedQpWorkspaceInvalid);
        }
    }
    for (row, bound) in rhs.iter_mut().enumerate() {
        let scale = bound.abs().max(1.0).recip();
        if let Some((slack, dual, inequality_y)) = warm_state.as_mut() {
            let previous = row_scales[row];
            slack[row] *= scale / previous;
            let dual_ratio = previous / scale;
            dual[row] *= dual_ratio;
            inequality_y[row] *= dual_ratio;
        }
        row_scales[row] = scale;
        if scale != 1.0 {
            *bound *= scale;
        }
    }
    for (value, &row) in values.iter_mut().zip(indices) {
        let scale = row_scales[row as usize];
        if scale != 1.0 {
            *value *= scale;
        }
    }
    Ok(())
}

/// Executes with a source read phase followed by a result write phase.
///
/// # Safety
/// The immutable validated layer supplies disjoint aligned state/arena/output
/// regions and disjoint typed arena subregions. Source is an initialized aligned
/// scalar frame, disjoint from state/arena; output may overlap source. Both raw
/// ranges must remain live and exclusively available for this call. No source
/// borrow escapes coefficient gathering, and no output borrow exists until that
/// gathering ends. State contains the shared POD identity/warm header followed
/// by one retained positive row scale per inequality.
pub(crate) unsafe fn execute_direct_layer_state(
    layer: &coker_bytecode::ArchivedQpLayer,
    state: *mut DirectQpState,
    source_workspace: *const [f32],
    frame: usize,
    solver_workspace: &mut [u8],
    output: *mut [f32],
    mut clock: Option<&mut dyn FnMut() -> u64>,
) -> Result<(QpSolveDiagnostics, QpExecutionTiming), RuntimeError> {
    let source_len = source_workspace.len();
    let source_workspace = source_workspace.cast::<f32>();
    let output_len = output.len();
    let output = output.cast::<f32>();
    if state.is_null() || source_workspace.is_null() || output.is_null() {
        return Err(RuntimeError::EmbeddedQpWorkspaceInvalid);
    }
    let state_ref = &mut *state;
    if state_ref.magic != u32::from_be_bytes(*b"QPST")
        || state_ref.warm_initialized > 1
        || state_ref.layer_addr != layer as *const _ as usize
        || state_ref.arena_addr != solver_workspace.as_mut_ptr() as usize
        || state_ref.arena_bytes != solver_workspace.len()
    {
        return Err(RuntimeError::EmbeddedQpWorkspaceInvalid);
    }
    let retained_initialized = state_ref.warm_initialized == 1;
    // Any early error or unsuccessful solve leaves the next entry cold.
    state_ref.warm_initialized = 0;
    let start = clock.as_deref_mut().map(|f| f());
    let n = layer.n.to_native() as usize;
    let plan = &layer.solver_plan;
    let settings = plan.parameters();
    let termination_tolerance = settings.termination_tolerance.to_native() as f32;
    let max_iterations = settings.max_iterations.to_native() as usize;
    let pmm_enabled = settings.pmm_enabled;
    let pmm = coker_qp::PmmSettings::new(
        settings.pmm_delta.to_native() as f32,
        settings.pmm_rho.to_native() as f32,
        settings.pmm_delta_min.to_native() as f32,
        settings.pmm_rho_min.to_native() as f32,
    )
    .map_err(|_| RuntimeError::EmbeddedQpWorkspaceInvalid)?;
    let ldl_pivot_tolerance = settings.ldl_pivot_tolerance.to_native() as f32;
    let warm_start = settings.warm_start;
    let p = plan.equality_count.to_native() as usize;
    let mi = plan.inequality_count.to_native() as usize;
    let required_state_bytes = DirectQpState::required_byte_len(plan.inequality_count.to_native())
        .ok_or(RuntimeError::EmbeddedQpWorkspaceInvalid)?;
    let row_scales = f32_region(
        state.cast::<u8>(),
        layer.state_region.byte_len.to_native() as usize,
        size_of::<DirectQpState>() as u32,
        required_state_bytes - size_of::<DirectQpState>() as u32,
    )?;
    if output_len != n + 1 {
        return Err(RuntimeError::Validation("QP output length mismatch"));
    }
    if plan.ldl_plan().e_pattern.nrows.to_native() as usize != p
        || plan.ldl_plan().g_pattern.nrows.to_native() as usize != mi
    {
        return Err(RuntimeError::EmbeddedQpWorkspaceInvalid);
    }
    let k = n
        .checked_add(p)
        .and_then(|v| v.checked_add(mi))
        .ok_or(RuntimeError::EmbeddedQpWorkspaceInvalid)?;
    let base = solver_workspace.as_mut_ptr();
    let bytes = solver_workspace.len();
    if plan.total_bytes.to_native() as usize != bytes
        || !bytes.is_multiple_of(size_of::<f32>())
        || frame > source_len
    {
        return Err(RuntimeError::EmbeddedQpWorkspaceInvalid);
    }

    let p = f32_region(
        base,
        bytes,
        plan.p_values_offset.to_native(),
        plan.p_values_len.to_native(),
    )?;
    let e = f32_region(
        base,
        bytes,
        plan.e_values_offset.to_native(),
        plan.e_values_len.to_native(),
    )?;
    let g = f32_region(
        base,
        bytes,
        plan.g_values_offset.to_native(),
        plan.g_values_len.to_native(),
    )?;
    let q = f32_region(
        base,
        bytes,
        plan.linear_offset.to_native(),
        plan.linear_len.to_native(),
    )?;
    let d = f32_region(
        base,
        bytes,
        plan.equality_rhs_offset.to_native(),
        plan.equality_rhs_len.to_native(),
    )?;
    let h = f32_region(
        base,
        bytes,
        plan.inequality_rhs_offset.to_native(),
        plan.inequality_rhs_len.to_native(),
    )?;
    if p.len() != layer.coefficients.p.len()
        || e.len() != layer.coefficients.e.len()
        || g.len() != layer.coefficients.g.len()
        || q.len() != layer.coefficients.q.len()
        || d.len() != layer.coefficients.d.len()
        || h.len() != layer.coefficients.h.len()
    {
        return Err(RuntimeError::EmbeddedQpWorkspaceInvalid);
    }
    for (dst, src) in p.iter_mut().zip(layer.coefficients.p.iter()) {
        *dst = src.to_native() as f32;
    }
    for (dst, src) in e.iter_mut().zip(layer.coefficients.e.iter()) {
        *dst = src.to_native() as f32;
    }
    for (dst, src) in g.iter_mut().zip(layer.coefficients.g.iter()) {
        *dst = src.to_native() as f32;
    }
    for (dst, src) in q.iter_mut().zip(layer.coefficients.q.iter()) {
        *dst = src.to_native() as f32;
    }
    for (dst, src) in d.iter_mut().zip(layer.coefficients.d.iter()) {
        *dst = src.to_native() as f32;
    }
    for (dst, src) in h.iter_mut().zip(layer.coefficients.h.iter()) {
        *dst = src.to_native() as f32;
    }
    let mut r = layer.coefficients.r.to_native() as f32;
    {
        // The only shared source reference is confined to numeric gathering.
        // In-frame output is still a raw pointer and cannot alias a reference.
        let source = slice::from_raw_parts(source_workspace, source_len);
        apply_coefficients(layer, source, frame, p, e, g, q, d, h, &mut r)?;
    }
    if !r.is_finite()
        || p.iter()
            .chain(e.iter())
            .chain(g.iter())
            .chain(q.iter())
            .chain(d.iter())
            .chain(h.iter())
            .any(|value| !value.is_finite())
    {
        slice::from_raw_parts_mut(output, output_len).fill(f32::NAN);
        let end = clock.as_deref_mut().map(|f| f());
        return Ok((
            QpSolveDiagnostics {
                status: QpSolveStatus::InvalidInput,
                iterations: 0,
                primal_residual: f32::INFINITY,
                dual_residual: f32::INFINITY,
                certificate: None,
            },
            QpExecutionTiming {
                numeric_update: start.zip(end).map_or(0, |(a, b)| b.saturating_sub(a)),
                solve: 0,
            },
        ));
    }
    if let Some(retained) = plan.retained.as_ref() {
        f32_region(
            base,
            bytes,
            retained.p_offset.to_native(),
            retained.p_len.to_native(),
        )?
        .copy_from_slice(p);
        f32_region(
            base,
            bytes,
            retained.e_offset.to_native(),
            retained.e_len.to_native(),
        )?
        .copy_from_slice(e);
        f32_region(
            base,
            bytes,
            retained.g_offset.to_native(),
            retained.g_len.to_native(),
        )?
        .copy_from_slice(g);
        f32_region(
            base,
            bytes,
            retained.linear_offset.to_native(),
            retained.linear_len.to_native(),
        )?
        .copy_from_slice(q);
        f32_region(
            base,
            bytes,
            retained.equality_rhs_offset.to_native(),
            retained.equality_rhs_len.to_native(),
        )?
        .copy_from_slice(d);
        f32_region(
            base,
            bytes,
            retained.inequality_rhs_offset.to_native(),
            retained.inequality_rhs_len.to_native(),
        )?
        .copy_from_slice(h);
        f32_region(
            base,
            bytes,
            retained.r_offset.to_native(),
            retained.r_len.to_native(),
        )?[0] = r;
    }
    let p_ptr = p.as_ptr();
    let q_ptr = q.as_ptr();
    let p_len = p.len();
    let q_len = q.len();

    let qp = plan.ldl_plan();
    let p_pattern = CscPattern::new(
        n,
        n,
        archived_u32(&qp.p_pattern.indptr),
        archived_u32(&qp.p_pattern.indices),
    );
    let e_pattern = CscPattern::new(
        plan.equality_count.to_native() as usize,
        n,
        archived_u32(&qp.e_pattern.indptr),
        archived_u32(&qp.e_pattern.indices),
    );
    let g_pattern = CscPattern::new(
        plan.inequality_count.to_native() as usize,
        n,
        archived_u32(&qp.g_pattern.indptr),
        archived_u32(&qp.g_pattern.indices),
    );
    let kkt_pattern = CscPattern::new(
        k,
        k,
        archived_u32(&qp.kkt_pattern.indptr),
        archived_u32(&qp.kkt_pattern.indices),
    );
    let symbolic = qp.symbolic_l();
    let symbolic = LdlSymbolic::with_ordered_permutation(
        archived_u32(&symbolic.etree),
        archived_u32(&symbolic.l_pattern.indptr),
        archived_u32(&plan.amd_permutation),
        archived_u32(&plan.amd_inverse),
        archived_u32(&qp.ordered_kkt_pattern.indptr),
        archived_u32(&qp.ordered_kkt_pattern.indices),
        archived_u32(&qp.ordered_kkt_source_slots),
    );

    let primal = f32_region(
        base,
        bytes,
        plan.primal_offset.to_native(),
        plan.primal_len.to_native(),
    )?;
    let dual = f32_region(
        base,
        bytes,
        plan.dual_offset.to_native(),
        plan.dual_len.to_native(),
    )?;
    let kkt_values = f32_region(
        base,
        bytes,
        plan.kkt_values_offset.to_native(),
        plan.kkt_values_len.to_native(),
    )?;
    let rhs = f32_region(
        base,
        bytes,
        plan.rhs_offset.to_native(),
        plan.rhs_len.to_native(),
    )?;
    let ldl_scratch = f32_region(
        base,
        bytes,
        plan.ldl_scratch_offset.to_native(),
        plan.ldl_scratch_len.to_native(),
    )?;
    let ldl_row_indices = u32_region(
        base,
        bytes,
        plan.ldl_row_indices_offset.to_native(),
        plan.ldl_row_indices_len.to_native(),
    )?;
    let ldl_values = f32_region(
        base,
        bytes,
        plan.ldl_values_offset.to_native(),
        plan.ldl_values_len.to_native(),
    )?;
    let ldl_d = f32_region(
        base,
        bytes,
        plan.ldl_d_offset.to_native(),
        plan.ldl_d_len.to_native(),
    )?;
    let ldl_work = f32_region(
        base,
        bytes,
        plan.ldl_work_offset.to_native(),
        plan.ldl_work_len.to_native(),
    )?;
    let ldl_pattern = u32_region(
        base,
        bytes,
        plan.ldl_pattern_offset.to_native(),
        plan.ldl_pattern_len.to_native(),
    )?;
    let ldl_flag = u32_region(
        base,
        bytes,
        plan.ldl_flag_offset.to_native(),
        plan.ldl_flag_len.to_native(),
    )?;
    let ldl_column_counts = u32_region(
        base,
        bytes,
        plan.ldl_column_counts_offset.to_native(),
        plan.ldl_column_counts_len.to_native(),
    )?;
    let x = f32_region(
        base,
        bytes,
        plan.x_offset.to_native(),
        plan.x_len.to_native(),
    )?;
    let y = f32_region(
        base,
        bytes,
        plan.y_offset.to_native(),
        plan.y_len.to_native(),
    )?;
    let z = f32_region(
        base,
        bytes,
        plan.z_offset.to_native(),
        plan.z_len.to_native(),
    )?;
    let s = f32_region(
        base,
        bytes,
        plan.s_offset.to_native(),
        plan.s_len.to_native(),
    )?;
    if y.len() != plan.equality_count.to_native() as usize + mi {
        return Err(RuntimeError::EmbeddedQpWorkspaceInvalid);
    }
    normalize_inequality_rows(
        g,
        h,
        archived_u32(&qp.g_pattern.indptr),
        archived_u32(&qp.g_pattern.indices),
        row_scales,
        (warm_start && retained_initialized).then_some((
            &mut *s,
            &mut *z,
            &mut y[plan.equality_count.to_native() as usize..],
        )),
    )?;
    let dz = f32_region(
        base,
        bytes,
        plan.dz_offset.to_native(),
        plan.dz_len.to_native(),
    )?;
    let ds = f32_region(
        base,
        bytes,
        plan.ds_offset.to_native(),
        plan.ds_len.to_native(),
    )?;
    let corrector = f32_region(
        base,
        bytes,
        plan.corrector_offset.to_native(),
        plan.corrector_len.to_native(),
    )?;
    let dy = f32_region(
        base,
        bytes,
        plan.dy_offset.to_native(),
        plan.dy_len.to_native(),
    )?;
    let predictor = f32_region(
        base,
        bytes,
        plan.predictor_offset.to_native(),
        plan.predictor_len.to_native(),
    )?;
    let primal_residual = f32_region(
        base,
        bytes,
        plan.primal_residual_offset.to_native(),
        plan.primal_residual_len.to_native(),
    )?;
    let dual_residual = f32_region(
        base,
        bytes,
        plan.dual_residual_offset.to_native(),
        plan.dual_residual_len.to_native(),
    )?;
    let equality_scratch = f32_region(
        base,
        bytes,
        plan.equality_scratch_offset.to_native(),
        plan.equality_scratch_len.to_native(),
    )?;
    let inequality_scratch = f32_region(
        base,
        bytes,
        plan.inequality_scratch_offset.to_native(),
        plan.inequality_scratch_len.to_native(),
    )?;
    let mut workspace = Workspace {
        primal,
        dual,
        kkt_values,
        rhs,
        ldl_scratch,
        ldl_row_indices,
        ldl_values,
        ldl_d,
        ldl_work,
        ldl_pattern,
        ldl_flag,
        ldl_column_counts,
        x,
        y,
        z,
        s,
        dy,
        dz,
        ds,
        predictor,
        corrector,
        primal_residual,
        dual_residual,
        equality_scratch,
        inequality_scratch,
    };
    let problem = CanonicalQpProblem {
        hessian: CscMatrix::new(p_pattern, p),
        linear: q,
        equalities: CscMatrix::new(e_pattern, e),
        inequalities: CscMatrix::new(g_pattern, g),
        equality_rhs: d,
        inequality_rhs: h,
    };
    let kkt_plan = KktPlan {
        pattern: kkt_pattern,
        symbolic,
        p_to_kkt: archived_u32(&qp.p_to_kkt),
        e_to_kkt: archived_u32(&qp.e_to_kkt),
        g_to_kkt: archived_u32(&qp.g_to_kkt),
        rho_to_kkt: archived_u32(&qp.rho_to_kkt),
    };
    // SAFETY: immutable artifact validation (or the explicit trusted binding
    // contract) proves canonical dimensions, CSC patterns, symbolic plan and maps.
    // Numeric coefficients were checked above; mutable bytes carry no setup enum.
    let setup_state = coker_qp::CanonicalSetupState::from_validated_plan(&problem, kkt_plan);
    let mut solver =
        Solver::setup_canonical_with_state(problem, kkt_plan, None, &mut workspace, setup_state)
            .map_err(|_| RuntimeError::EmbeddedQpWorkspaceInvalid)?;
    solver
        .set_parameters(termination_tolerance, max_iterations)
        .map_err(|_| RuntimeError::EmbeddedQpWorkspaceInvalid)?;
    solver
        .set_pmm_parameters(pmm)
        .map_err(|_| RuntimeError::EmbeddedQpWorkspaceInvalid)?;
    solver.set_pmm_enabled(pmm_enabled);
    solver
        .set_ldl_pivot_tolerance(ldl_pivot_tolerance)
        .map_err(|_| RuntimeError::EmbeddedQpWorkspaceInvalid)?;
    solver.set_warm_start(warm_start);
    solver.set_retained_warm_state(retained_initialized);
    let solve_start = clock.as_deref_mut().map(|f| f());
    #[cfg(feature = "test-support")]
    let report = solver.solve_with_entry_observer(&mut workspace, |x, y, z, actual_warm| {
        super::test_support::observe(
            layer as *const _ as usize,
            x,
            &y[..plan.equality_count.to_native() as usize],
            z,
            actual_warm,
        );
    });
    #[cfg(not(feature = "test-support"))]
    let report = solver.solve(&mut workspace);
    state_ref.warm_initialized = u32::from(report.status == QpSolveStatus::Solved && warm_start);
    let solve_end = clock.map(|f| f());
    // The source read borrow ended before the solve and result materialization.
    let outputs = slice::from_raw_parts_mut(output, output_len);
    outputs[1..].copy_from_slice(workspace.primal);
    let p = slice::from_raw_parts(p_ptr, p_len);
    let q = slice::from_raw_parts(q_ptr, q_len);
    let mut objective = r + q
        .iter()
        .zip(workspace.primal.iter())
        .map(|(q, x)| q * x)
        .sum::<f32>();
    #[allow(clippy::needless_range_loop)]
    for column in 0..n {
        let begin = qp.p_pattern.indptr[column].to_native() as usize;
        let end = qp.p_pattern.indptr[column + 1].to_native() as usize;
        for slot in begin..end {
            let row = qp.p_pattern.indices[slot].to_native() as usize;
            let term = p[slot] * workspace.primal[row] * workspace.primal[column];
            objective += if row == column { 0.5 * term } else { term };
        }
    }
    outputs[0] = objective;
    Ok((
        QpSolveDiagnostics {
            status: report.status,
            iterations: report.iterations as i32,
            primal_residual: report.primal_residual,
            dual_residual: report.dual_residual,
            certificate: report.certificate,
        },
        QpExecutionTiming {
            numeric_update: start
                .zip(solve_start)
                .map_or(0, |(a, b)| b.saturating_sub(a)),
            solve: solve_start
                .zip(solve_end)
                .map_or(0, |(a, b)| b.saturating_sub(a)),
        },
    ))
}
