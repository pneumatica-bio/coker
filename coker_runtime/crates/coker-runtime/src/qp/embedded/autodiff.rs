//! Direct-QP forward and reverse derivative execution.

#[cfg(feature = "autodiff")]
use super::*;
#[cfg(feature = "autodiff")]
use core::{mem::size_of, slice};
/// Evaluates one QP's directional KKT system using the solved primal/dual state.
#[cfg(feature = "autodiff")]
unsafe fn autodiff_region<'a>(
    workspace_base: *mut u8,
    region: &coker_bytecode::ArchivedAutodiffMemoryRegion,
) -> Result<&'a mut [f32], RuntimeError> {
    let offset = region.byte_offset.to_native() as usize;
    let len = region.byte_len.to_native() as usize;
    if !len.is_multiple_of(size_of::<f32>()) {
        return Err(RuntimeError::EmbeddedQpWorkspaceInvalid);
    }
    Ok(slice::from_raw_parts_mut(
        workspace_base.add(offset).cast::<f32>(),
        len / size_of::<f32>(),
    ))
}

#[cfg(feature = "autodiff")]
struct RetainedQp<'a> {
    p: &'a [f32],
    e: &'a [f32],
    g: &'a [f32],
    q: &'a [f32],
    d: &'a [f32],
    h: &'a [f32],
    x: &'a [f32],
    y: &'a [f32],
}

#[cfg(feature = "autodiff")]
impl<'a> RetainedQp<'a> {
    fn from_tape(
        layer: &coker_bytecode::ArchivedQpLayer,
        values: &'a [f32],
    ) -> Result<Self, RuntimeError> {
        let mut cursor = 0usize;
        let mut take = |len: usize| {
            let end = cursor
                .checked_add(len)
                .ok_or(RuntimeError::EmbeddedQpWorkspaceInvalid)?;
            let result = values
                .get(cursor..end)
                .ok_or(RuntimeError::EmbeddedQpWorkspaceInvalid)?;
            cursor = end;
            Ok::<_, RuntimeError>(result)
        };
        let p = take(layer.coefficients.p.len())?;
        let e = take(layer.coefficients.e.len())?;
        let g = take(layer.coefficients.g.len())?;
        let q = take(layer.n.to_native() as usize)?;
        let d = take(layer.coefficients.d.len())?;
        let h = take(layer.coefficients.h.len())?;
        take(1)?; // The constant is differentiated by its coefficient stream.
        let x = take(layer.n.to_native() as usize)?;
        let y = take(layer.coefficients.d.len() + layer.coefficients.h.len())?;
        if cursor != values.len() {
            return Err(RuntimeError::EmbeddedQpWorkspaceInvalid);
        }
        Ok(Self {
            p,
            e,
            g,
            q,
            d,
            h,
            x,
            y,
        })
    }
}
#[cfg(feature = "autodiff")]
pub(crate) struct DirectLayerJvpContext<'a> {
    pub(crate) layer: &'a coker_bytecode::ArchivedQpLayer,
    pub(crate) plan: &'a coker_bytecode::ArchivedQpDerivativePlan,
    pub(crate) scratch: &'a coker_bytecode::ArchivedQpDerivativeScratchLayout,

    pub(crate) retained_primal: &'a [f32],
    pub(crate) tangent_frame: &'a mut [f32],
    pub(crate) frame_base: usize,
    pub(crate) tangent_output: usize,
    pub(crate) output_len: usize,
    pub(crate) workspace_base: *mut u8,
}
#[cfg(feature = "autodiff")]
pub(crate) unsafe fn execute_direct_layer_jvp(
    context: DirectLayerJvpContext<'_>,
) -> Result<f32, RuntimeError> {
    let DirectLayerJvpContext {
        layer,
        plan,
        scratch,

        retained_primal,
        tangent_frame,
        frame_base,
        tangent_output,
        output_len,
        workspace_base,
    } = context;
    let layout = scratch;
    let n = layer.n.to_native() as usize;
    let RetainedQp {
        p: p_x,
        e: e_x,
        g: g_x,
        q,
        d: l,
        h: u,
        x,
        y,
    } = RetainedQp::from_tape(layer, retained_primal)?;
    let dp = autodiff_region(workspace_base, &layout.dp)?;
    let dq = autodiff_region(workspace_base, &layout.dq)?;
    let de = autodiff_region(workspace_base, &layout.de)?;
    let dg = autodiff_region(workspace_base, &layout.dg)?;
    let dd = autodiff_region(workspace_base, &layout.dd)?;
    let dh = autodiff_region(workspace_base, &layout.dh)?;
    let dr = autodiff_region(workspace_base, &layout.dr)?;
    dp.fill(0.0);
    dq.fill(0.0);
    de.fill(0.0);
    dg.fill(0.0);
    dd.fill(0.0);
    dh.fill(0.0);
    dr.fill(0.0);
    macro_rules! differentiate_stream {
        ($stream:expr, $target:expr) => {{
            for update in $stream.iter() {
                let source = frame_base
                    .checked_add(
                        update.source_workspace_offset.to_native() as usize / size_of::<f32>(),
                    )
                    .and_then(|v| v.checked_add(update.source_start.to_native() as usize))
                    .ok_or(RuntimeError::EmbeddedQpWorkspaceInvalid)?;
                let values = tangent_frame
                    .get(
                        source
                            ..source
                                .checked_add(update.destinations.len())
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
    differentiate_stream!(layer.coefficients.updates.p, dp);
    differentiate_stream!(layer.coefficients.updates.q, dq);
    differentiate_stream!(layer.coefficients.updates.e, de);
    differentiate_stream!(layer.coefficients.updates.g, dg);
    differentiate_stream!(layer.coefficients.updates.d, dd);
    differentiate_stream!(layer.coefficients.updates.h, dh);
    for update in layer.coefficients.updates.r.iter() {
        let source = frame_base
            .checked_add(update.source_workspace_offset.to_native() as usize / size_of::<f32>())
            .and_then(|v| v.checked_add(update.source_start.to_native() as usize))
            .ok_or(RuntimeError::EmbeddedQpWorkspaceInvalid)?;
        let values = tangent_frame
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
            if update.accumulate {
                dr[0] += *value * scale;
            } else {
                dr[0] = *value * scale;
            }
        }
    }
    let kkt = autodiff_region(workspace_base, &layout.kkt_matrix)?;
    let rhs = autodiff_region(workspace_base, &layout.rhs)?;
    let active_rows = autodiff_region(workspace_base, &layout.active_rows)?;
    let active_rows = slice::from_raw_parts_mut(
        active_rows.as_mut_ptr().cast::<usize>(),
        core::mem::size_of_val(active_rows) / size_of::<usize>(),
    );
    let active_index = autodiff_region(workspace_base, &layout.active_index)?;
    let active_index = slice::from_raw_parts_mut(
        active_index.as_mut_ptr().cast::<usize>(),
        core::mem::size_of_val(active_index) / size_of::<usize>(),
    );
    let ax = autodiff_region(workspace_base, &layout.ax)?;
    let px = autodiff_region(workspace_base, &layout.px)?;
    let p_indptr = slice::from_raw_parts(
        layer.p_pattern.indptr.as_ptr().cast::<u32>(),
        layer.p_pattern.indptr.len(),
    );
    let p_indices = slice::from_raw_parts(
        layer.p_pattern.indices.as_ptr().cast::<u32>(),
        layer.p_pattern.indices.len(),
    );
    let e_indptr = slice::from_raw_parts(
        layer.e_pattern.indptr.as_ptr().cast::<u32>(),
        layer.e_pattern.indptr.len(),
    );
    let e_indices = slice::from_raw_parts(
        layer.e_pattern.indices.as_ptr().cast::<u32>(),
        layer.e_pattern.indices.len(),
    );
    let g_indptr = slice::from_raw_parts(
        layer.g_pattern.indptr.as_ptr().cast::<u32>(),
        layer.g_pattern.indptr.len(),
    );
    let g_indices = slice::from_raw_parts(
        layer.g_pattern.indices.as_ptr().cast::<u32>(),
        layer.g_pattern.indices.len(),
    );
    let dx = tangent_frame
        .get_mut(
            tangent_output
                ..tangent_output
                    .checked_add(output_len)
                    .ok_or(RuntimeError::EmbeddedQpWorkspaceInvalid)?,
        )
        .ok_or(RuntimeError::EmbeddedQpWorkspaceInvalid)?;
    let mut dobj = 0.0;
    super::solve_active_set_jvp(
        super::ActiveSetQp {
            n,
            equality_count: layer.coefficients.d.len(),
            mi: layer.coefficients.h.len(),
            p_indptr,
            p_indices,
            p: p_x,
            q,
            e_indptr,
            e_indices,
            e: e_x,
            g_indptr,
            g_indices,
            g: g_x,
            x,
            y,
            d: l,
            h: u,
            active_tolerance: plan.active_tolerance.to_native(),
            pivot_tolerance: plan.pivot_tolerance.to_native(),
        },
        super::QpJvpDirection {
            dp,
            dq,
            de,
            dg,
            dd,
            dh,
            dr: dr[0],
        },
        super::QpDerivativeScratch {
            kkt,
            rhs,
            active_rows,
            active_index,
            ax,
            px,
        },
        super::QpJvpOutput {
            dx: &mut dx[1..],
            dobj: &mut dobj,
        },
    )?;
    *dx.first_mut()
        .ok_or(RuntimeError::EmbeddedQpWorkspaceInvalid)? = dobj;
    Ok(dobj)
}
#[cfg(feature = "autodiff")]
/// Inputs and outputs for one analytic reverse pass through a direct QP layer.
/// The primal frame must contain the retained forward evaluation; the adjoint
/// frame is both the source of output cotangents and the destination for
/// coefficient-source cotangents.
pub(crate) struct DirectLayerVjpContext<'a> {
    pub(crate) layer: &'a coker_bytecode::ArchivedQpLayer,
    pub(crate) plan: &'a coker_bytecode::ArchivedQpDerivativePlan,
    pub(crate) scratch: &'a coker_bytecode::ArchivedQpDerivativeScratchLayout,
    pub(crate) retained_primal: &'a [f32],
    pub(crate) adjoint_frame: &'a mut [f32],
    pub(crate) frame_base: usize,
    /// Absolute scalar index of the physical canonical output region.
    pub(crate) adjoint_output: usize,
    pub(crate) output_len: usize,
    pub(crate) workspace_base: *mut u8,
}

#[cfg(feature = "autodiff")]
pub(crate) unsafe fn execute_direct_layer_vjp(
    context: DirectLayerVjpContext<'_>,
) -> Result<(), RuntimeError> {
    let DirectLayerVjpContext {
        layer,
        plan,
        scratch,
        adjoint_frame,
        retained_primal,
        frame_base,
        adjoint_output,
        output_len,
        workspace_base,
    } = context;
    let n = layer.n.to_native() as usize;
    let layout = scratch;
    let RetainedQp {
        p: p_x,
        e: e_x,
        g: g_x,
        q,
        d: l,
        h: u,
        x,
        y,
    } = RetainedQp::from_tape(layer, retained_primal)?;
    let gp = autodiff_region(workspace_base, &layout.dp)?;
    let gq = autodiff_region(workspace_base, &layout.dq)?;
    let ga = autodiff_region(workspace_base, &layout.de)?;
    let gg = autodiff_region(workspace_base, &layout.dg)?;
    let gl = autodiff_region(workspace_base, &layout.dd)?;
    let gu = autodiff_region(workspace_base, &layout.dh)?;
    let gr = autodiff_region(workspace_base, &layout.dr)?;
    gp.fill(0.0);
    gq.fill(0.0);
    ga.fill(0.0);
    gg.fill(0.0);
    gl.fill(0.0);
    gu.fill(0.0);
    gr.fill(0.0);
    let out = adjoint_frame
        .get(adjoint_output..)
        .and_then(|v| v.get(..output_len))
        .ok_or(RuntimeError::EmbeddedQpWorkspaceInvalid)?;
    let objective_adjoint = *out
        .first()
        .ok_or(RuntimeError::EmbeddedQpWorkspaceInvalid)?;
    let x_adjoint = out
        .get(1..n + 1)
        .ok_or(RuntimeError::EmbeddedQpWorkspaceInvalid)?;
    let p_indptr = slice::from_raw_parts(
        layer.p_pattern.indptr.as_ptr().cast::<u32>(),
        layer.p_pattern.indptr.len(),
    );
    let p_indices = slice::from_raw_parts(
        layer.p_pattern.indices.as_ptr().cast::<u32>(),
        layer.p_pattern.indices.len(),
    );
    let e_indptr = slice::from_raw_parts(
        layer.e_pattern.indptr.as_ptr().cast::<u32>(),
        layer.e_pattern.indptr.len(),
    );
    let e_indices = slice::from_raw_parts(
        layer.e_pattern.indices.as_ptr().cast::<u32>(),
        layer.e_pattern.indices.len(),
    );
    let g_indptr = slice::from_raw_parts(
        layer.g_pattern.indptr.as_ptr().cast::<u32>(),
        layer.g_pattern.indptr.len(),
    );
    let g_indices = slice::from_raw_parts(
        layer.g_pattern.indices.as_ptr().cast::<u32>(),
        layer.g_pattern.indices.len(),
    );
    let kkt = autodiff_region(workspace_base, &layout.kkt_matrix)?;
    let rhs = autodiff_region(workspace_base, &layout.rhs)?;
    let active_rows = autodiff_region(workspace_base, &layout.active_rows)?;
    let active_rows = slice::from_raw_parts_mut(
        active_rows.as_mut_ptr().cast::<usize>(),
        size_of_val(active_rows) / size_of::<usize>(),
    );
    let active_index = autodiff_region(workspace_base, &layout.active_index)?;
    let active_index = slice::from_raw_parts_mut(
        active_index.as_mut_ptr().cast::<usize>(),
        size_of_val(active_index) / size_of::<usize>(),
    );
    let ax = autodiff_region(workspace_base, &layout.ax)?;
    let px = autodiff_region(workspace_base, &layout.px)?;
    let gr0 = gr
        .first_mut()
        .ok_or(RuntimeError::EmbeddedQpWorkspaceInvalid)?;
    super::solve_active_set_vjp(
        super::ActiveSetQp {
            n,
            equality_count: layer.coefficients.d.len(),
            mi: layer.coefficients.h.len(),
            p_indptr,
            p_indices,
            p: p_x,
            q,
            e_indptr,
            e_indices,
            e: e_x,
            g_indptr,
            g_indices,
            g: g_x,
            x,
            y,
            d: l,
            h: u,
            active_tolerance: plan.active_tolerance.to_native(),
            pivot_tolerance: plan.pivot_tolerance.to_native(),
        },
        super::QpVjpCotangent {
            objective: objective_adjoint,
            x: x_adjoint,
        },
        super::QpDerivativeScratch {
            kkt,
            rhs,
            active_rows,
            active_index,
            ax,
            px,
        },
        super::QpParameterCotangent {
            p: gp,
            q: gq,
            e: ga,
            g: gg,
            d: gl,
            h: gu,
            r: gr0,
        },
    )?;
    // Coefficient sources may reuse the physical output slots. Consume their
    // output cotangents before adding the coefficient-source contributions.
    adjoint_frame[adjoint_output..adjoint_output + output_len].fill(0.0);
    macro_rules! adjoint_stream {
        ($stream:expr, $gradient:expr) => {{
            for update in $stream.iter().rev() {
                let source = frame_base
                    .checked_add(
                        update.source_workspace_offset.to_native() as usize / size_of::<f32>(),
                    )
                    .and_then(|v| v.checked_add(update.source_start.to_native() as usize))
                    .ok_or(RuntimeError::EmbeddedQpWorkspaceInvalid)?;
                for (index, destination) in update.destinations.iter().enumerate().rev() {
                    let grad = $gradient
                        .get_mut(destination.to_native() as usize)
                        .ok_or(RuntimeError::EmbeddedQpWorkspaceInvalid)?;
                    let slot = adjoint_frame
                        .get_mut(source + index)
                        .ok_or(RuntimeError::EmbeddedQpWorkspaceInvalid)?;
                    *slot += *grad * update.scale.to_native() * f32::from(update.sign);
                    if !update.accumulate {
                        *grad = 0.0;
                    }
                }
            }
        }};
    }
    adjoint_stream!(layer.coefficients.updates.p, gp);
    adjoint_stream!(layer.coefficients.updates.q, gq);
    adjoint_stream!(layer.coefficients.updates.e, ga);
    adjoint_stream!(layer.coefficients.updates.g, gg);
    adjoint_stream!(layer.coefficients.updates.d, gl);
    adjoint_stream!(layer.coefficients.updates.h, gu);
    for update in layer.coefficients.updates.r.iter().rev() {
        let source = frame_base
            .checked_add(update.source_workspace_offset.to_native() as usize / size_of::<f32>())
            .and_then(|v| v.checked_add(update.source_start.to_native() as usize))
            .ok_or(RuntimeError::EmbeddedQpWorkspaceInvalid)?;
        for (index, destination) in update.destinations.iter().enumerate().rev() {
            let grad = gr
                .get_mut(destination.to_native() as usize)
                .ok_or(RuntimeError::EmbeddedQpWorkspaceInvalid)?;
            let slot = adjoint_frame
                .get_mut(source + index)
                .ok_or(RuntimeError::EmbeddedQpWorkspaceInvalid)?;
            *slot += *grad * update.scale.to_native() * f32::from(update.sign);
            if !update.accumulate {
                *grad = 0.0;
            }
        }
    }
    Ok(())
}
