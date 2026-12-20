//! Forward-mode propagation through bytecode layers.

use super::*;
struct BilinearJvpContext<'a> {
    primal: &'a mut [f32],
    tangent: &'a mut [f32],
    base: usize,
    io: usize,
    out: usize,
    olen: usize,
    terms: &'a coker_bytecode::ArchivedBilinearTerms,
    residual: bool,
    old: Option<&'a [f32]>,
}

#[cfg(feature = "autodiff")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn jvp_program(
    archive: &ArchivedBytecodeModule,
    function_id: u16,
    primal: &mut [f32],
    tangent: &mut [f32],
    frame_base: usize,
    layout: &coker_bytecode::ArchivedAutodiffLayout,
    workspace_base: *mut u8,
    tape: &[f32],
    tape_cursor: &mut usize,
) -> Result<(), ExecuteError> {
    let program = archive
        .program(function_id)
        .ok_or(ExecuteError::WorkspaceExhausted)?;
    let frame_len = program.local_scalar_slots.to_native() as usize;
    if primal.get(frame_base..frame_base + frame_len).is_none()
        || tangent.get(frame_base..frame_base + frame_len).is_none()
    {
        return Err(ExecuteError::WorkspaceExhausted);
    }
    let tape_start = *tape_cursor;
    let tape_end = take_program_header(tape, tape_cursor)?;
    let tape = &tape[..tape_end];
    let final_frame_start = tape_end
        .checked_sub(frame_len)
        .filter(|&start| start >= *tape_cursor)
        .ok_or(ExecuteError::AutodiffWorkspaceUnavailable)?;
    let final_frame = &tape[final_frame_start..tape_end];
    primal[frame_base..frame_base + frame_len].copy_from_slice(final_frame);
    let mut undo_cursor = tape_end;
    undo_program(
        archive,
        function_id,
        frame_base,
        primal,
        tape,
        &mut undo_cursor,
    )?;
    if undo_cursor != tape_start {
        return Err(ExecuteError::AutodiffWorkspaceUnavailable);
    }
    for layer in program.intermediate_layers() {
        let old = if let Some((_, len)) = ordinary_write_target(layer) {
            Some(take_tape(tape, tape_cursor, len)?)
        } else {
            None
        };
        match layer {
            ArchivedLayer::Bilinear(l) => jvp_bilinear(BilinearJvpContext {
                primal,
                tangent,
                base: frame_base,
                io: l.in_offset.to_native() as usize,
                out: l.out_offset.to_native() as usize,
                olen: l.out_length.to_native() as usize,
                terms: &l.terms,
                residual: false,
                old: None,
            })?,
            ArchivedLayer::ResidualBilinear(l) => {
                jvp_bilinear(BilinearJvpContext {
                    primal,
                    tangent,
                    base: frame_base,
                    io: l.inout_offset.to_native() as usize,
                    out: l.inout_offset.to_native() as usize,
                    olen: l.inout_length.to_native() as usize,
                    terms: &l.terms,
                    residual: true,
                    old,
                })?;
            }
            ArchivedLayer::Gather(l) => {
                let d = l.destination_offset.to_native() as usize;
                for (i, s) in l.source_offsets.iter().enumerate() {
                    let s = s.to_native() as usize;
                    // Gather reads and writes sequentially, including overlapping
                    // mappings. Replay both frames after undoing later writes.
                    primal[frame_base + d + i] = primal[frame_base + s];
                    tangent[frame_base + d + i] = tangent[frame_base + s];
                }
            }
            ArchivedLayer::Generic(l) => jvp_generic(primal, tangent, frame_base, l)?,
            ArchivedLayer::Case(l) => {
                let input = l.in_offset.to_native() as usize;
                let output = l.out_offset.to_native() as usize;
                for (i, row) in l.rows.iter().enumerate() {
                    let a = value(&primal[frame_base + input..], row.left.to_native());
                    let b = value(&primal[frame_base + input..], row.right.to_native());
                    let selected = match row.comparison {
                        ArchivedCaseOp::Equal => a == b,
                        ArchivedCaseOp::LessThan => a < b,
                        ArchivedCaseOp::LessEqual => a <= b,
                    };
                    let source = if selected {
                        row.then_value
                    } else {
                        row.else_value
                    };
                    primal[frame_base + output + i] =
                        value(&primal[frame_base + input..], source.to_native());
                    tangent[frame_base + output + i] = if source.to_native() == u16::MAX {
                        0.0
                    } else {
                        tangent[frame_base + input + source.to_native() as usize]
                    };
                }
            }
            ArchivedLayer::Evaluate(l) => {
                let callee = archive
                    .program(l.callee_function_id.to_native())
                    .ok_or(ExecuteError::WorkspaceExhausted)?;
                let callee_base = frame_base + frame_len;
                if l.input_bindings.len() != callee.input_specs().len()
                    || l.output_bindings.len() != callee.output_specs().len()
                {
                    return Err(ExecuteError::WorkspaceExhausted);
                }
                // Only binding writes replace tangents. Unbound local slots
                // carry causal values from earlier visits to this scalar frame.
                for (binding, spec) in l.input_bindings.iter().zip(callee.input_specs()) {
                    let dst = callee_base + spec.workspace_offset.to_native() as usize;
                    let len = spec.length.to_native() as usize;
                    match binding {
                        coker_bytecode::ArchivedEvaluateInputBinding::Workspace { offset } => {
                            let src = frame_base + offset.to_native() as usize;
                            tangent.copy_within(src..src + len, dst);
                        }
                        coker_bytecode::ArchivedEvaluateInputBinding::Constant { .. } => {
                            tangent[dst..dst + len].fill(0.0);
                        }
                    }
                }
                jvp_program(
                    archive,
                    l.callee_function_id.to_native(),
                    primal,
                    tangent,
                    callee_base,
                    layout,
                    workspace_base,
                    tape,
                    tape_cursor,
                )?;
                for (binding, spec) in l.output_bindings.iter().zip(callee.output_specs()) {
                    let src = callee_base + spec.workspace_offset.to_native() as usize;
                    let dst = frame_base + binding.destination_offset.to_native() as usize;
                    let len = spec.length.to_native() as usize;
                    take_tape(tape, tape_cursor, len)?;
                    primal.copy_within(src..src + len, dst);
                    tangent.copy_within(src..src + len, dst);
                }
            }
            ArchivedLayer::Qp(layer) => {
                let qp = layout.qp.as_ref().ok_or(ExecuteError::Qp)?;
                let plan = qp
                    .plans
                    .get(
                        layer
                            .derivative_plan_index
                            .as_ref()
                            .ok_or(ExecuteError::Qp)?
                            .to_native() as usize,
                    )
                    .ok_or(ExecuteError::Qp)?;
                let tangent_output =
                    layer.output_region.byte_offset.to_native() as usize / size_of::<f32>();
                let output_len =
                    layer.output_region.byte_len.to_native() as usize / size_of::<f32>();
                take_tape(tape, tape_cursor, output_len)?;
                let retained_primal = take_tape(tape, tape_cursor, qp_tape_values(layer)?)?;

                unsafe {
                    crate::qp::execute_direct_layer_jvp(crate::qp::DirectLayerJvpContext {
                        layer,
                        plan,
                        scratch: &qp.scratch,
                        retained_primal,
                        tangent_frame: tangent,
                        frame_base,
                        tangent_output,
                        output_len,
                        workspace_base,
                    })
                }
                .map_err(|_| ExecuteError::Qp)?;
                restore_qp_result(
                    primal,
                    layer,
                    retained_primal,
                    take_tape(tape, tape_cursor, 1)?[0],
                )?;
                for binding in layer.public_output_bindings.iter() {
                    take_tape(tape, tape_cursor, 1)?;
                    let src = binding.source_offset.to_native() as usize;
                    let dst = frame_base + binding.destination_offset.to_native() as usize;
                    primal[dst] = primal[tangent_output + src];
                    let value = *tangent
                        .get(
                            tangent_output
                                .checked_add(src)
                                .ok_or(ExecuteError::WorkspaceExhausted)?,
                        )
                        .ok_or(ExecuteError::WorkspaceExhausted)?;
                    *tangent
                        .get_mut(dst)
                        .ok_or(ExecuteError::WorkspaceExhausted)? = value;
                }
            }
        }
    }
    primal[frame_base..frame_base + frame_len].copy_from_slice(take_tape(
        tape,
        tape_cursor,
        frame_len,
    )?);
    if *tape_cursor != tape_end {
        return Err(ExecuteError::AutodiffWorkspaceUnavailable);
    }
    Ok(())
}
#[cfg(feature = "autodiff")]
fn jvp_bilinear(context: BilinearJvpContext<'_>) -> Result<(), ExecuteError> {
    let BilinearJvpContext {
        primal,
        tangent,
        base,
        io,
        out,
        olen,
        terms,
        residual,
        old,
    } = context;
    if terms.row_offsets.len() != olen + 1
        || terms.left.len() != terms.right.len()
        || terms.left.len() != terms.coefficient.len()
    {
        return Err(ExecuteError::WorkspaceExhausted);
    }
    if residual {
        primal[base + out..base + out + olen]
            .copy_from_slice(old.ok_or(ExecuteError::AutodiffWorkspaceUnavailable)?);
    }
    for row in 0..olen {
        let start = terms.row_offsets[row].to_native() as usize;
        let end = terms.row_offsets[row + 1].to_native() as usize;
        let mut p = 0.0;
        let mut t = 0.0;
        for k in start..end {
            let l = terms.left[k].to_native();
            let r = terms.right[k].to_native();
            let a = value(&primal[base + io..], l);
            let b = value(&primal[base + io..], r);
            let da = if l == u16::MAX {
                0.0
            } else {
                tangent[base + io + l as usize]
            };
            let db = if r == u16::MAX {
                0.0
            } else {
                tangent[base + io + r as usize]
            };
            let c = terms.coefficient[k].to_native();
            p += c * a * b;
            t += c * (da * b + a * db);
        }
        if residual {
            primal[base + out + row] += p;
            tangent[base + out + row] += t;
        } else {
            primal[base + out + row] = p;
            tangent[base + out + row] = t;
        }
    }
    Ok(())
}

#[cfg(feature = "autodiff")]
fn jvp_generic(
    primal: &mut [f32],
    tangent: &mut [f32],
    base: usize,
    l: &coker_bytecode::ArchivedGenericLayer,
) -> Result<(), ExecuteError> {
    let input = l.in_offset.to_native() as usize;
    let output = l.out_offset.to_native() as usize;
    for (i, row) in l.ops.iter().enumerate() {
        let a = generic_value(&primal[base + input..], l, row.first.to_native())
            .ok_or(ExecuteError::WorkspaceExhausted)?;
        let b = generic_value(&primal[base + input..], l, row.second.to_native())
            .ok_or(ExecuteError::WorkspaceExhausted)?;
        let da = if row.first.to_native() < 0x8000 {
            tangent[base + input + row.first.to_native() as usize]
        } else {
            0.0
        };
        let db = if row.second.to_native() < 0x8000 {
            tangent[base + input + row.second.to_native() as usize]
        } else {
            0.0
        };
        let (v, d) = match row.op {
            ArchivedNonlinearOp::Identity => (a, da),
            ArchivedNonlinearOp::Sin => (crate::math::sinf(a), crate::math::cosf(a) * da),
            ArchivedNonlinearOp::Cos => (crate::math::cosf(a), -crate::math::sinf(a) * da),
            ArchivedNonlinearOp::Tan => {
                let v = crate::math::tanf(a);
                (v, (1.0 + v * v) * da)
            }
            ArchivedNonlinearOp::Exp => (crate::math::expf(a), crate::math::expf(a) * da),
            ArchivedNonlinearOp::Sqrt => {
                if a < 0.0 {
                    return Err(ExecuteError::AutodiffDomain);
                }
                let v = crate::math::sqrtf(a);
                (
                    v,
                    if v == 0.0 {
                        if da == 0.0 {
                            0.0
                        } else {
                            return Err(ExecuteError::AutodiffDomain);
                        }
                    } else {
                        da / (2.0 * v)
                    },
                )
            }
            ArchivedNonlinearOp::Log => {
                if a <= 0.0 {
                    return Err(ExecuteError::AutodiffDomain);
                }
                (crate::math::logf(a), da / a)
            }
            ArchivedNonlinearOp::Abs => {
                if a == 0.0 && da != 0.0 {
                    return Err(ExecuteError::AutodiffDomain);
                }
                (crate::math::fabsf(a), if a > 0.0 { da } else { -da })
            }
            ArchivedNonlinearOp::Div => {
                if b == 0.0 {
                    return Err(ExecuteError::AutodiffDomain);
                }
                (a / b, (da * b - a * db) / (b * b))
            }
            ArchivedNonlinearOp::Pow | ArchivedNonlinearOp::IntPow => {
                if a <= 0.0 {
                    return Err(ExecuteError::AutodiffDomain);
                }
                let v = crate::math::powf(a, b);
                (v, v * (db * crate::math::logf(a) + b * da / a))
            }
            ArchivedNonlinearOp::ArcSin | ArchivedNonlinearOp::ArcCos => {
                if !(-1.0..=1.0).contains(&a) || (1.0 - a * a) <= 0.0 {
                    return Err(ExecuteError::AutodiffDomain);
                }
                let q = crate::math::sqrtf(1.0 - a * a);
                let s = if matches!(row.op, ArchivedNonlinearOp::ArcSin) {
                    1.0
                } else {
                    -1.0
                };
                (
                    (if s > 0.0 {
                        crate::math::asinf(a)
                    } else {
                        crate::math::acosf(a)
                    }),
                    s * da / q,
                )
            }
            ArchivedNonlinearOp::ArcTan => (crate::math::atanf(a), da / (1.0 + a * a)),
            ArchivedNonlinearOp::Atan2 => {
                if a == 0.0 && b == 0.0 {
                    return Err(ExecuteError::AutodiffDomain);
                }
                (
                    crate::math::atan2f(a, b),
                    (b * da - a * db) / (a * a + b * b),
                )
            }
        };
        primal[base + output + i] = v;
        tangent[base + output + i] = d;
    }
    Ok(())
}
