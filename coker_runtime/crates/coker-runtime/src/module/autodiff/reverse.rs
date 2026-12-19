//! Reverse-mode propagation through retained bytecode execution.

use super::*;
#[cfg(feature = "autodiff")]
pub(super) fn reverse_entry(
    module: &mut Module<'_, '_>,
    output_adjoint: &[f32],
    input_cotangent: &mut [f32],
) -> Result<(), ExecuteError> {
    let entry = module
        .archive
        .entry_program()
        .ok_or(ExecuteError::WorkspaceExhausted)?;
    let (input_len, output_len) = entry_io_lengths(entry);
    if output_adjoint.len() != output_len {
        return Err(ExecuteError::TangentLength {
            expected: output_len,
            actual: output_adjoint.len(),
        });
    }
    if input_cotangent.len() != input_len {
        return Err(ExecuteError::TangentLength {
            expected: input_len,
            actual: input_cotangent.len(),
        });
    }
    let layout = module
        .autodiff_layout
        .ok_or(ExecuteError::StandardArtifact)?;
    if !module.state.retained_primal_valid {
        return Err(ExecuteError::RetainedPrimalUnavailable);
    }
    let base = module.workspace.as_mut_ptr();
    let primal = unsafe {
        slice::from_raw_parts_mut(
            base.add(layout.primal.byte_offset.to_native() as usize)
                .cast::<f32>(),
            layout.primal.byte_len.to_native() as usize / size_of::<f32>(),
        )
    };
    let adj = unsafe {
        slice::from_raw_parts_mut(
            base.add(layout.tangent.byte_offset.to_native() as usize)
                .cast::<f32>(),
            layout.tangent.byte_len.to_native() as usize / size_of::<f32>(),
        )
    };
    adj.fill(0.0);
    let mut cursor = 0;
    for spec in entry.output_specs() {
        let s = spec.workspace_offset.to_native() as usize;
        let n = spec.length.to_native() as usize;
        for index in 0..n {
            adj[s + index] += output_adjoint[cursor + index];
        }
        cursor += n;
    }
    let tape = unsafe {
        slice::from_raw_parts(
            base.add(layout.reverse_tape.byte_offset.to_native() as usize)
                .cast::<f32>(),
            module.state.retained_tape_len,
        )
    };
    let mut tape_cursor = module.state.retained_tape_len;
    reverse_program(
        module.archive,
        0,
        0,
        primal,
        adj,
        tape,
        &mut tape_cursor,
        layout,
        base,
    )?;
    if tape_cursor != 0 {
        return Err(ExecuteError::AutodiffWorkspaceUnavailable);
    }
    cursor = 0;
    for spec in entry.input_specs() {
        let s = spec.workspace_offset.to_native() as usize;
        let n = spec.length.to_native() as usize;
        input_cotangent[cursor..cursor + n].copy_from_slice(&adj[s..s + n]);
        cursor += n;
    }
    let mut restore_cursor = 0;
    restore_retained_program(module.archive, 0, 0, primal, tape, &mut restore_cursor)?;
    if restore_cursor != tape.len() {
        return Err(ExecuteError::AutodiffWorkspaceUnavailable);
    }
    Ok(())
}

#[cfg(feature = "autodiff")]
#[allow(clippy::too_many_arguments)]
fn reverse_program(
    archive: &ArchivedBytecodeModule,
    function_id: u16,
    frame_base: usize,
    primal: &mut [f32],
    adj: &mut [f32],
    tape: &[f32],
    tape_cursor: &mut usize,
    layout: &coker_bytecode::ArchivedAutodiffLayout,
    workspace_base: *mut u8,
) -> Result<(), ExecuteError> {
    let program = archive
        .program(function_id)
        .ok_or(ExecuteError::WorkspaceExhausted)?;
    let frame_len = program.local_scalar_slots.to_native() as usize;
    let tape_end = *tape_cursor;
    primal[frame_base..frame_base + frame_len].copy_from_slice(pop_tape(
        tape,
        tape_cursor,
        frame_len,
    )?);
    for layer in program.intermediate_layers().iter().rev() {
        let old = if let Some((offset, len)) = ordinary_write_target(layer) {
            let old = pop_tape(tape, tape_cursor, len)?;
            if !matches!(
                layer,
                ArchivedLayer::ResidualBilinear(_) | ArchivedLayer::Gather(_)
            ) {
                primal[frame_base + offset..frame_base + offset + len].copy_from_slice(old);
            }
            Some(old)
        } else {
            None
        };
        match layer {
            ArchivedLayer::Bilinear(l) => reverse_bilinear(
                primal,
                adj,
                frame_base + l.in_offset.to_native() as usize,
                frame_base + l.out_offset.to_native() as usize,
                &l.terms,
                false,
                None,
            )?,
            ArchivedLayer::ResidualBilinear(l) => reverse_bilinear(
                primal,
                adj,
                frame_base + l.inout_offset.to_native() as usize,
                frame_base + l.inout_offset.to_native() as usize,
                &l.terms,
                true,
                old,
            )?,
            ArchivedLayer::Gather(l) => {
                let d = frame_base + l.destination_offset.to_native() as usize;
                for (i, s) in l.source_offsets.iter().enumerate().rev() {
                    let s = frame_base + s.to_native() as usize;
                    if s != d + i {
                        adj[s] += adj[d + i];
                        adj[d + i] = 0.0;
                    }
                    primal[d + i] = old.ok_or(ExecuteError::AutodiffWorkspaceUnavailable)?[i];
                }
            }
            ArchivedLayer::Case(l) => {
                let input = frame_base + l.in_offset.to_native() as usize;
                let output = frame_base + l.out_offset.to_native() as usize;
                for (i, row) in l.rows.iter().enumerate() {
                    let a = value(&primal[input..], row.left.to_native());
                    let b = value(&primal[input..], row.right.to_native());
                    let yes = match row.comparison {
                        ArchivedCaseOp::Equal => a == b,
                        ArchivedCaseOp::LessThan => a < b,
                        ArchivedCaseOp::LessEqual => a <= b,
                    };
                    let source = if yes { row.then_value } else { row.else_value }.to_native();
                    if source != u16::MAX {
                        adj[input + source as usize] += adj[output + i];
                    }
                    adj[output + i] = 0.0;
                }
            }
            ArchivedLayer::Generic(l) => {
                let input = frame_base + l.in_offset.to_native() as usize;
                let output = frame_base + l.out_offset.to_native() as usize;
                for (i, row) in l.ops.iter().enumerate().rev() {
                    let a = generic_value(&primal[input..], l, row.first.to_native())
                        .ok_or(ExecuteError::AutodiffDomain)?;
                    let b = generic_value(&primal[input..], l, row.second.to_native())
                        .ok_or(ExecuteError::AutodiffDomain)?;
                    let g = adj[output + i];
                    let (da, db) = reverse_generic(&row.op, a, b, g)?;
                    if row.first.to_native() < 0x8000 {
                        adj[input + row.first.to_native() as usize] += da;
                    }
                    if row.second.to_native() < 0x8000 {
                        adj[input + row.second.to_native() as usize] += db;
                    }
                    adj[output + i] = 0.0;
                }
            }
            ArchivedLayer::Evaluate(l) => {
                let callee = archive
                    .program(l.callee_function_id.to_native())
                    .ok_or(ExecuteError::WorkspaceExhausted)?;
                let callee_base = frame_base + program.local_scalar_slots.to_native() as usize;
                // Preserve adjoints of unbound scalar slots reused by later
                // calls; reverse only the actual binding writes.
                for (binding, spec) in l.output_bindings.iter().zip(callee.output_specs()).rev() {
                    let src = callee_base + spec.workspace_offset.to_native() as usize;
                    let dst = frame_base + binding.destination_offset.to_native() as usize;
                    let n = spec.length.to_native() as usize;
                    for index in 0..n {
                        adj[src + index] += adj[dst + index];
                        adj[dst + index] = 0.0;
                    }
                    restore_target(primal, dst, tape, tape_cursor, n)?;
                }
                reverse_program(
                    archive,
                    l.callee_function_id.to_native(),
                    callee_base,
                    primal,
                    adj,
                    tape,
                    tape_cursor,
                    layout,
                    workspace_base,
                )?;
                for (binding, spec) in l.input_bindings.iter().zip(callee.input_specs()).rev() {
                    let src = callee_base + spec.workspace_offset.to_native() as usize;
                    let n = spec.length.to_native() as usize;
                    if let coker_bytecode::ArchivedEvaluateInputBinding::Workspace { offset } =
                        binding
                    {
                        let dst = frame_base + offset.to_native() as usize;
                        for index in 0..n {
                            adj[dst + index] += adj[src + index];
                        }
                    }
                    adj[src..src + n].fill(0.0);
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
                let out = layer.output_region.byte_offset.to_native() as usize / size_of::<f32>();
                let n = layer.output_region.byte_len.to_native() as usize / size_of::<f32>();
                for binding in layer.public_output_bindings.iter().rev() {
                    let src = out + binding.source_offset.to_native() as usize;
                    let dst = frame_base + binding.destination_offset.to_native() as usize;
                    if src != dst {
                        adj[src] += adj[dst];
                        adj[dst] = 0.0;
                    }
                    restore_target(primal, dst, tape, tape_cursor, 1)?;
                }
                pop_tape(tape, tape_cursor, 1)?;
                let retained_primal = pop_tape(tape, tape_cursor, qp_tape_values(layer)?)?;
                unsafe {
                    crate::qp::execute_direct_layer_vjp(crate::qp::DirectLayerVjpContext {
                        layer,
                        plan,
                        scratch: &qp.scratch,
                        retained_primal,
                        adjoint_frame: adj,
                        frame_base,
                        adjoint_output: out,
                        output_len: n,
                        workspace_base,
                    })
                }
                .map_err(|_| ExecuteError::Qp)?;
                restore_target(primal, out, tape, tape_cursor, n)?;
            }
        }
    }
    pop_program_header(tape, tape_cursor, tape_end)
}
#[cfg(feature = "autodiff")]
fn reverse_generic(
    op: &ArchivedNonlinearOp,
    a: f32,
    b: f32,
    g: f32,
) -> Result<(f32, f32), ExecuteError> {
    let d = match op {
        ArchivedNonlinearOp::Identity => (g, 0.0),
        ArchivedNonlinearOp::Sin => (crate::math::cosf(a) * g, 0.0),
        ArchivedNonlinearOp::Cos => (-crate::math::sinf(a) * g, 0.0),
        ArchivedNonlinearOp::Tan => {
            let v = crate::math::tanf(a);
            ((1.0 + v * v) * g, 0.0)
        }
        ArchivedNonlinearOp::Exp => {
            let v = crate::math::expf(a);
            (v * g, 0.0)
        }
        ArchivedNonlinearOp::Sqrt => {
            if a < 0.0 {
                return Err(ExecuteError::AutodiffDomain);
            }
            let v = crate::math::sqrtf(a);
            if v == 0.0 && g != 0.0 {
                return Err(ExecuteError::AutodiffDomain);
            }
            (if v == 0.0 { 0.0 } else { g / (2.0 * v) }, 0.0)
        }
        ArchivedNonlinearOp::Log => {
            if a <= 0.0 {
                return Err(ExecuteError::AutodiffDomain);
            }
            (g / a, 0.0)
        }
        ArchivedNonlinearOp::Abs => {
            if a == 0.0 && g != 0.0 {
                return Err(ExecuteError::AutodiffDomain);
            }
            (if a > 0.0 { g } else { -g }, 0.0)
        }
        ArchivedNonlinearOp::Div => {
            if b == 0.0 {
                return Err(ExecuteError::AutodiffDomain);
            }
            (g / b, -a * g / (b * b))
        }
        ArchivedNonlinearOp::Pow | ArchivedNonlinearOp::IntPow => {
            if a <= 0.0 {
                return Err(ExecuteError::AutodiffDomain);
            }
            let v = crate::math::powf(a, b);
            (v * b * g / a, v * crate::math::logf(a) * g)
        }
        ArchivedNonlinearOp::ArcSin => {
            let q = crate::math::sqrtf(1.0 - a * a);
            if q <= 0.0 {
                return Err(ExecuteError::AutodiffDomain);
            }
            (g / q, 0.0)
        }
        ArchivedNonlinearOp::ArcCos => {
            let q = crate::math::sqrtf(1.0 - a * a);
            if q <= 0.0 {
                return Err(ExecuteError::AutodiffDomain);
            }
            (-g / q, 0.0)
        }
        ArchivedNonlinearOp::ArcTan => (g / (1.0 + a * a), 0.0),
        ArchivedNonlinearOp::Atan2 => {
            let d = a * a + b * b;
            if d == 0.0 {
                return Err(ExecuteError::AutodiffDomain);
            }
            (b * g / d, -a * g / d)
        }
    };
    Ok(d)
}

#[cfg(feature = "autodiff")]
#[allow(clippy::too_many_arguments)]
fn reverse_bilinear(
    primal: &mut [f32],
    adj: &mut [f32],
    input: usize,
    output: usize,
    terms: &coker_bytecode::ArchivedBilinearTerms,
    residual: bool,
    old: Option<&[f32]>,
) -> Result<(), ExecuteError> {
    let len = terms.row_offsets.len().saturating_sub(1);
    for row in (0..len).rev() {
        if residual {
            // Undo rows in the opposite order to the primal's in-place
            // residual evaluation, preserving cross-row dependencies.
            primal[input + row] = old.unwrap()[row];
        }
        let g = adj[output + row];
        for k in terms.row_offsets[row].to_native() as usize
            ..terms.row_offsets[row + 1].to_native() as usize
        {
            let l = terms.left[k].to_native();
            let r = terms.right[k].to_native();
            let a = if l == u16::MAX {
                1.0
            } else {
                primal[input + l as usize]
            };
            let b = if r == u16::MAX {
                1.0
            } else {
                primal[input + r as usize]
            };
            let c = terms.coefficient[k].to_native() * g;
            if l != u16::MAX {
                adj[input + l as usize] += c * b;
            }
            if r != u16::MAX {
                adj[input + r as usize] += c * a;
            }
        }
        if !residual {
            adj[output + row] = 0.0;
        }
    }
    Ok(())
}
