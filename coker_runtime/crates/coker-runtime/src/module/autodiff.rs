//! Forward and reverse automatic differentiation over bytecode programs.

use super::execute::{generic_value, value};
use super::{entry_io_lengths, ExecuteError, ExecutionProfile, Module, QpStorage};
use coker_bytecode::{ArchivedBytecodeModule, ArchivedCaseOp, ArchivedLayer, ArchivedNonlinearOp};
use core::{mem::size_of, slice};

use super::execute;
#[cfg(feature = "autodiff")]
impl Module<'_, '_> {
    /// Retains the primal entry evaluation for subsequent cached derivative calls.
    ///
    /// Any execution, reset, new retention attempt or failed derivative traversal
    /// invalidates the previous cache. Successful cached derivatives may be mixed
    /// and repeated without solving again or changing retained scalar or QP state.
    #[cfg(feature = "autodiff")]
    pub fn retain_primal(&mut self, input: &[f32], output: &mut [f32]) -> Result<(), ExecuteError> {
        self.state.retained_primal_valid = false;
        self.state.retained_tape_len = 0;
        let entry = self
            .archive
            .entry_program()
            .ok_or(ExecuteError::WorkspaceExhausted)?;
        let (input_len, output_len) = entry_io_lengths(entry);
        if input.len() != input_len {
            return Err(ExecuteError::InputLength {
                expected: input_len,
                actual: input.len(),
            });
        }
        if output.len() != output_len {
            return Err(ExecuteError::OutputLength {
                expected: output_len,
                actual: output.len(),
            });
        }
        let layout = self.autodiff_layout.ok_or(ExecuteError::StandardArtifact)?;
        let po = layout.primal.byte_offset.to_native() as usize;
        let pl = layout.primal.byte_len.to_native() as usize / size_of::<f32>();
        let to = layout.reverse_tape.byte_offset.to_native() as usize;
        let tl = layout.reverse_tape.byte_len.to_native() as usize / size_of::<f32>();
        if po
            .checked_add(pl * size_of::<f32>())
            .is_none_or(|e| e > self.workspace.len())
            || to
                .checked_add(tl * size_of::<f32>())
                .is_none_or(|e| e > self.workspace.len())
        {
            return Err(ExecuteError::AutodiffWorkspaceUnavailable);
        }
        self.state.output_valid = false;
        let base = self.workspace.as_mut_ptr();
        let primal = unsafe { slice::from_raw_parts_mut(base.add(po).cast::<f32>(), pl) };
        let mut cursor = 0;
        for spec in entry.input_specs() {
            let start = spec.workspace_offset.to_native() as usize;
            let len = spec.length.to_native() as usize;
            primal
                .get_mut(start..start + len)
                .ok_or(ExecuteError::WorkspaceExhausted)?
                .copy_from_slice(&input[cursor..cursor + len]);
            cursor += len;
        }
        let mut tape_cursor = 0;
        let mut report = ExecutionProfile::default();
        execute::execute_program(
            self.archive,
            0,
            primal,
            0,
            QpStorage::strict(base, &mut report),
            &mut None,
            unsafe { base.add(to).cast() },
            tl,
            &mut tape_cursor,
        )?;
        let mut out_cursor = 0;
        for spec in entry.output_specs() {
            let start = spec.workspace_offset.to_native() as usize;
            let len = spec.length.to_native() as usize;
            output[out_cursor..out_cursor + len].copy_from_slice(
                primal
                    .get(start..start + len)
                    .ok_or(ExecuteError::WorkspaceExhausted)?,
            );
            out_cursor += len;
        }
        self.state.retained_tape_len = tape_cursor;
        self.state.retained_primal_valid = true;
        self.state.output_valid = true;
        Ok(())
    }

    /// Computes a JVP using the primal retained by [`Self::retain_primal`].
    #[cfg(feature = "autodiff")]
    pub fn jvp_cached_primal(
        &mut self,
        input_tangent: &[f32],
        output: &mut [f32],
        output_tangent: &mut [f32],
    ) -> Result<(), ExecuteError> {
        let result = self.jvp_cached_primal_inner(input_tangent, output, output_tangent);
        if result.is_err() {
            self.state.retained_primal_valid = false;
            self.state.retained_tape_len = 0;
            self.state.output_valid = false;
        }
        result
    }

    fn jvp_cached_primal_inner(
        &mut self,
        input_tangent: &[f32],
        output: &mut [f32],
        output_tangent: &mut [f32],
    ) -> Result<(), ExecuteError> {
        let entry = self
            .archive
            .entry_program()
            .ok_or(ExecuteError::WorkspaceExhausted)?;
        let (input_len, output_len) = entry_io_lengths(entry);
        if input_tangent.len() != input_len {
            return Err(ExecuteError::TangentLength {
                expected: input_len,
                actual: input_tangent.len(),
            });
        }
        if output.len() != output_len {
            return Err(ExecuteError::OutputLength {
                expected: output_len,
                actual: output.len(),
            });
        }
        if output_tangent.len() != output_len {
            return Err(ExecuteError::TangentLength {
                expected: output_len,
                actual: output_tangent.len(),
            });
        }
        let layout = self.autodiff_layout.ok_or(ExecuteError::StandardArtifact)?;
        if !self.state.retained_primal_valid {
            return Err(ExecuteError::RetainedPrimalUnavailable);
        }
        let base = self.workspace.as_mut_ptr();
        let po = layout.primal.byte_offset.to_native() as usize;
        let pl = layout.primal.byte_len.to_native() as usize / size_of::<f32>();
        let to = layout.tangent.byte_offset.to_native() as usize;
        let tl = layout.tangent.byte_len.to_native() as usize / size_of::<f32>();
        let primal = unsafe { slice::from_raw_parts_mut(base.add(po).cast::<f32>(), pl) };
        let tangent = unsafe { slice::from_raw_parts_mut(base.add(to).cast::<f32>(), tl) };
        tangent.fill(0.0);
        let mut cursor = 0;
        for spec in entry.input_specs() {
            let start = spec.workspace_offset.to_native() as usize;
            let len = spec.length.to_native() as usize;
            tangent[start..start + len].copy_from_slice(&input_tangent[cursor..cursor + len]);
            cursor += len;
        }
        let tape = unsafe {
            slice::from_raw_parts(
                base.add(layout.reverse_tape.byte_offset.to_native() as usize)
                    .cast::<f32>(),
                self.state.retained_tape_len,
            )
        };
        let mut tape_cursor = 0;
        jvp_program(
            self.archive,
            0,
            primal,
            tangent,
            0,
            layout,
            base,
            tape,
            &mut tape_cursor,
        )?;
        if tape_cursor != tape.len() {
            return Err(ExecuteError::AutodiffWorkspaceUnavailable);
        }
        let mut out_cursor = 0;
        for spec in entry.output_specs() {
            let start = spec.workspace_offset.to_native() as usize;
            let len = spec.length.to_native() as usize;
            output[out_cursor..out_cursor + len].copy_from_slice(&primal[start..start + len]);
            output_tangent[out_cursor..out_cursor + len]
                .copy_from_slice(&tangent[start..start + len]);
            out_cursor += len;
        }
        Ok(())
    }

    /// Computes a VJP from the retained primal and output cotangents.
    #[cfg(feature = "autodiff")]
    pub fn vjp_cached_primal(
        &mut self,
        output_adjoint: &[f32],
        input_cotangent: &mut [f32],
    ) -> Result<(), ExecuteError> {
        let result = reverse::reverse_entry(self, output_adjoint, input_cotangent);
        if result.is_err() {
            self.state.retained_primal_valid = false;
            self.state.retained_tape_len = 0;
            self.state.output_valid = false;
        }
        result
    }
    /// Retains a primal and computes one VJP in one call.
    #[cfg(feature = "autodiff")]
    pub fn vjp(
        &mut self,
        input: &[f32],
        output: &mut [f32],
        output_adjoint: &[f32],
        input_cotangent: &mut [f32],
    ) -> Result<(), ExecuteError> {
        self.state.retained_primal_valid = false;
        self.state.retained_tape_len = 0;
        let entry = self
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
        self.retain_primal(input, output)?;
        self.vjp_cached_primal(output_adjoint, input_cotangent)
    }
}

/// Appends immutable primal data to the validated, caller-owned derivative tape.
pub(super) unsafe fn append_tape(
    tape: *mut f32,
    tape_len: usize,
    cursor: &mut usize,
    values: &[f32],
) -> Result<(), ExecuteError> {
    let end = cursor
        .checked_add(values.len())
        .filter(|&end| end <= tape_len)
        .ok_or(ExecuteError::AutodiffWorkspaceUnavailable)?;
    core::ptr::copy_nonoverlapping(values.as_ptr(), tape.add(*cursor), values.len());
    *cursor = end;
    Ok(())
}

/// Finalizes the reserved per-occurrence header with an exact integer bit pattern.
/// The span includes the header, all nested visits and the final local frame.
pub(super) unsafe fn finish_program_tape(
    tape: *mut f32,
    tape_len: usize,
    start: usize,
    end: usize,
) -> Result<(), ExecuteError> {
    let span = end
        .checked_sub(start)
        .filter(|&span| span != 0 && end <= tape_len)
        .and_then(|span| u32::try_from(span).ok())
        .ok_or(ExecuteError::AutodiffWorkspaceUnavailable)?;
    *tape.add(start) = f32::from_bits(span);
    Ok(())
}

fn program_tape_end(tape: &[f32], start: usize) -> Result<usize, ExecuteError> {
    let span = tape
        .get(start)
        .ok_or(ExecuteError::AutodiffWorkspaceUnavailable)?
        .to_bits() as usize;
    start
        .checked_add(span)
        .filter(|&end| span != 0 && end <= tape.len())
        .ok_or(ExecuteError::AutodiffWorkspaceUnavailable)
}

fn take_program_header(tape: &[f32], cursor: &mut usize) -> Result<usize, ExecuteError> {
    let end = program_tape_end(tape, *cursor)?;
    *cursor += 1; // A nonempty, in-bounds span includes this header slot.
    Ok(end)
}

fn pop_program_header(tape: &[f32], cursor: &mut usize, end: usize) -> Result<(), ExecuteError> {
    let start = cursor
        .checked_sub(1)
        .ok_or(ExecuteError::AutodiffWorkspaceUnavailable)?;
    if program_tape_end(tape, start)? != end {
        return Err(ExecuteError::AutodiffWorkspaceUnavailable);
    }
    *cursor = start;
    Ok(())
}

fn take_tape<'a>(
    tape: &'a [f32],
    cursor: &mut usize,
    len: usize,
) -> Result<&'a [f32], ExecuteError> {
    let end = cursor
        .checked_add(len)
        .ok_or(ExecuteError::AutodiffWorkspaceUnavailable)?;
    let values = tape
        .get(*cursor..end)
        .ok_or(ExecuteError::AutodiffWorkspaceUnavailable)?;
    *cursor = end;
    Ok(values)
}

fn pop_tape<'a>(
    tape: &'a [f32],
    cursor: &mut usize,
    len: usize,
) -> Result<&'a [f32], ExecuteError> {
    let start = cursor
        .checked_sub(len)
        .ok_or(ExecuteError::AutodiffWorkspaceUnavailable)?;
    let values = tape
        .get(start..*cursor)
        .ok_or(ExecuteError::AutodiffWorkspaceUnavailable)?;
    *cursor = start;
    Ok(values)
}

pub(super) fn ordinary_write_target(layer: &ArchivedLayer) -> Option<(usize, usize)> {
    Some(match layer {
        ArchivedLayer::Bilinear(layer) => (
            layer.out_offset.to_native() as usize,
            layer.out_length.to_native() as usize,
        ),
        ArchivedLayer::ResidualBilinear(layer) => (
            layer.inout_offset.to_native() as usize,
            layer.inout_length.to_native() as usize,
        ),
        ArchivedLayer::Gather(layer) => (
            layer.destination_offset.to_native() as usize,
            layer.source_offsets.len(),
        ),
        ArchivedLayer::Generic(layer) => (
            layer.out_offset.to_native() as usize,
            layer.out_length.to_native() as usize,
        ),
        ArchivedLayer::Case(layer) => (
            layer.out_offset.to_native() as usize,
            layer.out_length.to_native() as usize,
        ),
        ArchivedLayer::Evaluate(_) | ArchivedLayer::Qp(_) => return None,
    })
}

fn restore_target(
    primal: &mut [f32],
    start: usize,
    tape: &[f32],
    cursor: &mut usize,
    len: usize,
) -> Result<(), ExecuteError> {
    primal
        .get_mut(start..start + len)
        .ok_or(ExecuteError::WorkspaceExhausted)?
        .copy_from_slice(pop_tape(tape, cursor, len)?);
    Ok(())
}

// Reconstruct the causal pre-call scalar state without touching the solver
// arena. Recursion matters: a nested QP's absolute result region may also write
// a caller slot. Binding preimages follow the nested visit on the tape.
fn undo_program(
    archive: &ArchivedBytecodeModule,
    id: u16,
    frame_base: usize,
    primal: &mut [f32],
    tape: &[f32],
    cursor: &mut usize,
) -> Result<(), ExecuteError> {
    let program = archive
        .program(id)
        .ok_or(ExecuteError::WorkspaceExhausted)?;
    let tape_end = *cursor;
    pop_tape(
        tape,
        cursor,
        program.local_scalar_slots.to_native() as usize,
    )?;
    for layer in program.intermediate_layers().iter().rev() {
        if let Some((offset, len)) = ordinary_write_target(layer) {
            restore_target(primal, frame_base + offset, tape, cursor, len)?;
            continue;
        }
        match layer {
            ArchivedLayer::Evaluate(layer) => {
                let callee = archive
                    .program(layer.callee_function_id.to_native())
                    .ok_or(ExecuteError::WorkspaceExhausted)?;
                for (binding, spec) in layer
                    .output_bindings
                    .iter()
                    .zip(callee.output_specs())
                    .rev()
                {
                    restore_target(
                        primal,
                        frame_base + binding.destination_offset.to_native() as usize,
                        tape,
                        cursor,
                        spec.length.to_native() as usize,
                    )?;
                }
                undo_program(
                    archive,
                    layer.callee_function_id.to_native(),
                    frame_base + program.local_scalar_slots.to_native() as usize,
                    primal,
                    tape,
                    cursor,
                )?;
            }
            ArchivedLayer::Qp(layer) => {
                for binding in layer.public_output_bindings.iter().rev() {
                    restore_target(
                        primal,
                        frame_base + binding.destination_offset.to_native() as usize,
                        tape,
                        cursor,
                        1,
                    )?;
                }
                let len = layer.output_region.byte_len.to_native() as usize / size_of::<f32>();
                pop_tape(tape, cursor, 1)?;
                pop_tape(tape, cursor, qp_tape_values(layer)?)?;
                restore_target(
                    primal,
                    layer.output_region.byte_offset.to_native() as usize / size_of::<f32>(),
                    tape,
                    cursor,
                    len,
                )?;
            }
            _ => unreachable!(),
        }
    }
    pop_program_header(tape, cursor, tape_end)
}

fn restore_qp_result(
    primal: &mut [f32],
    layer: &coker_bytecode::ArchivedQpLayer,
    retained: &[f32],
    objective: f32,
) -> Result<(), ExecuteError> {
    let out = layer.output_region.byte_offset.to_native() as usize / size_of::<f32>();
    let n = layer.n.to_native() as usize;
    let y_len = layer.solver_plan.y_len.to_native() as usize / size_of::<f32>();
    let x_start = retained
        .len()
        .checked_sub(n + y_len)
        .ok_or(ExecuteError::AutodiffWorkspaceUnavailable)?;
    let output = primal
        .get_mut(out..out + n + 1)
        .ok_or(ExecuteError::WorkspaceExhausted)?;
    output[0] = objective;
    output[1..].copy_from_slice(
        retained
            .get(x_start..x_start + n)
            .ok_or(ExecuteError::AutodiffWorkspaceUnavailable)?,
    );
    Ok(())
}

// Restore scalar snapshots after a cached VJP, including reused callee frames
// and absolute QP output storage. The retained solver arena is never modified.
fn restore_retained_program(
    archive: &ArchivedBytecodeModule,
    id: u16,
    frame_base: usize,
    primal: &mut [f32],
    tape: &[f32],
    cursor: &mut usize,
) -> Result<(), ExecuteError> {
    let program = archive
        .program(id)
        .ok_or(ExecuteError::WorkspaceExhausted)?;
    let frame_len = program.local_scalar_slots.to_native() as usize;
    let tape_end = take_program_header(tape, cursor)?;
    let tape = &tape[..tape_end];
    for layer in program.intermediate_layers() {
        if let Some((_, len)) = ordinary_write_target(layer) {
            take_tape(tape, cursor, len)?;
            continue;
        }
        match layer {
            ArchivedLayer::Evaluate(layer) => {
                let callee = archive
                    .program(layer.callee_function_id.to_native())
                    .ok_or(ExecuteError::WorkspaceExhausted)?;
                restore_retained_program(
                    archive,
                    layer.callee_function_id.to_native(),
                    frame_base + frame_len,
                    primal,
                    tape,
                    cursor,
                )?;
                for spec in callee.output_specs() {
                    take_tape(tape, cursor, spec.length.to_native() as usize)?;
                }
            }
            ArchivedLayer::Qp(layer) => {
                let out = layer.output_region.byte_offset.to_native() as usize / size_of::<f32>();
                take_tape(tape, cursor, layer.n.to_native() as usize + 1)?;
                let retained = take_tape(tape, cursor, qp_tape_values(layer)?)?;
                restore_qp_result(primal, layer, retained, take_tape(tape, cursor, 1)?[0])?;
                for binding in layer.public_output_bindings.iter() {
                    take_tape(tape, cursor, 1)?;
                    primal[frame_base + binding.destination_offset.to_native() as usize] =
                        primal[out + binding.source_offset.to_native() as usize];
                }
            }
            _ => unreachable!(),
        }
    }
    primal[frame_base..frame_base + frame_len].copy_from_slice(take_tape(tape, cursor, frame_len)?);
    if *cursor != tape_end {
        return Err(ExecuteError::AutodiffWorkspaceUnavailable);
    }
    Ok(())
}

fn qp_regions(layer: &coker_bytecode::ArchivedQpLayer) -> Result<[(u32, u32); 9], ExecuteError> {
    let plan = &layer.solver_plan;
    let retained = plan.retained.as_ref().ok_or(ExecuteError::Qp)?;
    Ok([
        (retained.p_offset.to_native(), retained.p_len.to_native()),
        (retained.e_offset.to_native(), retained.e_len.to_native()),
        (retained.g_offset.to_native(), retained.g_len.to_native()),
        (
            retained.linear_offset.to_native(),
            retained.linear_len.to_native(),
        ),
        (
            retained.equality_rhs_offset.to_native(),
            retained.equality_rhs_len.to_native(),
        ),
        (
            retained.inequality_rhs_offset.to_native(),
            retained.inequality_rhs_len.to_native(),
        ),
        (retained.r_offset.to_native(), retained.r_len.to_native()),
        (plan.x_offset.to_native(), plan.x_len.to_native()),
        (plan.y_offset.to_native(), plan.y_len.to_native()),
    ])
}

fn qp_tape_values(layer: &coker_bytecode::ArchivedQpLayer) -> Result<usize, ExecuteError> {
    qp_regions(layer)?
        .iter()
        .try_fold(0usize, |count, &(_, bytes)| {
            count
                .checked_add(bytes as usize / size_of::<f32>())
                .ok_or(ExecuteError::AutodiffWorkspaceUnavailable)
        })
}

pub(super) unsafe fn retain_qp(
    layer: &coker_bytecode::ArchivedQpLayer,
    base: *mut u8,
    tape: *mut f32,
    tape_len: usize,
    cursor: &mut usize,
) -> Result<(), ExecuteError> {
    let regions = qp_regions(layer)?;
    let arena = base.add(layer.solver_region.byte_offset.to_native() as usize);
    let arena_len = layer.solver_region.byte_len.to_native() as usize;
    let start = *cursor;
    for (offset, len) in regions {
        if !len.is_multiple_of(size_of::<f32>() as u32)
            || (offset as usize)
                .checked_add(len as usize)
                .is_none_or(|end| end > arena_len)
        {
            return Err(ExecuteError::AutodiffWorkspaceUnavailable);
        }
        let values = slice::from_raw_parts(
            arena.add(offset as usize).cast::<f32>(),
            len as usize / size_of::<f32>(),
        );
        append_tape(tape, tape_len, cursor, values)?;
    }
    // Solver inequalities are row-normalized, whereas retained coefficients
    // and their derivative streams use the original canonical coordinates.
    let h_start = start
        + regions[..5]
            .iter()
            .map(|&(_, len)| len as usize / size_of::<f32>())
            .sum::<usize>();
    let y_start = *cursor - regions[8].1 as usize / size_of::<f32>();
    for row in 0..layer.coefficients.h.len() {
        let scale = (*tape.add(h_start + row)).abs().max(1.0);
        *tape.add(y_start + layer.coefficients.d.len() + row) /= scale;
    }
    Ok(())
}

#[cfg(feature = "autodiff")]
mod forward;
mod reverse;

pub(super) use forward::jvp_program;
