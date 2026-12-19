//! Primal bytecode execution and its layer-level operations.

use super::{ExecuteError, ProfileState, QpDiagnostic, QpStorage};
use coker_bytecode::{ArchivedBytecodeModule, ArchivedCaseOp, ArchivedLayer, ArchivedNonlinearOp};
use core::{mem::size_of, slice};

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_program(
    archive: &ArchivedBytecodeModule,
    function_id: u16,
    workspace: &mut [f32],
    frame_base: usize,
    qp_storage: QpStorage,
    profile: &mut Option<&mut ProfileState<'_>>,
    tape: *mut f32,
    tape_len: usize,
    tape_cursor: &mut usize,
) -> Result<(), ExecuteError> {
    let program = archive
        .program(function_id)
        .ok_or(ExecuteError::WorkspaceExhausted)?;
    let frame_len = program.local_scalar_slots.to_native() as usize;
    if workspace.get(frame_base..frame_base + frame_len).is_none() {
        return Err(ExecuteError::WorkspaceExhausted);
    }
    #[cfg(feature = "autodiff")]
    let tape_start = *tape_cursor;
    #[cfg(feature = "autodiff")]
    if !tape.is_null() {
        unsafe {
            super::autodiff::append_tape(tape, tape_len, tape_cursor, &[0.0])?;
        }
    }
    for (layer_index, layer) in program.intermediate_layers().iter().enumerate() {
        qp_storage.record_layer(layer);
        let started = if matches!(layer, ArchivedLayer::Qp(_)) {
            None
        } else {
            profile.as_deref_mut().map(ProfileState::start)
        };
        #[cfg(feature = "autodiff")]
        if !tape.is_null() {
            if let Some((offset, len)) = super::autodiff::ordinary_write_target(layer) {
                unsafe {
                    super::autodiff::append_tape(
                        tape,
                        tape_len,
                        tape_cursor,
                        &workspace[frame_base + offset..frame_base + offset + len],
                    )?;
                }
            }
        }

        match layer {
            ArchivedLayer::Bilinear(layer) => {
                let frame = unsafe {
                    slice::from_raw_parts_mut(workspace.as_mut_ptr().add(frame_base), frame_len)
                };
                execute_bilinear(
                    frame,
                    layer.in_offset.to_native() as usize,
                    layer.in_length.to_native() as usize,
                    layer.out_offset.to_native() as usize,
                    layer.out_length.to_native() as usize,
                    &layer.terms,
                )?;
            }
            ArchivedLayer::ResidualBilinear(layer) => {
                let frame = unsafe {
                    slice::from_raw_parts_mut(workspace.as_mut_ptr().add(frame_base), frame_len)
                };
                let len = layer.inout_length.to_native() as usize;
                execute_residual(
                    frame,
                    layer.inout_offset.to_native() as usize,
                    len,
                    &layer.terms,
                )?;
            }
            ArchivedLayer::Gather(layer) => {
                let frame = unsafe {
                    slice::from_raw_parts_mut(workspace.as_mut_ptr().add(frame_base), frame_len)
                };
                let destination = layer.destination_offset.to_native() as usize;
                for (index, source) in layer.source_offsets.iter().enumerate() {
                    frame[destination + index] = frame[source.to_native() as usize];
                }
            }
            ArchivedLayer::Generic(layer) => {
                let frame = unsafe {
                    slice::from_raw_parts_mut(workspace.as_mut_ptr().add(frame_base), frame_len)
                };
                execute_generic(frame, layer)?;
            }
            ArchivedLayer::Case(layer) => {
                let frame = unsafe {
                    slice::from_raw_parts_mut(workspace.as_mut_ptr().add(frame_base), frame_len)
                };
                execute_case(frame, layer)?;
            }
            ArchivedLayer::Evaluate(layer) => execute_call(
                archive,
                workspace,
                frame_base,
                frame_len,
                layer.callee_function_id.to_native(),
                &layer.input_bindings,
                &layer.output_bindings,
                qp_storage,
                profile,
                tape,
                tape_len,
                tape_cursor,
            )?,
            ArchivedLayer::Qp(layer) => {
                execute_qp_layer(
                    workspace,
                    frame_base,
                    layer,
                    function_id,
                    layer_index,
                    qp_storage,
                    profile,
                    tape,
                    tape_len,
                    tape_cursor,
                )?;
            }
        }
        if let (Some(state), Some(start)) = (profile.as_deref_mut(), started) {
            state.report.ordinary_layers += (state.clock)().saturating_sub(start);
        }
    }
    #[cfg(feature = "autodiff")]
    if !tape.is_null() {
        unsafe {
            super::autodiff::append_tape(
                tape,
                tape_len,
                tape_cursor,
                &workspace[frame_base..frame_base + frame_len],
            )?;
            super::autodiff::finish_program_tape(tape, tape_len, tape_start, *tape_cursor)?;
        }
    }
    Ok(())
}

pub(super) fn value(input: &[f32], index: u16) -> f32 {
    if index == u16::MAX {
        1.0
    } else {
        input[index as usize]
    }
}

pub(super) fn generic_value(
    input: &[f32],
    layer: &coker_bytecode::ArchivedGenericLayer,
    reference: u16,
) -> Option<f32> {
    match reference {
        0..=0x7fff => input.get(reference as usize).copied(),
        0x8000..=0xfffe => layer
            .literals
            .get((reference - 0x8000) as usize)
            .map(|value| value.to_native()),
        u16::MAX => Some(1.0),
    }
}
fn generic_unary(op: &ArchivedNonlinearOp, a: f32) -> Option<f32> {
    Some(match op {
        ArchivedNonlinearOp::Identity => a,
        ArchivedNonlinearOp::Sin => crate::math::sinf(a),
        ArchivedNonlinearOp::Cos => crate::math::cosf(a),
        ArchivedNonlinearOp::Tan => crate::math::tanf(a),
        ArchivedNonlinearOp::ArcSin => crate::math::asinf(a),
        ArchivedNonlinearOp::ArcCos => crate::math::acosf(a),
        ArchivedNonlinearOp::ArcTan => crate::math::atanf(a),
        ArchivedNonlinearOp::Exp => crate::math::expf(a),
        ArchivedNonlinearOp::Sqrt => crate::math::sqrtf(a),
        ArchivedNonlinearOp::Log => crate::math::logf(a),
        ArchivedNonlinearOp::Abs => crate::math::fabsf(a),
        _ => return None,
    })
}

fn execute_bilinear(
    frame: &mut [f32],
    in_offset: usize,
    in_len: usize,
    out_offset: usize,
    out_len: usize,
    terms: &coker_bytecode::ArchivedBilinearTerms,
) -> Result<(), ExecuteError> {
    if terms.row_offsets.len() != out_len + 1
        || terms.left.len() != terms.right.len()
        || terms.left.len() != terms.coefficient.len()
        || frame.get(in_offset..in_offset + in_len).is_none()
        || frame.get(out_offset..out_offset + out_len).is_none()
    {
        return Err(ExecuteError::WorkspaceExhausted);
    }
    let input = unsafe { slice::from_raw_parts(frame.as_ptr().add(in_offset), in_len) };
    let output = unsafe { slice::from_raw_parts_mut(frame.as_mut_ptr().add(out_offset), out_len) };
    for (row, output) in output.iter_mut().enumerate() {
        let start = terms.row_offsets[row].to_native() as usize;
        let end = terms.row_offsets[row + 1].to_native() as usize;
        *output = terms.left[start..end]
            .iter()
            .zip(&terms.right[start..end])
            .zip(&terms.coefficient[start..end])
            .map(|((left, right), coefficient)| {
                coefficient.to_native()
                    * value(input, left.to_native())
                    * value(input, right.to_native())
            })
            .sum();
    }
    Ok(())
}

fn execute_residual(
    frame: &mut [f32],
    offset: usize,
    len: usize,
    terms: &coker_bytecode::ArchivedBilinearTerms,
) -> Result<(), ExecuteError> {
    if terms.row_offsets.len() != len + 1
        || terms.left.len() != terms.right.len()
        || terms.left.len() != terms.coefficient.len()
    {
        return Err(ExecuteError::WorkspaceExhausted);
    }
    let values = frame
        .get_mut(offset..offset + len)
        .ok_or(ExecuteError::WorkspaceExhausted)?;
    for row in 0..values.len() {
        let start = terms.row_offsets[row].to_native() as usize;
        let end = terms.row_offsets[row + 1].to_native() as usize;
        let sum = terms.left[start..end]
            .iter()
            .zip(&terms.right[start..end])
            .zip(&terms.coefficient[start..end])
            .map(|((left, right), coefficient)| {
                coefficient.to_native()
                    * value(values, left.to_native())
                    * value(values, right.to_native())
            })
            .sum::<f32>();
        values[row] += sum;
    }
    Ok(())
}

fn execute_generic(
    frame: &mut [f32],
    layer: &coker_bytecode::ArchivedGenericLayer,
) -> Result<(), ExecuteError> {
    let input_start = layer.in_offset.to_native() as usize;
    let input_len = layer.in_length.to_native() as usize;
    let output_start = layer.out_offset.to_native() as usize;
    let output_len = layer.out_length.to_native() as usize;
    if frame.get(input_start..input_start + input_len).is_none()
        || frame.get(output_start..output_start + output_len).is_none()
        || layer.ops.len() != output_len
    {
        return Err(ExecuteError::WorkspaceExhausted);
    }
    let input = unsafe { slice::from_raw_parts(frame.as_ptr().add(input_start), input_len) };
    let output =
        unsafe { slice::from_raw_parts_mut(frame.as_mut_ptr().add(output_start), output_len) };
    for (destination, row) in output.iter_mut().zip(layer.ops.iter()) {
        let a = generic_value(input, layer, row.first.to_native())
            .ok_or(ExecuteError::WorkspaceExhausted)?;
        let b = generic_value(input, layer, row.second.to_native())
            .ok_or(ExecuteError::WorkspaceExhausted)?;
        *destination = match row.op {
            ArchivedNonlinearOp::Identity
            | ArchivedNonlinearOp::Sin
            | ArchivedNonlinearOp::Cos
            | ArchivedNonlinearOp::Tan
            | ArchivedNonlinearOp::ArcSin
            | ArchivedNonlinearOp::ArcCos
            | ArchivedNonlinearOp::ArcTan
            | ArchivedNonlinearOp::Exp
            | ArchivedNonlinearOp::Sqrt
            | ArchivedNonlinearOp::Log
            | ArchivedNonlinearOp::Abs => generic_unary(&row.op, a).unwrap(),
            ArchivedNonlinearOp::Div => a / b,
            ArchivedNonlinearOp::Pow | ArchivedNonlinearOp::IntPow => crate::math::powf(a, b),
            ArchivedNonlinearOp::Atan2 => crate::math::atan2f(a, b),
        };
    }
    Ok(())
}

fn execute_case(
    frame: &mut [f32],
    layer: &coker_bytecode::ArchivedCaseLayer,
) -> Result<(), ExecuteError> {
    let input_start = layer.in_offset.to_native() as usize;
    let input_len = layer.in_length.to_native() as usize;
    let output_start = layer.out_offset.to_native() as usize;
    let output_len = layer.out_length.to_native() as usize;
    if frame.get(input_start..input_start + input_len).is_none()
        || frame.get(output_start..output_start + output_len).is_none()
    {
        return Err(ExecuteError::WorkspaceExhausted);
    }
    let input = unsafe { slice::from_raw_parts(frame.as_ptr().add(input_start), input_len) };
    let output =
        unsafe { slice::from_raw_parts_mut(frame.as_mut_ptr().add(output_start), output_len) };
    for (destination, row) in output.iter_mut().zip(layer.rows.iter()) {
        let left = value(input, row.left.to_native());
        let right = value(input, row.right.to_native());
        let selected = match row.comparison {
            ArchivedCaseOp::Equal => left == right,
            ArchivedCaseOp::LessThan => left < right,
            ArchivedCaseOp::LessEqual => left <= right,
        };
        *destination = value(
            input,
            if selected {
                row.then_value.to_native()
            } else {
                row.else_value.to_native()
            },
        );
    }
    Ok(())
}
#[allow(clippy::too_many_arguments)]
fn execute_call(
    archive: &ArchivedBytecodeModule,
    workspace: &mut [f32],
    caller_base: usize,
    caller_len: usize,
    callee_id: u16,
    inputs: &[coker_bytecode::ArchivedEvaluateInputBinding],
    outputs: &[coker_bytecode::ArchivedEvaluateOutputBinding],
    qp_storage: QpStorage,
    profile: &mut Option<&mut ProfileState<'_>>,
    tape: *mut f32,
    tape_len: usize,
    tape_cursor: &mut usize,
) -> Result<(), ExecuteError> {
    let callee = archive
        .program(callee_id)
        .ok_or(ExecuteError::WorkspaceExhausted)?;
    let callee_len = callee.local_scalar_slots.to_native() as usize;
    let callee_base = caller_base
        .checked_add(caller_len)
        .ok_or(ExecuteError::WorkspaceExhausted)?;
    if workspace
        .get(callee_base..callee_base + callee_len)
        .is_none()
        || inputs.len() != callee.input_specs().len()
        || outputs.len() != callee.output_specs().len()
    {
        return Err(ExecuteError::WorkspaceExhausted);
    }
    {
        let (_, from_caller) = workspace.split_at_mut(caller_base);
        let (caller, after_caller) = from_caller.split_at_mut(caller_len);
        let (callee_frame, _) = after_caller.split_at_mut(callee_len);
        for (binding, spec) in inputs.iter().zip(callee.input_specs()) {
            let destination = spec.workspace_offset.to_native() as usize;
            let len = spec.length.to_native() as usize;
            let target = callee_frame
                .get_mut(destination..destination + len)
                .ok_or(ExecuteError::WorkspaceExhausted)?;
            match binding {
                coker_bytecode::ArchivedEvaluateInputBinding::Workspace { offset } => target
                    .copy_from_slice(
                        caller
                            .get(offset.to_native() as usize..offset.to_native() as usize + len)
                            .ok_or(ExecuteError::WorkspaceExhausted)?,
                    ),
                coker_bytecode::ArchivedEvaluateInputBinding::Constant { start } => {
                    let values = archive
                        .constants
                        .get(start.to_native() as usize..start.to_native() as usize + len)
                        .ok_or(ExecuteError::WorkspaceExhausted)?;
                    for (destination, value) in target.iter_mut().zip(values) {
                        *destination = value.to_native();
                    }
                }
            }
        }
    }
    execute_program(
        archive,
        callee_id,
        workspace,
        callee_base,
        qp_storage,
        profile,
        tape,
        tape_len,
        tape_cursor,
    )?;
    let (_, from_caller) = workspace.split_at_mut(caller_base);
    let (caller, after_caller) = from_caller.split_at_mut(caller_len);
    let (callee_frame, _) = after_caller.split_at_mut(callee_len);
    for (binding, spec) in outputs.iter().zip(callee.output_specs()) {
        let source = spec.workspace_offset.to_native() as usize;
        let values = callee_frame
            .get(source..source + spec.length.to_native() as usize)
            .ok_or(ExecuteError::WorkspaceExhausted)?;
        #[cfg(feature = "autodiff")]
        if !tape.is_null() {
            let destination = binding.destination_offset.to_native() as usize;
            let len = spec.length.to_native() as usize;
            unsafe {
                super::autodiff::append_tape(
                    tape,
                    tape_len,
                    tape_cursor,
                    &caller[destination..destination + len],
                )?;
            }
        }
        caller
            .get_mut(
                binding.destination_offset.to_native() as usize
                    ..binding.destination_offset.to_native() as usize
                        + spec.length.to_native() as usize,
            )
            .ok_or(ExecuteError::WorkspaceExhausted)?
            .copy_from_slice(values);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn execute_qp_layer(
    // Scalar frames may include QP outputs, but never the state or solver arena.
    workspace: &mut [f32],
    frame_base: usize,
    layer: &coker_bytecode::ArchivedQpLayer,
    executable_id: u16,
    layer_index: usize,
    qp_storage: QpStorage,
    profile: &mut Option<&mut ProfileState<'_>>,
    tape: *mut f32,
    tape_len: usize,
    tape_cursor: &mut usize,
) -> Result<(), ExecuteError> {
    #[cfg(not(feature = "autodiff"))]
    let _ = (tape, tape_len, tape_cursor);
    let source = workspace.as_mut_ptr();
    let source_len = workspace.len();
    let output_offset = layer.output_region.byte_offset.to_native() as usize;
    let output_len = layer.output_region.byte_len.to_native() as usize / size_of::<f32>();
    // Preserve the active scalar borrow's provenance for in-frame output.
    // Otherwise validation places the whole output outside the scalar prefix.
    let output = if output_offset < core::mem::size_of_val(workspace) {
        if !output_offset.is_multiple_of(size_of::<f32>())
            || output_offset / size_of::<f32>() + output_len > source_len
        {
            return Err(ExecuteError::WorkspaceExhausted);
        }
        unsafe { source.add(output_offset / size_of::<f32>()) }
    } else {
        unsafe { qp_storage.base.add(output_offset).cast::<f32>() }
    };
    #[cfg(feature = "autodiff")]
    if !tape.is_null() {
        unsafe {
            super::autodiff::append_tape(
                tape,
                tape_len,
                tape_cursor,
                slice::from_raw_parts(output, output_len),
            )?;
        }
    }
    let solver_offset = layer.solver_region.byte_offset.to_native() as usize;
    let solver_len = layer.solver_region.byte_len.to_native() as usize;
    let solver_workspace =
        unsafe { slice::from_raw_parts_mut(qp_storage.base.add(solver_offset), solver_len) };
    let state_offset = layer.state_region.byte_offset.to_native() as usize;
    let mut clock = profile
        .as_deref_mut()
        .map(|state| &mut *state.clock as &mut dyn FnMut() -> u64);
    // SAFETY: validated regions keep state/arena disjoint from scalar source
    // and output. Source/output may overlap: the callee borrows source only
    // during coefficient gathering, then creates its output borrow afterwards.
    let (diagnostics, timing) = unsafe {
        crate::qp::execute_direct_layer_state(
            layer,
            qp_storage.base.add(state_offset).cast(),
            core::ptr::slice_from_raw_parts(source, source_len),
            frame_base,
            solver_workspace,
            core::ptr::slice_from_raw_parts_mut(output, output_len),
            clock.take(),
        )
    }
    .map_err(|source| ExecuteError::QpOperation {
        executable_id,
        layer_index,
        source,
    })?;
    let diagnostic = QpDiagnostic {
        executable_id,
        layer_index,
        status: diagnostics.status,
        iterations: diagnostics.iterations,
        primal_residual: diagnostics.primal_residual,
        dual_residual: diagnostics.dual_residual,
        certificate: diagnostics.certificate,
        output_valid: diagnostics.status == coker_qp::QpSolveStatus::Solved,
    };
    qp_storage.record(diagnostic)?;
    if !qp_storage.allow_unsolved && diagnostics.status != coker_qp::QpSolveStatus::Solved {
        return Err(qp_storage.outcome(diagnostic));
    }
    #[cfg(feature = "autodiff")]
    if !tape.is_null() {
        unsafe {
            super::autodiff::retain_qp(layer, qp_storage.base, tape, tape_len, tape_cursor)?;
            super::autodiff::append_tape(
                tape,
                tape_len,
                tape_cursor,
                // Decisions are already retained in the QP's x snapshot.
                slice::from_raw_parts(output, 1),
            )?;
        }
    }
    for binding in layer.public_output_bindings.iter() {
        let source_index = binding.source_offset.to_native() as usize;
        if source_index >= output_len {
            return Err(ExecuteError::WorkspaceExhausted);
        }
        let destination = frame_base
            .checked_add(binding.destination_offset.to_native() as usize)
            .ok_or(ExecuteError::WorkspaceExhausted)?;
        // Read a value before borrowing the destination: valid bindings may
        // copy an in-frame output to itself or another scalar frame slot.
        let value = unsafe { output.add(source_index).read() };
        if destination >= source_len {
            return Err(ExecuteError::WorkspaceExhausted);
        }
        #[cfg(feature = "autodiff")]
        if !tape.is_null() {
            unsafe {
                super::autodiff::append_tape(
                    tape,
                    tape_len,
                    tape_cursor,
                    workspace
                        .get(destination..destination + 1)
                        .ok_or(ExecuteError::WorkspaceExhausted)?,
                )?;
            }
        }
        unsafe {
            source.add(destination).write(value);
        }
    }
    if let Some(state) = profile.as_deref_mut() {
        state.report.qp_numeric_update += timing.numeric_update;
        state.report.qp_solve += timing.solve;
    }
    Ok(())
}
