
pub(crate) fn validate_spec_range(
    offset: u32,
    length: u16,
    capacity: u32,
    field: &'static str,
) -> Result<(), BytecodeError> {
    let end = offset
        .checked_add(u32::from(length))
        .ok_or_else(|| BytecodeError::Decode(format!("{field} range overflows u32")))?;
    if end > capacity {
        return Err(BytecodeError::Decode(format!(
            "{field} range exceeds declared workspace capacity"
        )));
    }
    Ok(())
}



pub(crate) fn validate_bytecode_module_semantics(
    module: &BytecodeModule,
) -> Result<(), BytecodeError> {
    if module.entry_program().is_none() {
        return Err(BytecodeError::Decode(
            "bytecode module must contain an ordinary entry program at index 0".to_string(),
        ));
    }
    for executable in &module.executables {
        match executable {
            Executable::Program(program) => {
                for layer in &program.intermediate_layers {
                    validate_owned_program_call_layer(module, program, layer)?;
                }
            }
        }
    }
    validate_owned_qp_workspace_ownership(module)?;
    Ok(())
}


pub(crate) fn validate_archived_bytecode_module_semantics(
    module: &ArchivedBytecodeModule,
) -> Result<(), BytecodeError> {
    if module.entry_program().is_none() {
        return Err(BytecodeError::Decode(
            "bytecode module must contain an ordinary entry program at index 0".to_string(),
        ));
    }
    for executable in module.executables.iter() {
        let ArchivedExecutable::Program(program) = executable;
        for layer in program.intermediate_layers.iter() {
            validate_archived_program_call_layer(module, program, layer)?;
        }
    }
    validate_archived_qp_workspace_ownership(module)?;
    Ok(())
}

fn validate_owned_program_call_layer(
    module: &BytecodeModule,
    caller: &Program,
    layer: &Layer,
) -> Result<(), BytecodeError> {
    match layer {
        Layer::Bilinear(layer) => {
            validate_disjoint_layer(
                layer.in_offset,
                layer.in_length,
                layer.out_offset,
                layer.out_length,
                caller.local_scalar_slots,
                "bilinear",
            )?;
            validate_owned_bilinear_terms(&layer.terms, layer.in_length, layer.out_length)
        }
        Layer::ResidualBilinear(layer) => {
            validate_spec_range(
                layer.inout_offset,
                layer.inout_length,
                caller.local_scalar_slots,
                "residual in/out",
            )?;
            validate_owned_bilinear_terms(&layer.terms, layer.inout_length, layer.inout_length)
        }
        Layer::Gather(layer) => {
            let length = u16::try_from(layer.source_offsets.len()).map_err(|_| {
                BytecodeError::Decode("gather output length exceeds u16".to_string())
            })?;
            validate_spec_range(
                layer.destination_offset,
                length,
                caller.local_scalar_slots,
                "gather output",
            )?;
            if layer
                .source_offsets
                .iter()
                .any(|source| *source >= caller.local_scalar_slots)
            {
                return Err(BytecodeError::Decode(
                    "gather source exceeds workspace".to_string(),
                ));
            }
            Ok(())
        }
        Layer::Generic(layer) => {
            validate_disjoint_layer(
                layer.in_offset,
                layer.in_length,
                layer.out_offset,
                layer.out_length,
                caller.local_scalar_slots,
                "generic",
            )?;
            if layer.ops.len() != usize::from(layer.out_length) {
                return Err(BytecodeError::Decode(
                    "generic row count must match output length".to_string(),
                ));
            }
            validate_generic_rows(
                layer.ops.iter().map(|row| (row.first, row.second, row.op.nonlinear_arity())),
                layer.in_length,
                layer.literals.len(),
            )
        }
        Layer::Case(layer) => {
            validate_disjoint_layer(
                layer.in_offset,
                layer.in_length,
                layer.out_offset,
                layer.out_length,
                caller.local_scalar_slots,
                "case",
            )?;
            if layer.rows.len() != usize::from(layer.out_length)
                || layer.rows.iter().any(|row| {
                    row.left >= layer.in_length
                        || row.right >= layer.in_length
                        || row.then_value >= layer.in_length
                        || row.else_value >= layer.in_length
                })
            {
                return Err(BytecodeError::Decode(
                    "case rows do not match declared ranges".to_string(),
                ));
            }
            Ok(())
        }
        Layer::Evaluate(layer) => {
            let callee = module.program(layer.callee_function_id).ok_or_else(|| {
                BytecodeError::Decode("ordinary evaluate layer must target a Program".to_string())
            })?;
            if layer.input_bindings.len() != callee.input_specs.len()
                || layer.output_bindings.len() != callee.output_specs.len()
            {
                return Err(BytecodeError::Decode(
                    "evaluate binding count does not match callee".to_string(),
                ));
            }
            for (binding, spec) in layer.input_bindings.iter().zip(&callee.input_specs) {
                match binding {
                    EvaluateInputBinding::Workspace { offset } => validate_spec_range(
                        *offset,
                        spec.length,
                        caller.local_scalar_slots,
                        "evaluate input",
                    )?,
                    EvaluateInputBinding::Constant { start }
                        if start.checked_add(u32::from(spec.length))
                            <= Some(module.constants.len() as u32) => {}
                    EvaluateInputBinding::Constant { .. } => {
                        return Err(BytecodeError::Decode(
                            "evaluate constant exceeds module constants".to_string(),
                        ))
                    }
                }
            }
            for (binding, spec) in layer.output_bindings.iter().zip(&callee.output_specs) {
                validate_spec_range(
                    binding.destination_offset,
                    spec.length,
                    caller.local_scalar_slots,
                    "evaluate output",
                )?;
            }
            Ok(())
        }
        Layer::Qp(layer) => {
            validate_qp_fixed_workspace_regions(
                &layer.state_region,
                &layer.solver_region,
                &layer.solver_plan,
                module.workspace.byte_len,
                module.workspace.alignment,
                "qp.state_region",
            )?;
            validate_qp_output_bindings(
                &layer.public_output_bindings,
                layer.output_len(),
                caller.local_scalar_slots,
            )
        }
    }
}

fn validate_archived_program_call_layer(
    module: &ArchivedBytecodeModule,
    caller: &ArchivedProgram,
    layer: &ArchivedLayer,
) -> Result<(), BytecodeError> {
    match layer {
        ArchivedLayer::Generic(generic) => {
            let input_len = generic.in_length.to_native();
            let literal_len = generic.literals.len();
            if generic.ops.len() != generic.out_length.to_native() as usize {
                return Err(BytecodeError::Decode(
                    "generic row count must match output length".to_string(),
                ));
            }
            for row in generic.ops.iter() {
                let arity = match row.op {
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
                    | ArchivedNonlinearOp::Abs => 1,
                    ArchivedNonlinearOp::Div
                    | ArchivedNonlinearOp::Pow
                    | ArchivedNonlinearOp::IntPow
                    | ArchivedNonlinearOp::Atan2 => 2,
                };
                if !validate_generic_reference(row.first.to_native(), input_len, literal_len)
                    || !validate_generic_reference(row.second.to_native(), input_len, literal_len)
                    || row.first.to_native() == u16::MAX
                    || (arity == 1 && row.second.to_native() != u16::MAX)
                    || (arity == 2 && row.second.to_native() == u16::MAX)
                {
                    return Err(BytecodeError::Decode(
                        "generic operand reference is invalid".to_string(),
                    ));
                }
            }
            Ok(())
        }
        ArchivedLayer::Qp(qp) => {
            validate_archived_qp_fixed_workspace_regions(
                &qp.state_region,
                &qp.solver_region,
                &qp.solver_plan,
                module.workspace.byte_len.to_native(),
                module.workspace.alignment.to_native(),
            )?;
            validate_archived_qp_output_bindings(
                &qp.public_output_bindings,
                qp.n.to_native().saturating_add(1),
                caller.local_scalar_slots.to_native(),
            )
        }
        _ => Ok(()),
    }
}
fn validate_qp_output_bindings(
    bindings: &[QpOutputBinding],
    output_len: u32,
    local_scalar_slots: u32,
) -> Result<(), BytecodeError> {
    for binding in bindings {
        if binding.source_offset >= output_len || binding.destination_offset >= local_scalar_slots {
            return Err(BytecodeError::Decode(
                "QP public output binding exceeds its source or local frame".to_string(),
            ));
        }
    }
    Ok(())
}

fn validate_archived_qp_output_bindings(
    bindings: &[ArchivedQpOutputBinding],
    output_len: u32,
    local_scalar_slots: u32,
) -> Result<(), BytecodeError> {
    for binding in bindings.iter() {
        if binding.source_offset.to_native() >= output_len
            || binding.destination_offset.to_native() >= local_scalar_slots
        {
            return Err(BytecodeError::Decode(
                "QP public output binding exceeds its source or local frame".to_string(),
            ));
        }
    }
    Ok(())
}

fn validate_owned_qp_workspace_ownership(
    module: &BytecodeModule,
) -> Result<(), BytecodeError> {
    let mut regions = Vec::new();
    for executable in &module.executables {
        let Executable::Program(program) = executable;
        for layer in &program.intermediate_layers {
            let Layer::Qp(qp) = layer else { continue };
            regions.extend([
                ("coefficient_region", qp.coefficient_region),
                ("output_region", qp.output_region),
                ("state_region", qp.state_region),
                ("solver_region", qp.solver_region),
            ]);
        }
    }
    for (index, (field, region)) in regions.iter().enumerate() {
        for (other_field, other) in regions.iter().skip(index + 1) {
            if region.byte_len != 0
                && other.byte_len != 0
                && region.byte_offset < other.byte_offset + other.byte_len
                && other.byte_offset < region.byte_offset + region.byte_len
            {
                return Err(BytecodeError::Decode(format!(
                    "QP workspace regions {field} and {other_field} must not overlap"
                )));
            }
        }
    }
    Ok(())
}

fn validate_archived_qp_workspace_ownership(
    module: &ArchivedBytecodeModule,
) -> Result<(), BytecodeError> {
    let mut regions = Vec::new();
    for executable in module.executables.iter() {
        let ArchivedExecutable::Program(program) = executable;
        for layer in program.intermediate_layers.iter() {
            let ArchivedLayer::Qp(qp) = layer else { continue };
            regions.extend([
                ("coefficient_region", qp.coefficient_region.byte_offset.to_native(), qp.coefficient_region.byte_len.to_native()),
                ("output_region", qp.output_region.byte_offset.to_native(), qp.output_region.byte_len.to_native()),
                ("state_region", qp.state_region.byte_offset.to_native(), qp.state_region.byte_len.to_native()),
                ("solver_region", qp.solver_region.byte_offset.to_native(), qp.solver_region.byte_len.to_native()),
            ]);
        }
    }
    for (index, (field, offset, len)) in regions.iter().enumerate() {
        for (other_field, other_offset, other_len) in regions.iter().skip(index + 1) {
            if *len != 0
                && *other_len != 0
                && *offset < other_offset.saturating_add(*other_len)
                && *other_offset < offset.saturating_add(*len)
            {
                return Err(BytecodeError::Decode(format!(
                    "QP workspace regions {field} and {other_field} must not overlap"
                )));
            }
        }
    }
    Ok(())
}


fn validate_generic_reference(reference: u16, input_len: u16, literal_len: usize) -> bool {
    match reference {
        0..=0x7fff => reference < input_len,
        0x8000..=0xfffe => usize::from(reference - 0x8000) < literal_len,
        u16::MAX => true,
    }
}

fn validate_generic_rows(
    rows: impl Iterator<Item = (u16, u16, u8)>,
    input_len: u16,
    literal_len: usize,
) -> Result<(), BytecodeError> {
    for (first, second, arity) in rows {
        if first == u16::MAX
            || !validate_generic_reference(first, input_len, literal_len)
            || !validate_generic_reference(second, input_len, literal_len)
            || (arity == 1 && second != u16::MAX)
            || (arity == 2 && second == u16::MAX)
        {
            return Err(BytecodeError::Decode(
                "generic operand reference is invalid".to_string(),
            ));
        }
    }
    Ok(())
}


fn validate_disjoint_layer(
    input_offset: u32,
    input_length: u16,

    output_offset: u32,
    output_length: u16,
    workspace_size: u32,
    layer: &'static str,
) -> Result<(), BytecodeError> {
    validate_spec_range(input_offset, input_length, workspace_size, layer)?;
    validate_spec_range(output_offset, output_length, workspace_size, layer)?;
    let input_end = input_offset + u32::from(input_length);
    let output_end = output_offset + u32::from(output_length);
    if input_offset < output_end && output_offset < input_end {
        return Err(BytecodeError::Decode(format!(
            "{layer} input and output ranges overlap"
        )));
    }
    Ok(())
}
fn validate_owned_bilinear_terms(
    terms: &BilinearTerms,
    input_length: u16,
    output_length: u16,
) -> Result<(), BytecodeError> {
    if terms.row_offsets.len() != usize::from(output_length) + 1
        || terms.left.len() != terms.right.len()
        || terms.left.len() != terms.coefficient.len()
        || terms.row_offsets.first().copied() != Some(0)
        || terms.row_offsets.last().copied() != Some(terms.left.len() as u32)
        || terms.row_offsets.windows(2).any(|window| window[0] > window[1])
        || terms.row_offsets.iter().any(|offset| *offset as usize > terms.left.len())
        || terms
            .left
            .iter()
            .chain(&terms.right)
            .any(|index| *index != u16::MAX && *index >= input_length)
    {
        return Err(BytecodeError::Decode(
            "bilinear terms do not match declared input/output spans".to_string(),
        ));
    }
    Ok(())
}
