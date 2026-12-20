pub(crate) fn validate_qp_fixed_workspace_regions(
    state: &QpWorkspaceRegion,
    solver: &QpWorkspaceRegion,
    plan: &QpSolverPlan,
    workspace_bytes: u32,
    workspace_alignment: u16,
    field_prefix: &'static str,
) -> Result<(), BytecodeError> {
    validate_qp_state_capacity(state.byte_len, plan.inequality_count)?;
    let state_end = validate_workspace_region(
        state,
        workspace_bytes,
        workspace_alignment as u32,
        field_prefix,
    )?;
    let solver_end = validate_workspace_region(
        solver,
        workspace_bytes,
        plan.workspace_alignment,
        "qp.solver_region",
    )?;
    if solver.byte_len != plan.total_bytes {
        return Err(BytecodeError::Decode(
            "qp.solver_region length must equal solver_plan.total_bytes".to_string(),
        ));
    }
    if state.byte_offset < solver_end && solver.byte_offset < state_end {
        return Err(BytecodeError::Decode(
            "QP state_region and solver_region must not overlap".to_string(),
        ));
    }
    validate_qp_fixed_plan(plan)
}

fn validate_qp_fixed_plan(plan: &QpSolverPlan) -> Result<(), BytecodeError> {
    plan.validate()?;
    let regions = [
        ("p_values", plan.p_values_offset, plan.p_values_len),
        ("e_values", plan.e_values_offset, plan.e_values_len),
        ("g_values", plan.g_values_offset, plan.g_values_len),
        ("linear", plan.linear_offset, plan.linear_len),
        ("equality_rhs", plan.equality_rhs_offset, plan.equality_rhs_len),
        ("inequality_rhs", plan.inequality_rhs_offset, plan.inequality_rhs_len),
        ("equality_scratch", plan.equality_scratch_offset, plan.equality_scratch_len),
        ("inequality_scratch", plan.inequality_scratch_offset, plan.inequality_scratch_len),
        ("primal", plan.primal_offset, plan.primal_len),
        ("dual", plan.dual_offset, plan.dual_len),
        ("kkt_values", plan.kkt_values_offset, plan.kkt_values_len),
        ("rhs", plan.rhs_offset, plan.rhs_len),
        ("ldl_scratch", plan.ldl_scratch_offset, plan.ldl_scratch_len),
        ("ldl_d", plan.ldl_d_offset, plan.ldl_d_len),
        ("ldl_work", plan.ldl_work_offset, plan.ldl_work_len),
        ("ldl_pattern", plan.ldl_pattern_offset, plan.ldl_pattern_len),
        ("ldl_flag", plan.ldl_flag_offset, plan.ldl_flag_len),
        ("ldl_column_counts", plan.ldl_column_counts_offset, plan.ldl_column_counts_len),
        ("ldl_row_indices", plan.ldl_row_indices_offset, plan.ldl_row_indices_len),
        ("ldl_values", plan.ldl_values_offset, plan.ldl_values_len),
        ("x", plan.x_offset, plan.x_len),
        ("y", plan.y_offset, plan.y_len),
        ("z", plan.z_offset, plan.z_len),
        ("s", plan.s_offset, plan.s_len),
        ("dz", plan.dz_offset, plan.dz_len),
        ("ds", plan.ds_offset, plan.ds_len),
        ("corrector", plan.corrector_offset, plan.corrector_len),
        ("dy", plan.dy_offset, plan.dy_len),
        ("predictor", plan.predictor_offset, plan.predictor_len),
        ("primal_residual", plan.primal_residual_offset, plan.primal_residual_len),
        ("dual_residual", plan.dual_residual_offset, plan.dual_residual_len),
    ];
    for (index, (name, offset, len)) in regions.iter().enumerate() {
        let end = offset.checked_add(*len).ok_or_else(|| {
            BytecodeError::Decode(format!("qp.solver_plan.{name} range overflows"))
        })?;
        if end > plan.total_bytes || !offset.is_multiple_of(plan.workspace_alignment) {
            return Err(BytecodeError::Decode(format!(
                "qp.solver_plan.{name} range or alignment is invalid"
            )));
        }
        if *len == 0 {
            continue;
        }
        for (other_name, other_offset, other_len) in regions.iter().skip(index + 1) {
            if *other_len != 0
                && *offset < other_offset.saturating_add(*other_len)
                && *other_offset < offset.saturating_add(*len)
            {
                return Err(BytecodeError::Decode(format!(
                    "qp.solver_plan.{name} overlaps {other_name}"
                )));
            }
        }
    }
    Ok(())
}

fn validate_workspace_region(
    region: &QpWorkspaceRegion,
    workspace_bytes: u32,
    alignment: u32,
    field: &'static str,
) -> Result<u32, BytecodeError> {
    if region.byte_len == 0 {
        return Err(BytecodeError::Decode(format!("{field} must be nonzero")));
    }
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(BytecodeError::Decode(format!(
            "{field} requires a valid workspace alignment"
        )));
    }
    if !region.byte_offset.is_multiple_of(alignment) {
        return Err(BytecodeError::Decode(format!(
            "{field} offset must respect alignment"
        )));
    }
    let end = region
        .byte_offset
        .checked_add(region.byte_len)
        .ok_or_else(|| BytecodeError::Decode(format!("{field} byte range overflows u32")))?;
    if end > workspace_bytes {
        return Err(BytecodeError::Decode(format!(
            "{field} byte range exceeds module workspace"
        )));
    }
    Ok(end)
}
pub(crate) fn validate_archived_qp_fixed_workspace_regions(
    state: &ArchivedQpWorkspaceRegion,
    solver: &ArchivedQpWorkspaceRegion,
    plan: &ArchivedQpSolverPlan,
    workspace_bytes: u32,
    workspace_alignment: u16,
) -> Result<(), BytecodeError> {
    let state_offset = state.byte_offset.to_native();
    let state_len = state.byte_len.to_native();
    let solver_offset = solver.byte_offset.to_native();
    let solver_len = solver.byte_len.to_native();
    let total = plan.total_bytes.to_native();
    let alignment = plan.workspace_alignment.to_native();
    validate_qp_state_capacity(state_len, plan.inequality_count.to_native())?;
    validate_archived_workspace_region(
        state_offset,
        state_len,
        workspace_bytes,
        workspace_alignment as u32,
        "qp.state_region",
    )?;
    validate_archived_workspace_region(
        solver_offset,
        solver_len,
        workspace_bytes,
        alignment,
        "qp.solver_region",
    )?;
    if solver_len != total {
        return Err(BytecodeError::Decode(
            "qp.solver_region length must equal solver_plan.total_bytes".to_string(),
        ));
    }
    if state_offset < solver_offset + solver_len && solver_offset < state_offset + state_len {
        return Err(BytecodeError::Decode(
            "QP state_region and solver_region must not overlap".to_string(),
        ));
    }
    Ok(())
}

fn validate_archived_workspace_region(
    offset: u32,
    len: u32,
    workspace_bytes: u32,
    alignment: u32,
    field: &'static str,
) -> Result<(), BytecodeError> {
    if len == 0 {
        return Err(BytecodeError::Decode(format!("{field} must be nonzero")));
    }
    if alignment == 0 || !alignment.is_power_of_two() || !offset.is_multiple_of(alignment) {
        return Err(BytecodeError::Decode(format!(
            "{field} offset must respect alignment"
        )));
    }
    if offset
        .checked_add(len)
        .filter(|end| *end <= workspace_bytes)
        .is_none()
    {
        return Err(BytecodeError::Decode(format!(
            "{field} byte range exceeds module workspace"
        )));
    }
    Ok(())
}

fn validate_qp_state_capacity(byte_len: u32, inequality_count: u32) -> Result<(), BytecodeError> {
    let required = QpStateStorage::required_byte_len(inequality_count).ok_or_else(|| {
        BytecodeError::Decode("qp.state_region minimum size overflows u32".to_string())
    })?;
    if byte_len < required {
        return Err(BytecodeError::Decode(
            "qp.state_region must contain the state header and inequality row scales".to_string(),
        ));
    }
    Ok(())
}




