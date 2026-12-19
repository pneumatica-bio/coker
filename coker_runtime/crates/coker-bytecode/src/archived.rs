use super::*;
#[cfg(feature = "std")]
use core::mem::align_of;
use rkyv::access_unchecked;
#[cfg(feature = "std")]
use rkyv::rancor::Error as RkyvError;

mod layers;
mod module;
mod qp_layer;

/// Binds a trusted compact bytecode archive without validating it.
///
/// # Safety
///
/// `bytes` must satisfy the current compact header/schema (including the exact
/// admitted QP visit count in bytes 12..16), complete archive structure and
/// ordinary/QP semantics, remain immutable for the returned lifetime, and
/// preserve every archived type's alignment. Provenance is not validation.
pub unsafe fn bind_module(bytes: &[u8]) -> &ArchivedBytecodeModule {
    let payload_start = trusted_payload_start(bytes);
    // SAFETY: required by this function's safety contract.
    unsafe { access_unchecked(&bytes[payload_start..]) }
}

/// Binds a trusted eval+autodiff bytecode archive without validating it.
///
/// # Safety
///
/// `bytes` must satisfy the current autodiff header/schema (including the exact
/// admitted QP visit count in bytes 12..16), complete archive structure,
/// ordinary/QP semantics and derivative layout, remain immutable for the
/// returned lifetime, and preserve every archived type's alignment.
pub unsafe fn bind_autodiff_module(bytes: &[u8]) -> &ArchivedAutodiffBytecodeModule {
    let payload_start = trusted_payload_start(bytes);
    // SAFETY: required by this function's safety contract.
    unsafe { access_unchecked(&bytes[payload_start..]) }
}

fn trusted_payload_start(bytes: &[u8]) -> usize {
    // Trusted callers guarantee a complete header with valid encoded alignment.
    payload_start_offset(u16::from_le_bytes([bytes[10], bytes[11]]) as usize)
}

#[cfg(feature = "std")]
pub(crate) fn validate_archived_autodiff_layout(
    module: &ArchivedAutodiffBytecodeModule,
    owned: &BytecodeModule,
) -> Result<(), BytecodeError> {
    let layout = &module.layout;
    let alignment = layout.alignment.to_native();
    let byte_len = layout.byte_len.to_native();
    let workspace = &module.module.workspace;
    if alignment == 0
        || !alignment.is_power_of_two()
        || alignment != workspace.alignment.to_native()
        || layout.reverse_tape.byte_len.to_native() != required_reverse_tape_bytes(owned)?
        || layout.tangent.byte_len.to_native() != workspace.byte_len.to_native()
        || layout.primal.byte_offset.to_native() != 0
        || layout.primal.byte_len.to_native() != workspace.byte_len.to_native()
        || !byte_len.is_multiple_of(u32::from(alignment))
    {
        return Err(BytecodeError::Decode(
            "invalid autodiff layout header".into(),
        ));
    }
    let reverse_tape_offset = workspace
        .byte_len
        .to_native()
        .checked_add(alignment as u32 - 1)
        .map(|value| value / alignment as u32 * alignment as u32)
        .ok_or_else(|| BytecodeError::Decode("autodiff layout overflow".into()))?;
    if layout.reverse_tape.byte_offset.to_native() != reverse_tape_offset {
        return Err(BytecodeError::Decode("invalid reverse tape offset".into()));
    }
    let mut regions = vec![&layout.primal, &layout.reverse_tape, &layout.tangent];
    let Some(qp) = layout.qp.as_ref() else {
        if module.module.executables.iter().any(|executable| {
            let ArchivedExecutable::Program(program) = executable;
            program
                .intermediate_layers
                .iter()
                .any(|layer| matches!(layer, ArchivedLayer::Qp(_)))
        }) {
            return Err(BytecodeError::Decode(
                "QP layer requires derivative metadata".into(),
            ));
        }
        for region in &regions {
            validate_archived_region(region, alignment, byte_len)?;
        }
        for (index, region) in regions.iter().enumerate() {
            for other in &regions[index + 1..] {
                if archived_regions_overlap(region, other) {
                    return Err(BytecodeError::Decode("overlapping autodiff regions".into()));
                }
            }
        }
        return Ok(());
    };
    let scratch = &qp.scratch;
    regions.extend([
        &scratch.kkt_matrix,
        &scratch.rhs,
        &scratch.active_rows,
        &scratch.active_index,
        &scratch.ax,
        &scratch.px,
        &scratch.dp,
        &scratch.dq,
        &scratch.de,
        &scratch.dg,
        &scratch.dd,
        &scratch.dh,
        &scratch.dr,
    ]);
    for region in &regions {
        validate_archived_region(region, alignment, byte_len)?;
    }
    for (index, region) in regions.iter().enumerate() {
        for other in &regions[index + 1..] {
            if archived_regions_overlap(region, other) {
                return Err(BytecodeError::Decode("overlapping autodiff regions".into()));
            }
        }
    }
    let mut qp_count = 0usize;
    for (executable_id, executable) in module.module.executables.iter().enumerate() {
        let ArchivedExecutable::Program(program) = executable;
        for (layer_index, layer) in program.intermediate_layers.iter().enumerate() {
            let ArchivedLayer::Qp(qp_layer) = layer else {
                continue;
            };
            qp_count += 1;
            let plan_index = qp_layer
                .derivative_plan_index
                .as_ref()
                .ok_or_else(|| {
                    BytecodeError::Decode("QP layer does not identify a derivative plan".into())
                })?
                .to_native() as usize;
            if !matches!(
                qp.plans.get(plan_index),
                Some(plan)
                    if plan.executable_id.to_native() as usize == executable_id
                        && plan.layer_index.to_native() as usize == layer_index
            ) {
                return Err(BytecodeError::Decode(
                    "QP derivative plan does not identify its QP layer".into(),
                ));
            }
            let dimension = u64::from(qp_layer.n.to_native())
                .checked_add(u64::from(qp_layer.m.to_native()))
                .ok_or_else(|| BytecodeError::Decode("QP derivative dimension overflow".into()))?;
            let required = [
                dimension
                    .checked_mul(dimension)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or_else(|| {
                        BytecodeError::Decode("QP derivative scratch overflow".into())
                    })?,
                dimension.checked_mul(4).ok_or_else(|| {
                    BytecodeError::Decode("QP derivative scratch overflow".into())
                })?,
                u64::from(qp_layer.m.to_native())
                    .checked_mul(core::mem::size_of::<usize>() as u64)
                    .ok_or_else(|| {
                        BytecodeError::Decode("QP derivative scratch overflow".into())
                    })?,
                u64::from(qp_layer.m.to_native())
                    .checked_mul(core::mem::size_of::<usize>() as u64)
                    .ok_or_else(|| {
                        BytecodeError::Decode("QP derivative scratch overflow".into())
                    })?,
                u64::from(qp_layer.m.to_native())
                    .checked_mul(4)
                    .ok_or_else(|| {
                        BytecodeError::Decode("QP derivative scratch overflow".into())
                    })?,
                u64::from(qp_layer.n.to_native())
                    .checked_mul(4)
                    .ok_or_else(|| {
                        BytecodeError::Decode("QP derivative scratch overflow".into())
                    })?,
                (qp_layer.coefficients.p.len() as u64)
                    .checked_mul(4)
                    .ok_or_else(|| {
                        BytecodeError::Decode("QP derivative scratch overflow".into())
                    })?,
                u64::from(qp_layer.n.to_native())
                    .checked_mul(4)
                    .ok_or_else(|| {
                        BytecodeError::Decode("QP derivative scratch overflow".into())
                    })?,
                (qp_layer.coefficients.e.len() as u64)
                    .checked_mul(4)
                    .ok_or_else(|| {
                        BytecodeError::Decode("QP derivative scratch overflow".into())
                    })?,
                (qp_layer.coefficients.g.len() as u64)
                    .checked_mul(4)
                    .ok_or_else(|| {
                        BytecodeError::Decode("QP derivative scratch overflow".into())
                    })?,
                u64::from(qp_layer.e_pattern.nrows.to_native())
                    .checked_mul(4)
                    .ok_or_else(|| {
                        BytecodeError::Decode("QP derivative scratch overflow".into())
                    })?,
                u64::from(qp_layer.g_pattern.nrows.to_native())
                    .checked_mul(4)
                    .ok_or_else(|| {
                        BytecodeError::Decode("QP derivative scratch overflow".into())
                    })?,
                4,
            ];
            let available = [
                scratch.kkt_matrix.byte_len.to_native(),
                scratch.rhs.byte_len.to_native(),
                scratch.active_rows.byte_len.to_native(),
                scratch.active_index.byte_len.to_native(),
                scratch.ax.byte_len.to_native(),
                scratch.px.byte_len.to_native(),
                scratch.dp.byte_len.to_native(),
                scratch.dq.byte_len.to_native(),
                scratch.de.byte_len.to_native(),
                scratch.dg.byte_len.to_native(),
                scratch.dd.byte_len.to_native(),
                scratch.dh.byte_len.to_native(),
                scratch.dr.byte_len.to_native(),
            ];
            if required
                .iter()
                .zip(available)
                .any(|(required, available)| *required > u64::from(available))
            {
                return Err(BytecodeError::Decode(
                    "QP derivative scratch is smaller than compiled QP requirements".into(),
                ));
            }
        }
    }
    if qp_count == 0 || qp.plans.len() != qp_count {
        return Err(BytecodeError::Decode(
            "QP derivative plan does not match QP layer count".into(),
        ));
    }
    for plan in qp.plans.iter() {
        if !plan.active_tolerance.to_native().is_finite()
            || plan.active_tolerance.to_native() < 0.0
            || !plan.pivot_tolerance.to_native().is_finite()
            || plan.pivot_tolerance.to_native() <= 0.0
        {
            return Err(BytecodeError::Decode(
                "invalid QP derivative tolerances".into(),
            ));
        }
    }
    Ok(())
}

#[cfg(feature = "std")]
fn archived_regions_overlap(
    left: &ArchivedAutodiffMemoryRegion,
    right: &ArchivedAutodiffMemoryRegion,
) -> bool {
    let left_start = left.byte_offset.to_native();
    let left_end = left_start + left.byte_len.to_native();
    let right_start = right.byte_offset.to_native();
    let right_end = right_start + right.byte_len.to_native();
    left.byte_len.to_native() != 0
        && right.byte_len.to_native() != 0
        && left_start < right_end
        && right_start < left_end
}

#[cfg(feature = "std")]
fn validate_archived_region(
    region: &ArchivedAutodiffMemoryRegion,
    layout_alignment: u16,
    layout_len: u32,
) -> Result<(), BytecodeError> {
    let offset = region.byte_offset.to_native();
    let len = region.byte_len.to_native();
    let alignment = region.alignment.to_native();
    if alignment != layout_alignment
        || alignment == 0
        || !offset.is_multiple_of(u32::from(alignment))
        || !len.is_multiple_of(4)
        || offset.checked_add(len).is_none()
        || offset + len > layout_len
    {
        return Err(BytecodeError::Decode("invalid autodiff region".into()));
    }
    Ok(())
}

/// External host admission deliberately deserializes after rkyv structural
/// checks, reusing the complete layer/plan validators rather than trusting
/// archived metadata or maintaining a reduced second semantic validator.
/// Owned finalization validates its private source in the encoder instead;
/// structural admission of that exact encoding does not rebuild this graph.
#[cfg(feature = "std")]
pub(crate) fn validate_complete_module(
    archive: &ArchivedBytecodeModule,
    profile: BytecodeProfile,
) -> Result<BytecodeModule, ArtifactLoadError> {
    let module = rkyv::deserialize::<BytecodeModule, RkyvError>(archive).map_err(|error| {
        ArtifactLoadError::ArchiveStructure {
            profile,
            detail: error.to_string(),
        }
    })?;
    validate_complete_owned_module(&module, profile)?;
    Ok(module)
}

#[cfg(feature = "std")]
pub(crate) fn validate_complete_owned_module(
    module: &BytecodeModule,
    profile: BytecodeProfile,
) -> Result<(), ArtifactLoadError> {
    let ordinary = |source| ArtifactLoadError::Semantics {
        kind: ArtifactValidationKind::Ordinary,
        executable_id: None,
        layer_index: None,
        source,
    };
    let invalid = |detail: &str| BytecodeError::Decode(detail.into());
    let alignment = module.workspace.alignment;
    if alignment < align_of::<f32>() as u16
        || !alignment.is_power_of_two()
        || !module.workspace.byte_len.is_multiple_of(4)
        || module.executables.is_empty()
        || module.executables.len() > ARCHIVE_MAX_FUNCTIONS
    {
        return Err(ordinary(invalid(
            "invalid module workspace or executable count",
        )));
    }
    // Check every IO range before layer validators or graph traversal use it.
    for (id, executable) in module.executables.iter().enumerate() {
        let Executable::Program(program) = executable;
        let range_error = |source| ArtifactLoadError::Semantics {
            kind: ArtifactValidationKind::Ordinary,
            executable_id: Some(id as u16),
            layer_index: None,
            source,
        };
        if program.local_scalar_slots > module.workspace.byte_len / 4 {
            return Err(range_error(invalid("local frame exceeds module workspace")));
        }
        for spec in &program.input_specs {
            validate_spec_range(
                spec.workspace_offset,
                spec.length,
                program.local_scalar_slots,
                "input",
            )
            .map_err(range_error)?;
        }
        for spec in &program.output_specs {
            validate_spec_range(
                spec.workspace_offset,
                spec.length,
                program.local_scalar_slots,
                "output",
            )
            .map_err(range_error)?;
        }
        for (index, layer) in program.intermediate_layers.iter().enumerate() {
            if let Layer::Evaluate(call) = layer {
                let callee = module
                    .program(call.callee_function_id)
                    .ok_or_else(|| range_error(invalid("evaluate target is out of bounds")))?;
                for (binding, spec) in call.input_bindings.iter().zip(&callee.input_specs) {
                    if let EvaluateInputBinding::Constant { start } = binding {
                        if start
                            .checked_add(u32::from(spec.length))
                            .is_none_or(|end| end as usize > module.constants.len())
                        {
                            return Err(range_error(invalid(
                                "evaluate constant range exceeds constants",
                            )));
                        }
                    }
                }
            }
            if let Layer::Qp(qp) = layer {
                validate_complete_qp(qp, module, program.local_scalar_slots, profile).map_err(
                    |source| ArtifactLoadError::Semantics {
                        kind: ArtifactValidationKind::QpPlan,
                        executable_id: Some(id as u16),
                        layer_index: Some(index),
                        source,
                    },
                )?;
            }
        }
    }
    // Resolve leaves first: no recursive validation on attacker-controlled calls.
    let count = module.executables.len();
    let mut frame_slots = vec![None; count];
    let mut depths = vec![0usize; count];
    let mut resolved = 0;
    while resolved < count {
        let mut advanced = false;
        for (id, executable) in module.executables.iter().enumerate() {
            if frame_slots[id].is_some() {
                continue;
            }
            let Executable::Program(program) = executable;
            let mut child_slots = 0u32;
            let mut depth = 1usize;
            let mut ready = true;
            for layer in &program.intermediate_layers {
                let Layer::Evaluate(call) = layer else {
                    continue;
                };
                let target = call.callee_function_id as usize;
                let Some(slots) = frame_slots[target] else {
                    ready = false;
                    break;
                };
                child_slots = child_slots.max(slots);
                depth = depth.max(depths[target] + 1);
            }
            if !ready {
                continue;
            }
            if depth > ARCHIVE_MAX_FRAME_DEPTH {
                return Err(ordinary(invalid("call graph exceeds maximum frame depth")));
            }
            let slots = program
                .local_scalar_slots
                .checked_add(child_slots)
                .ok_or_else(|| ordinary(invalid("call frame size overflows")))?;
            if slots > module.workspace.byte_len / 4 {
                return Err(ordinary(invalid("nested call frames exceed workspace")));
            }
            frame_slots[id] = Some(slots);
            depths[id] = depth;
            resolved += 1;
            advanced = true;
        }
        if !advanced {
            return Err(ordinary(invalid("recursive evaluate call graph")));
        }
    }
    module.validate_semantics().map_err(ordinary)?;
    // Persistent typed solver storage must never overlap ordinary call frames.
    let root_slots = frame_slots[0].expect("resolved entry");
    for executable in &module.executables {
        let Executable::Program(program) = executable;
        for layer in &program.intermediate_layers {
            let Layer::Qp(qp) = layer else { continue };
            if qp.state_region.byte_offset < root_slots * 4
                || qp.solver_region.byte_offset < root_slots * 4
            {
                return Err(ordinary(invalid(
                    "persistent QP state overlaps ordinary call frames",
                )));
            }
        }
    }
    Ok(())
}

#[cfg(feature = "std")]
fn validate_complete_qp(
    qp: &QpLayer,
    module: &BytecodeModule,
    local_scalar_slots: u32,
    profile: BytecodeProfile,
) -> Result<(), BytecodeError> {
    let invalid = |detail: &str| BytecodeError::Decode(detail.into());
    let plan = &qp.solver_plan;
    // Reuse full solver-plan header, settings, CSC, exact maps, symbolic LDL,
    // permutation, numeric buffer sizes and retained-region validation.
    validate_qp_fixed_workspace_regions(
        &qp.state_region,
        &qp.solver_region,
        plan,
        module.workspace.byte_len,
        module.workspace.alignment,
        "qp.state_region",
    )?;
    qp.parameters.validate()?;
    if !(qp.state_region.byte_offset as usize).is_multiple_of(align_of::<QpStateStorage>())
        || (module.workspace.alignment as usize) < align_of::<QpStateStorage>()
        || plan.workspace_alignment < 4
    {
        return Err(invalid("QP state storage size/alignment is invalid"));
    }
    validate_plan_storage_and_ordering(plan)?;
    if qp.parameters != plan.parameters
        || qp.p_pattern != plan.ldl_plan.p_pattern
        || qp.e_pattern != plan.ldl_plan.e_pattern
        || qp.g_pattern != plan.ldl_plan.g_pattern
        || qp.n != qp.p_pattern.ncols
        || qp.n != qp.p_pattern.nrows
        || qp.e_pattern.ncols != qp.n
        || qp.g_pattern.ncols != qp.n
        || qp.e_pattern.nrows.checked_add(qp.g_pattern.nrows) != Some(qp.m)
        || plan.equality_count != qp.e_pattern.nrows
        || plan.inequality_count != qp.g_pattern.nrows
        || (module.workspace.alignment as u32) < plan.workspace_alignment
    {
        return Err(invalid(
            "QP layer and solver-plan dimensions/settings disagree",
        ));
    }
    if (profile == BytecodeProfile::Autodiff) != plan.retained.is_some()
        || (profile == BytecodeProfile::Autodiff) != qp.derivative_plan_index.is_some()
    {
        return Err(invalid(
            "QP retained coefficients and derivative plan must match artifact profile",
        ));
    }
    let coefficients = &qp.coefficients;
    if coefficients.p.len() != qp.p_pattern.indices.len()
        || coefficients.q.len() != qp.n as usize
        || coefficients.e.len() != qp.e_pattern.indices.len()
        || coefficients.g.len() != qp.g_pattern.indices.len()
        || coefficients.d.len() != qp.e_pattern.nrows as usize
        || coefficients.h.len() != qp.g_pattern.nrows as usize
    {
        return Err(invalid("QP coefficient dimensions disagree with patterns"));
    }
    for region in [&qp.coefficient_region, &qp.output_region] {
        if !region.byte_offset.is_multiple_of(4)
            || !region.byte_len.is_multiple_of(4)
            || region
                .byte_offset
                .checked_add(region.byte_len)
                .is_none_or(|end| end > module.workspace.byte_len)
        {
            return Err(invalid("QP scalar region is outside aligned workspace"));
        }
    }
    let regions = [
        &qp.coefficient_region,
        &qp.output_region,
        &qp.state_region,
        &qp.solver_region,
    ];
    for (index, region) in regions.iter().enumerate() {
        for other in &regions[index + 1..] {
            if region.byte_len != 0
                && other.byte_len != 0
                && region.byte_offset < other.byte_offset + other.byte_len
                && other.byte_offset < region.byte_offset + region.byte_len
            {
                return Err(invalid(
                    "QP coefficient/output/state/solver regions overlap",
                ));
            }
        }
    }
    if qp.n.checked_add(1).and_then(|n| n.checked_mul(4)) != Some(qp.output_region.byte_len) {
        return Err(invalid(
            "QP result region does not match cost and decision width",
        ));
    }
    if qp
        .n
        .checked_add(1)
        .and_then(|n| n.checked_add(qp.output_frame_offset))
        .is_none_or(|end| end > local_scalar_slots)
    {
        return Err(invalid("QP physical result range exceeds local frame"));
    }
    coefficients
        .validate(
            coefficients.p.len(),
            qp.n as usize,
            qp.m as usize,
            module.workspace.byte_len as usize,
        )
        .map_err(invalid)?;
    let streams = [
        (&coefficients.updates.p, coefficients.p.len()),
        (&coefficients.updates.e, coefficients.e.len()),
        (&coefficients.updates.g, coefficients.g.len()),
        (&coefficients.updates.q, coefficients.q.len()),
        (&coefficients.updates.d, coefficients.d.len()),
        (&coefficients.updates.h, coefficients.h.len()),
        (&coefficients.updates.r, 1),
    ];
    for (updates, target_len) in streams {
        let mut replaced = Vec::new();
        for update in updates {
            let end = update
                .source_start
                .checked_add(
                    u32::try_from(update.destinations.len())
                        .map_err(|_| invalid("QP update source length exceeds u32"))?,
                )
                .and_then(|n| n.checked_mul(4))
                .and_then(|n| n.checked_add(update.source_workspace_offset));
            if !update.source_workspace_offset.is_multiple_of(4)
                || (update.sign != 1 && update.sign != -1)
                || !update.scale.is_finite()
                || end.is_none_or(|end| end > local_scalar_slots * 4)
            {
                return Err(invalid("invalid QP update source/sign/scale"));
            }
            for slot in &update.destinations {
                if *slot as usize >= target_len || (!update.accumulate && replaced.contains(slot)) {
                    return Err(invalid("invalid or repeated QP update destination"));
                }
                if !update.accumulate {
                    replaced.push(*slot);
                }
            }
        }
    }
    for mutable in &coefficients.mutable {
        let expected = match mutable.target {
            QpCoefficientTarget::P => coefficients.p.len(),
            QpCoefficientTarget::Q => coefficients.q.len(),
            QpCoefficientTarget::E => coefficients.e.len(),
            QpCoefficientTarget::G => coefficients.g.len(),
            QpCoefficientTarget::D => coefficients.d.len(),
            QpCoefficientTarget::H => coefficients.h.len(),
            QpCoefficientTarget::R => 1,
        };
        if mutable.length as usize != expected
            || !mutable.workspace_offset.is_multiple_of(4)
            || mutable
                .length
                .checked_mul(4)
                .and_then(|n| n.checked_add(mutable.workspace_offset))
                .is_none_or(|end| end > local_scalar_slots * 4)
        {
            return Err(invalid("invalid QP mutable coefficient range"));
        }
    }
    // The runtime converts these controls to f32, so underflow to zero is invalid.
    for value in [
        qp.parameters.termination_tolerance,
        qp.parameters.pmm_delta,
        qp.parameters.pmm_rho,
        qp.parameters.pmm_delta_min,
        qp.parameters.pmm_rho_min,
        qp.parameters.ldl_pivot_tolerance,
    ] {
        if value as f32 == 0.0 {
            return Err(invalid("QP setting underflows f32"));
        }
    }
    Ok(())
}

#[cfg(feature = "std")]
fn validate_plan_storage_and_ordering(plan: &QpSolverPlan) -> Result<(), BytecodeError> {
    let invalid = |detail: &str| BytecodeError::Decode(detail.into());
    let k = plan.ldl_plan.kkt_pattern.ncols as usize;
    if plan.amd_permutation.len() != k || plan.amd_inverse.len() != k {
        return Err(invalid("AMD permutation dimension mismatch"));
    }
    for (index, value) in plan.amd_permutation.iter().enumerate() {
        let value = *value as usize;
        if value >= k || plan.amd_inverse[value] as usize != index {
            return Err(invalid("AMD permutation and inverse are not bijective"));
        }
    }
    let original = &plan.ldl_plan.kkt_pattern;
    let ordered = &plan.ldl_plan.ordered_kkt_pattern;
    let slots = &plan.ldl_plan.ordered_kkt_source_slots;
    let mut seen = vec![false; original.indices.len()];
    for col in 0..k {
        let start = ordered.indptr[col] as usize;
        let end = ordered.indptr[col + 1] as usize;
        for (offset, &source) in slots[start..end].iter().enumerate() {
            let entry = start + offset;
            let source = source as usize;
            if source >= seen.len() || seen[source] || ordered.indices[entry] as usize > col {
                return Err(invalid(
                    "ordered KKT source slots are not upper-triangular and bijective",
                ));
            }
            seen[source] = true;
            let left = plan.amd_permutation[ordered.indices[entry] as usize];
            let right = plan.amd_permutation[col];
            let row = left.min(right);
            let column = left.max(right) as usize;
            if source < original.indptr[column] as usize
                || source >= original.indptr[column + 1] as usize
                || original.indices[source] != row
            {
                return Err(invalid(
                    "ordered KKT slot does not identify permuted original entry",
                ));
            }
        }
    }
    if seen.iter().any(|present| !present) {
        return Err(invalid("ordered KKT plan omits original entries"));
    }
    let mut regions = vec![
        (plan.p_values_offset, plan.p_values_len),
        (plan.e_values_offset, plan.e_values_len),
        (plan.g_values_offset, plan.g_values_len),
        (plan.linear_offset, plan.linear_len),
        (plan.equality_rhs_offset, plan.equality_rhs_len),
        (plan.inequality_rhs_offset, plan.inequality_rhs_len),
        (plan.equality_scratch_offset, plan.equality_scratch_len),
        (plan.inequality_scratch_offset, plan.inequality_scratch_len),
        (plan.primal_offset, plan.primal_len),
        (plan.dual_offset, plan.dual_len),
        (plan.kkt_values_offset, plan.kkt_values_len),
        (plan.rhs_offset, plan.rhs_len),
        (plan.ldl_scratch_offset, plan.ldl_scratch_len),
        (plan.ldl_d_offset, plan.ldl_d_len),
        (plan.ldl_work_offset, plan.ldl_work_len),
        (plan.ldl_pattern_offset, plan.ldl_pattern_len),
        (plan.ldl_flag_offset, plan.ldl_flag_len),
        (plan.ldl_column_counts_offset, plan.ldl_column_counts_len),
        (plan.ldl_row_indices_offset, plan.ldl_row_indices_len),
        (plan.ldl_values_offset, plan.ldl_values_len),
        (plan.x_offset, plan.x_len),
        (plan.y_offset, plan.y_len),
        (plan.z_offset, plan.z_len),
        (plan.s_offset, plan.s_len),
        (plan.dz_offset, plan.dz_len),
        (plan.ds_offset, plan.ds_len),
        (plan.corrector_offset, plan.corrector_len),
        (plan.dy_offset, plan.dy_len),
        (plan.predictor_offset, plan.predictor_len),
        (plan.primal_residual_offset, plan.primal_residual_len),
        (plan.dual_residual_offset, plan.dual_residual_len),
    ];
    if let Some(retained) = &plan.retained {
        regions.extend([
            (retained.p_offset, retained.p_len),
            (retained.e_offset, retained.e_len),
            (retained.g_offset, retained.g_len),
            (retained.linear_offset, retained.linear_len),
            (retained.equality_rhs_offset, retained.equality_rhs_len),
            (retained.inequality_rhs_offset, retained.inequality_rhs_len),
            (retained.r_offset, retained.r_len),
        ]);
    }
    for (index, (offset, len)) in regions.iter().enumerate() {
        if !offset.is_multiple_of(plan.workspace_alignment)
            || !len.is_multiple_of(4)
            || offset
                .checked_add(*len)
                .is_none_or(|end| end > plan.total_bytes)
        {
            return Err(invalid(
                "invalid QP numeric or retained buffer range/alignment",
            ));
        }
        if *len == 0 {
            continue;
        }
        for (other_offset, other_len) in &regions[index + 1..] {
            if *other_len != 0
                && *offset < other_offset.saturating_add(*other_len)
                && *other_offset < offset.saturating_add(*len)
            {
                return Err(invalid("overlapping QP numeric or retained buffers"));
            }
        }
    }
    Ok(())
}
