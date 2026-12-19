use super::*;
use core::mem::{align_of, size_of};
use rkyv::{rancor::Error as RkyvError, to_bytes};

#[cfg(feature = "std")]
pub(crate) fn validate_encoded_header(
    bytes: &[u8],
    magic: &[u8; 8],
    version: u16,
    archive_alignment: usize,
) -> Result<usize, BytecodeHeaderError> {
    if bytes.len() < HEADER_SIZE {
        return Err(BytecodeHeaderError::TooShort);
    }
    if bytes[..magic.len()] != *magic {
        return Err(BytecodeHeaderError::MagicMismatch);
    }
    let found_version = version_from_header(bytes, magic);
    if found_version != version {
        return Err(BytecodeHeaderError::UnsupportedVersion {
            found: found_version,
        });
    }

    let alignment_bytes: [u8; 2] = bytes[magic.len() + 2..magic.len() + 4]
        .try_into()
        .expect("header size includes payload alignment bytes");
    let payload_alignment = u16::from_le_bytes(alignment_bytes);
    if payload_alignment == 0 || !payload_alignment.is_power_of_two() {
        return Err(BytecodeHeaderError::InvalidPayloadAlignment {
            actual: payload_alignment,
        });
    }

    let payload_alignment = payload_alignment as usize;
    if payload_alignment < archive_alignment {
        return Err(BytecodeHeaderError::PayloadAlignmentTooSmall {
            minimum: archive_alignment,
            actual: payload_alignment,
        });
    }

    let payload_start = payload_start_offset(payload_alignment);
    if bytes.len() < payload_start {
        return Err(BytecodeHeaderError::PayloadTooShort {
            expected: payload_start,
            actual: bytes.len(),
        });
    }

    let payload = &bytes[payload_start..];
    let actual_alignment = payload.as_ptr() as usize % archive_alignment;
    if actual_alignment != 0 {
        return Err(BytecodeHeaderError::PayloadMisaligned {
            expected: archive_alignment,
            actual: actual_alignment,
        });
    }

    Ok(payload_start)
}

/// Serializes a compact bytecode module with an aligned mapped-archive header.
pub fn encode_module(module: &BytecodeModule) -> Result<Vec<u8>, BytecodeError> {
    #[cfg(feature = "std")]
    crate::archived::validate_complete_owned_module(module, BytecodeProfile::Standard)
        .map_err(|error| BytecodeError::Load(alloc::boxed::Box::new(error)))?;
    #[cfg(not(feature = "std"))]
    module.validate_semantics()?;
    let qp_execution_capacity = required_qp_execution_capacity(module)?;
    let payload =
        to_bytes::<RkyvError>(module).map_err(|error| BytecodeError::Encode(error.to_string()))?;
    encode_payload(
        payload.as_slice(),
        &BYTECODE_MAGIC,
        BYTECODE_VERSION,
        ARCHIVED_MODULE_ALIGNMENT,
        qp_execution_capacity,
    )
}

/// Serializes an eval+autodiff module using its distinct archive format.
pub fn encode_autodiff_module(module: &AutodiffBytecodeModule) -> Result<Vec<u8>, BytecodeError> {
    #[cfg(feature = "std")]
    crate::archived::validate_complete_owned_module(&module.module, BytecodeProfile::Autodiff)
        .map_err(|error| BytecodeError::Load(alloc::boxed::Box::new(error)))?;
    #[cfg(not(feature = "std"))]
    module.module.validate_semantics()?;
    let qp_execution_capacity = required_qp_execution_capacity(&module.module)?;
    validate_autodiff_layout(module)?;
    let payload =
        to_bytes::<RkyvError>(module).map_err(|error| BytecodeError::Encode(error.to_string()))?;
    encode_payload(
        payload.as_slice(),
        &AUTODIFF_BYTECODE_MAGIC,
        AUTODIFF_BYTECODE_VERSION,
        align_of::<ArchivedAutodiffBytecodeModule>(),
        qp_execution_capacity,
    )
}

fn encode_payload(
    payload: &[u8],
    magic: &[u8; 8],
    version: u16,
    alignment: usize,
    qp_execution_capacity: u32,
) -> Result<Vec<u8>, BytecodeError> {
    let payload_offset = payload_start_offset(alignment);
    let mut bytes = Vec::with_capacity(payload_offset + payload.len());
    BytecodeHeader {
        payload_alignment: alignment as u16,
        qp_execution_capacity,
    }
    .write_into(&mut bytes, magic, version);
    bytes.resize(payload_offset, 0);
    bytes.extend_from_slice(payload);
    Ok(bytes)
}

/// Computes exact QP visits without expanding repeated calls. Each physical
/// executable is memoized and every layer/call edge is examined at most twice:
/// O(executables + layers) work and O(executables) host scratch. The explicit
/// stack also enforces the archive depth bound without native-stack recursion.
/// This is a host admission operation; trusted runtime binding reads its
/// validated serialized result and never calls this allocating helper.
pub fn required_qp_execution_capacity(
    module: &BytecodeModule,
) -> Result<u32, QpExecutionCapacityError> {
    use QpExecutionCapacityError::{InvalidGraph, Overflow, ResourceLimit};
    let count = module.executables.len();
    if count == 0 || count > ARCHIVE_MAX_FUNCTIONS {
        return Err(InvalidGraph);
    }
    let mut states = vec![0u8; count];
    let mut counts = vec![0u32; count];
    let mut depths = vec![0usize; count];
    // (executable, next layer, accumulated visits, maximum child depth).
    let mut stack = Vec::with_capacity(count.min(ARCHIVE_MAX_FRAME_DEPTH));
    for root in 0..count {
        if states[root] == 2 {
            continue;
        }
        states[root] = 1;
        stack.push((root, 0usize, 0u32, 0usize));
        while let Some(&(id, next, total, child_depth)) = stack.last() {
            let Executable::Program(program) = &module.executables[id];
            let Some(layer) = program.intermediate_layers.get(next) else {
                let depth = child_depth + 1;
                if depth > ARCHIVE_MAX_FRAME_DEPTH {
                    return Err(InvalidGraph);
                }
                counts[id] = total;
                depths[id] = depth;
                states[id] = 2;
                stack.pop();
                continue;
            };
            let (visits, depth) = match layer {
                Layer::Qp(_) => (1, 0),
                Layer::Evaluate(call) => {
                    let target = call.callee_function_id as usize;
                    match states.get(target).copied().ok_or(InvalidGraph)? {
                        0 => {
                            if stack.len() >= ARCHIVE_MAX_FRAME_DEPTH {
                                return Err(InvalidGraph);
                            }
                            states[target] = 1;
                            stack.push((target, 0, 0, 0));
                            continue;
                        }
                        1 => return Err(InvalidGraph),
                        _ => (counts[target], depths[target]),
                    }
                }
                _ => (0, 0),
            };
            *stack.last_mut().expect("active executable") = (
                id,
                next + 1,
                total.checked_add(visits).ok_or(Overflow)?,
                child_depth.max(depth),
            );
        }
    }
    let required = counts[0];
    if required > ARCHIVE_MAX_QP_EXECUTIONS {
        return Err(ResourceLimit {
            required,
            maximum: ARCHIVE_MAX_QP_EXECUTIONS,
        });
    }
    Ok(required)
}
fn align_up_region(value: u32, alignment: u16) -> Result<u32, BytecodeError> {
    value
        .checked_add(u32::from(alignment) - 1)
        .map(|value| value / u32::from(alignment) * u32::from(alignment))
        .ok_or_else(|| BytecodeError::Encode("autodiff layout overflow".into()))
}

/// Exact aligned retained tape capacity for the complete executed entry traversal.
/// Each visit stores an integer-bit span header, write-target preimages,
/// recursive call visits, QP coefficient/primal/dual snapshots, one exact QP
/// objective scalar, and the final local frame. Canonical decisions reuse the
/// retained QP primal snapshot.
pub fn required_reverse_tape_bytes(module: &BytecodeModule) -> Result<u32, BytecodeError> {
    let error = || BytecodeError::Encode("invalid or overflowing retained tape call graph".into());
    let alignment = u64::from(module.workspace.alignment);
    if alignment == 0
        || !alignment.is_power_of_two()
        || module.executables.is_empty()
        || module.executables.len() > ARCHIVE_MAX_FUNCTIONS
    {
        return Err(error());
    }
    let mut sizes = vec![None::<u64>; module.executables.len()];
    let mut remaining = sizes.len();
    while remaining != 0 {
        let mut advanced = false;
        for (id, executable) in module.executables.iter().enumerate() {
            if sizes[id].is_some() {
                continue;
            }
            let Executable::Program(program) = executable;
            let mut total = (u64::from(program.local_scalar_slots) + 1) * size_of::<f32>() as u64;
            let mut ready = true;
            for layer in &program.intermediate_layers {
                let bytes = match layer {
                    Layer::Bilinear(layer) => u64::from(layer.out_length) * 4,
                    Layer::ResidualBilinear(layer) => u64::from(layer.inout_length) * 4,
                    Layer::Gather(layer) => u64::try_from(layer.source_offsets.len())
                        .map_err(|_| error())?
                        .checked_mul(4)
                        .ok_or_else(error)?,
                    Layer::Generic(layer) => u64::from(layer.out_length) * 4,
                    Layer::Case(layer) => u64::from(layer.out_length) * 4,
                    Layer::Evaluate(call) => {
                        let callee = module.program(call.callee_function_id).ok_or_else(error)?;
                        let outputs =
                            callee.output_specs.iter().try_fold(0u64, |sum, output| {
                                sum.checked_add(u64::from(output.length) * 4)
                                    .ok_or_else(error)
                            })?;
                        match sizes
                            .get(call.callee_function_id as usize)
                            .ok_or_else(error)?
                        {
                            Some(size) => size.checked_add(outputs).ok_or_else(error)?,
                            None => {
                                ready = false;
                                break;
                            }
                        }
                    }
                    Layer::Qp(qp) => {
                        let plan = &qp.solver_plan;
                        let retained = plan.retained.as_ref().ok_or_else(error)?;
                        [
                            retained.p_len,
                            retained.e_len,
                            retained.g_len,
                            retained.linear_len,
                            retained.equality_rhs_len,
                            retained.inequality_rhs_len,
                            retained.r_len,
                            plan.x_len,
                            plan.y_len,
                        ]
                        .into_iter()
                        .try_fold(0u64, |sum, bytes| {
                            sum.checked_add(u64::from(bytes)).ok_or_else(error)
                        })?
                        .checked_add(u64::from(qp.output_region.byte_len))
                        .and_then(|bytes| bytes.checked_add(4))
                        .and_then(|bytes| {
                            u64::try_from(qp.public_output_bindings.len())
                                .ok()
                                .and_then(|count| count.checked_mul(4))
                                .and_then(|outputs| bytes.checked_add(outputs))
                        })
                        .ok_or_else(error)?
                    }
                };
                total = total.checked_add(bytes).ok_or_else(error)?;
            }
            if !ready {
                continue;
            }
            sizes[id] = Some(total);
            remaining -= 1;
            advanced = true;
        }
        if !advanced {
            return Err(error());
        }
    }
    let bytes = sizes[0].ok_or_else(error)?;
    let aligned = bytes
        .checked_add(alignment - 1)
        .map(|value| value / alignment * alignment)
        .ok_or_else(error)?;
    u32::try_from(aligned).map_err(|_| error())
}

fn validate_autodiff_layout(module: &AutodiffBytecodeModule) -> Result<(), BytecodeError> {
    let layout = &module.layout;
    let workspace = &module.module.workspace;
    if layout.alignment == 0
        || !layout.alignment.is_power_of_two()
        || layout.alignment != workspace.alignment
        || layout.reverse_tape.byte_len != required_reverse_tape_bytes(&module.module)?
        || layout.tangent.byte_len != workspace.byte_len
        || layout.primal.byte_offset != 0
        || layout.primal.byte_len != workspace.byte_len
        || !layout.byte_len.is_multiple_of(u32::from(layout.alignment))
    {
        return Err(BytecodeError::Encode(
            "invalid autodiff layout header".into(),
        ));
    }
    if layout.reverse_tape.byte_offset != align_up_region(workspace.byte_len, layout.alignment)? {
        return Err(BytecodeError::Encode("invalid reverse tape offset".into()));
    }
    let mut regions = vec![layout.primal, layout.reverse_tape, layout.tangent];
    validate_regions(&regions, layout)?;
    if let Some(qp) = &layout.qp {
        let scratch = qp.scratch;
        regions.extend([
            scratch.kkt_matrix,
            scratch.rhs,
            scratch.active_rows,
            scratch.active_index,
            scratch.ax,
            scratch.px,
            scratch.dp,
            scratch.dq,
            scratch.de,
            scratch.dg,
            scratch.dd,
            scratch.dh,
            scratch.dr,
        ]);
        validate_regions(&regions, layout)?;
        for plan in &qp.plans {
            if !plan.active_tolerance.is_finite()
                || plan.active_tolerance < 0.0
                || !plan.pivot_tolerance.is_finite()
                || plan.pivot_tolerance <= 0.0
            {
                return Err(BytecodeError::Encode(
                    "invalid QP derivative tolerances".into(),
                ));
            }
        }
    }
    validate_qp_derivative_requirements(module)?;
    Ok(())
}

fn validate_qp_derivative_requirements(
    module: &AutodiffBytecodeModule,
) -> Result<(), BytecodeError> {
    let mut required = [0u64; 13];
    let mut qp_count = 0usize;
    for (executable_id, executable) in module.module.executables.iter().enumerate() {
        let Executable::Program(program) = executable;
        for (layer_index, layer) in program.intermediate_layers.iter().enumerate() {
            let Layer::Qp(qp) = layer else {
                continue;
            };
            qp_count += 1;
            let Some(qp_layout) = module.layout.qp.as_ref() else {
                return Err(BytecodeError::Encode(
                    "QP layer requires derivative metadata".into(),
                ));
            };
            let plan_index = qp.derivative_plan_index.ok_or_else(|| {
                BytecodeError::Encode("QP layer does not identify a derivative plan".into())
            })? as usize;
            if !matches!(
                qp_layout.plans.get(plan_index),
                Some(plan)
                    if plan.executable_id as usize == executable_id
                        && plan.layer_index as usize == layer_index
            ) {
                return Err(BytecodeError::Encode(
                    "QP derivative plan does not identify its QP layer".into(),
                ));
            }
            let dimension = u64::from(qp.n)
                .checked_add(u64::from(qp.m))
                .ok_or_else(|| BytecodeError::Encode("QP derivative dimension overflow".into()))?;
            let bytes = |elements: u64| {
                elements
                    .checked_mul(size_of::<f32>() as u64)
                    .ok_or_else(|| {
                        BytecodeError::Encode("QP derivative scratch exceeds u64".into())
                    })
            };
            required[0] =
                required[0].max(bytes(dimension.checked_mul(dimension).ok_or_else(
                    || BytecodeError::Encode("QP derivative KKT overflow".into()),
                )?)?);
            required[1] = required[1].max(bytes(dimension)?);
            required[2] = required[2].max(
                u64::from(qp.m)
                    .checked_mul(size_of::<usize>() as u64)
                    .ok_or_else(|| {
                        BytecodeError::Encode("QP derivative scratch exceeds u64".into())
                    })?,
            );
            required[3] = required[2];
            required[4] = required[4].max(bytes(u64::from(qp.m))?);
            required[5] = required[5].max(bytes(u64::from(qp.n))?);
            required[6] = required[6].max(bytes(qp.coefficients.p.len() as u64)?);
            required[7] = required[7].max(bytes(u64::from(qp.n))?);
            required[8] = required[8].max(bytes(qp.coefficients.e.len() as u64)?);
            required[9] = required[9].max(bytes(qp.coefficients.g.len() as u64)?);
            required[10] = required[10].max(bytes(qp.e_pattern.nrows as u64)?);
            required[11] = required[11].max(bytes(qp.g_pattern.nrows as u64)?);
            required[12] = required[12].max(size_of::<f32>() as u64);
        }
    }
    let Some(qp) = module.layout.qp.as_ref() else {
        return if qp_count == 0 {
            Ok(())
        } else {
            Err(BytecodeError::Encode(
                "QP layer requires derivative metadata".into(),
            ))
        };
    };
    if qp_count == 0 {
        return Err(BytecodeError::Encode(
            "QP derivative metadata requires a QP layer".into(),
        ));
    }
    if qp.plans.len() != qp_count {
        return Err(BytecodeError::Encode(
            "QP derivative plan does not match QP layer count".into(),
        ));
    }
    let scratch = qp.scratch;
    let available = [
        scratch.kkt_matrix.byte_len,
        scratch.rhs.byte_len,
        scratch.active_rows.byte_len,
        scratch.active_index.byte_len,
        scratch.ax.byte_len,
        scratch.px.byte_len,
        scratch.dp.byte_len,
        scratch.dq.byte_len,
        scratch.de.byte_len,
        scratch.dg.byte_len,
        scratch.dd.byte_len,
        scratch.dh.byte_len,
        scratch.dr.byte_len,
    ];
    if required
        .iter()
        .zip(available)
        .any(|(required, available)| *required > u64::from(available))
    {
        return Err(BytecodeError::Encode(
            "QP derivative scratch is smaller than compiled QP requirements".into(),
        ));
    }
    Ok(())
}

fn validate_regions(
    regions: &[AutodiffMemoryRegion],
    layout: &AutodiffLayout,
) -> Result<(), BytecodeError> {
    for region in regions {
        if region.alignment != layout.alignment
            || region.alignment == 0
            || region.byte_offset % u32::from(region.alignment) != 0
            || !region.byte_len.is_multiple_of(4)
            || region.byte_offset.checked_add(region.byte_len).is_none()
            || region.byte_offset + region.byte_len > layout.byte_len
        {
            return Err(BytecodeError::Encode("invalid autodiff region".into()));
        }
    }
    for (index, region) in regions.iter().enumerate() {
        for other in &regions[index + 1..] {
            if regions_overlap(*region, *other) {
                return Err(BytecodeError::Encode("overlapping autodiff regions".into()));
            }
        }
    }
    Ok(())
}

fn regions_overlap(left: AutodiffMemoryRegion, right: AutodiffMemoryRegion) -> bool {
    let left_end = left.byte_offset + left.byte_len;
    let right_end = right.byte_offset + right.byte_len;
    left.byte_len != 0
        && right.byte_len != 0
        && left.byte_offset < right_end
        && right.byte_offset < left_end
}
