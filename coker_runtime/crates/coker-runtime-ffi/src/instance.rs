use crate::{
    abi::*,
    handles::{self, ArtifactHandle, InstanceHandle, InstanceSnapshot},
    memory::{self, Region},
};
use coker_runtime::{BindError, ExecuteError, InstanceState};
use core::{
    mem::{align_of, size_of},
    slice,
};

fn bind_code(error: BindError) -> u32 {
    match error {
        BindError::UnsupportedProfile => UNSUPPORTED,
        BindError::WorkspaceTooSmall { .. } | BindError::WorkspaceMisaligned { .. } => WORKSPACE,
        BindError::InstanceIdentity => NOT_INITIALIZED,
        BindError::QpInitialization => EXECUTION,
    }
}

pub(crate) unsafe fn init(
    storage: *mut InstanceHandle,
    storage_bytes: usize,
    artifact_pointer: *const ArtifactHandle,
    workspace: *mut u8,
    workspace_bytes: usize,
) -> Result<(), u32> {
    if storage.is_null() || (workspace.is_null() && workspace_bytes != 0) {
        return Err(INVALID_ARGUMENT);
    }
    let storage_range = Region::new(
        storage,
        storage_bytes,
        handles::instance_alignment(),
        STORAGE,
    )?;
    let handle = unsafe { ArtifactHandle::read(artifact_pointer) }?;
    memory::disjoint(
        storage_range,
        &[handle.storage_region()?, handle.bytes_region()?],
    )?;
    let artifact = unsafe { handle.view() };
    let requirements = artifact.workspace_requirements();
    let capacity = artifact.qp_execution_capacity();
    if storage_bytes < handles::instance_bytes(capacity)? {
        return Err(STORAGE);
    }
    let alignment = requirements.alignment as usize;
    let workspace_range = Region::new(workspace, workspace_bytes, alignment, WORKSPACE)?;
    memory::disjoint(
        workspace_range,
        &[
            storage_range,
            handle.storage_region()?,
            handle.bytes_region()?,
        ],
    )?;
    unsafe { handles::clear_magic(storage) };
    if workspace_bytes < requirements.byte_len as usize {
        return Err(WORKSPACE);
    }
    let workspace = memory::normalized(workspace, alignment);
    let state = InstanceState::bind(artifact, unsafe {
        memory::workspace(workspace, workspace_bytes, alignment)
    })
    .map_err(bind_code)?;
    unsafe {
        handles::initialize_instance(
            InstanceSnapshot {
                pointer: storage,
                storage_bytes,
                artifact: artifact_pointer,
                workspace,
                workspace_bytes,
                workspace_alignment: alignment,
                capacity,
                diagnostic_count: 0,
            },
            state,
        )
    };
    Ok(())
}

unsafe fn context(instance: InstanceSnapshot) -> Result<(ArtifactHandle, [Region; 4]), u32> {
    let artifact = unsafe { ArtifactHandle::read(instance.artifact) }?;
    // Binding established these invariants. Recheck numeric ranges before any
    // reference to native state/workspace/archive or caller output is formed.
    // Keep mutable regions first; input may alias either immutable region.
    let protected = [
        instance.storage_region()?,
        instance.workspace_region()?,
        artifact.storage_region()?,
        artifact.bytes_region()?,
    ];
    memory::disjoint(protected[0], &protected[1..])?;
    memory::disjoint(protected[1], &protected[2..])?;
    Ok((artifact, protected))
}

pub(crate) unsafe fn execute(
    pointer: *mut InstanceHandle,
    input: *const f32,
    input_length: usize,
    output: *mut f32,
    output_length: usize,
    report: *mut CokerExecutionReport,
) -> Result<(), u32> {
    let instance = unsafe { InstanceSnapshot::read(pointer) }?;
    let (handle, protected) = match unsafe { context(instance) } {
        Ok(context) => context,
        Err(code) => {
            unsafe { instance.invalidate() };
            return Err(code);
        }
    };
    // Compute byte ranges separately from float alignment so even a misaligned
    // float admission failure can clear a valid disjoint report.
    let input_range = memory::element_bytes::<f32>(input_length)
        .and_then(|bytes| Region::new(input, bytes, 1, INVALID_ARGUMENT));
    let output_range = memory::element_bytes::<f32>(output_length)
        .and_then(|bytes| Region::new(output, bytes, 1, INVALID_ARGUMENT));
    let report_admission = unsafe {
        memory::admit_output(
            report,
            &[
                protected[0],
                protected[1],
                protected[2],
                protected[3],
                Region::admission_span(input, input_length.checked_mul(size_of::<f32>())),
                Region::admission_span(output, output_length.checked_mul(size_of::<f32>())),
            ],
        )
    };
    if report_admission.is_ok() {
        unsafe { report.write(CokerExecutionReport::invalid()) };
    }
    let admission = (|| {
        let input_range = input_range?;
        let output_range = output_range?;
        // Input can alias immutable artifact bytes/handle, but not mutable storage.
        memory::disjoint(input_range, &protected[..2])?;
        memory::disjoint(output_range, &protected)?;
        memory::disjoint(output_range, &[input_range])?;
        report_admission?;
        if (!input.is_null() && !(input as usize).is_multiple_of(align_of::<f32>()))
            || (!output.is_null() && !(output as usize).is_multiple_of(align_of::<f32>()))
        {
            return Err(INVALID_ARGUMENT);
        }
        Ok(())
    })();
    // Numeric admission is complete before borrowing initialized native state.
    // On rejection no caller buffer was ever borrowed; invalidate only results,
    // leaving numerical workspace/warm state and disjoint caller output intact.
    unsafe { instance.invalidate() };
    admission?;
    let artifact = unsafe { handle.view() };
    let inspect = artifact.inspection();
    if input_length != inspect.input_length() || output_length != inspect.output_length() {
        return Err(BUFFER_LENGTH);
    }
    // All checks precede transient references. State, tail diagnostics and
    // workspace are disjoint; no self-referential Rust object is persisted.
    let result = {
        let state = unsafe { (*pointer).state.assume_init_mut() };
        let workspace = unsafe {
            memory::workspace(
                instance.workspace,
                instance.workspace_bytes,
                instance.workspace_alignment,
            )
        };
        let mut module = unsafe { state.reborrow(artifact, workspace) }.map_err(bind_code)?;
        let diagnostics =
            unsafe { slice::from_raw_parts_mut(instance.diagnostics(), instance.capacity) };
        module.execute_strict_diagnosed(
            unsafe { memory::floats(input, input_length) },
            unsafe { memory::floats_mut(output, output_length) },
            diagnostics,
        )
    };
    match result {
        Ok(profile) => {
            unsafe { instance.set_count(profile.qp_count) };
            unsafe { report.write(CokerExecutionReport::from_profile(profile)) };
            Ok(())
        }
        Err(ExecuteError::QpOutcome { failure }) => {
            unsafe { instance.set_count(failure.qp_count) };
            unsafe {
                report.write(CokerExecutionReport::from_profile(
                    failure.to_execution_profile(),
                ))
            };
            Err(QP_OUTCOME)
        }
        Err(
            ExecuteError::InputLength { .. }
            | ExecuteError::OutputLength { .. }
            | ExecuteError::DiagnosticsLength { .. },
        ) => Err(BUFFER_LENGTH),
        // Operational errors do not return a complete traversal profile from
        // the runtime. Do not invent outcomes or publish a partial/stale count.
        Err(_) => Err(EXECUTION),
    }
}

pub(crate) unsafe fn diagnostic(
    pointer: *const InstanceHandle,
    index: usize,
    out: *mut CokerQpDiagnostic,
) -> Result<(), u32> {
    let instance = unsafe { InstanceSnapshot::read(pointer) }?;
    let (_, protected) = unsafe { context(instance) }?;
    unsafe { memory::admit_output(out, &protected) }?;
    if index >= instance.diagnostic_count {
        return Err(BUFFER_LENGTH);
    }
    let record = unsafe { instance.diagnostics().add(index).read() };
    unsafe { out.write(CokerQpDiagnostic::from_native(record)) };
    Ok(())
}

pub(crate) unsafe fn reset(pointer: *mut InstanceHandle) -> Result<(), u32> {
    let instance = unsafe { InstanceSnapshot::read(pointer) }?;
    unsafe { instance.invalidate() };
    let (handle, _) = unsafe { context(instance) }?;
    let artifact = unsafe { handle.view() };
    let state = unsafe { (*pointer).state.assume_init_mut() };
    let workspace = unsafe {
        memory::workspace(
            instance.workspace,
            instance.workspace_bytes,
            instance.workspace_alignment,
        )
    };
    unsafe { state.reborrow(artifact, workspace) }
        .map_err(bind_code)?
        .reset()
        .map_err(bind_code)
}

pub(crate) unsafe fn destroy(pointer: *mut InstanceHandle) -> Result<(), u32> {
    let instance = unsafe { InstanceSnapshot::read(pointer) }?;
    unsafe { instance.invalidate() };
    unsafe { handles::clear_magic(pointer) };
    Ok(())
}

/// Used after catch_unwind has dropped every transient Rust borrow. Only a live
/// initialized handle's result metadata is touched, never foreign output data.
pub(crate) unsafe fn invalidate_after_panic(pointer: *mut InstanceHandle) {
    if let Ok(instance) = unsafe { InstanceSnapshot::read(pointer) } {
        unsafe { instance.invalidate() };
    }
}
