use crate::{
    abi::*,
    handles::{self, ArtifactHandle},
    memory::{self, Region},
};
use coker_bytecode::{BytecodeProfile, ValidatedArtifact};
use core::mem::{align_of, size_of};

pub(crate) unsafe fn validate(pointer: *const u8, byte_count: usize) -> Result<(), u32> {
    Region::new(pointer, byte_count, 1, INVALID_ARGUMENT)?;
    #[cfg(feature = "std")]
    {
        ValidatedArtifact::validate(unsafe { memory::bytes(pointer, byte_count) }).map_err(
            |error| match error {
                coker_bytecode::ArtifactLoadError::UnsupportedVersion { .. } => UNSUPPORTED,
                _ => INVALID_ARTIFACT,
            },
        )?;
        Ok(())
    }
    #[cfg(not(feature = "std"))]
    {
        Err(UNSUPPORTED)
    }
}

pub(crate) unsafe fn load(
    storage: *mut ArtifactHandle,
    storage_bytes: usize,
    pointer: *const u8,
    byte_count: usize,
) -> Result<(), u32> {
    if storage.is_null() {
        return Err(INVALID_ARGUMENT);
    }
    let storage_range = Region::new(
        storage,
        storage_bytes,
        align_of::<ArtifactHandle>(),
        STORAGE,
    )?;
    if storage_bytes < size_of::<ArtifactHandle>() {
        return Err(STORAGE);
    }
    let bytes_range = Region::new(pointer, byte_count, 1, INVALID_ARGUMENT)?;
    memory::disjoint(storage_range, &[bytes_range])?;
    // Loading retains already-valid immutable bytes; it never validates them.
    // Clear the destination marker before profile admission can fail.
    unsafe { handles::clear_magic(storage) };
    let artifact =
        unsafe { ValidatedArtifact::from_trusted_bytes(memory::bytes(pointer, byte_count)) };
    if artifact.profile() == BytecodeProfile::Autodiff && !cfg!(feature = "autodiff") {
        return Err(UNSUPPORTED);
    }
    unsafe { ArtifactHandle::initialize(storage, storage_bytes, pointer, byte_count) };
    Ok(())
}

pub(crate) unsafe fn info(
    pointer: *const ArtifactHandle,
    out: *mut CokerArtifactInfo,
) -> Result<(), u32> {
    let handle = unsafe { ArtifactHandle::read(pointer) }?;
    unsafe { memory::admit_output(out, &[handle.storage_region()?, handle.bytes_region()?]) }?;
    let artifact = unsafe { handle.view() };
    let inspect = artifact.inspection();
    let requirements = inspect.workspace_requirements();
    let capabilities = inspect.capabilities();
    let capacity = inspect.qp_execution_capacity();
    let value = CokerArtifactInfo {
        struct_size: size_of::<CokerArtifactInfo>() as u32,
        abi_version: ABI_VERSION,
        profile: match inspect.profile() {
            BytecodeProfile::Standard => 0,
            BytecodeProfile::Autodiff => 1,
        },
        format_version: u32::from(inspect.format_version()),
        capabilities: u32::from(capabilities.ordinary)
            | (u32::from(capabilities.internal_calls) << 1)
            | (u32::from(capabilities.embedded_qp_ldl) << 2)
            | (u32::from(capabilities.autodiff) << 3)
            | (u32::from(capabilities.qp_autodiff) << 4),
        reserved: 0,
        format_magic: inspect.format_magic(),
        artifact_bytes: handle.byte_count,
        archive_alignment: inspect.archive_alignment(),
        workspace_bytes: requirements.byte_len as usize,
        workspace_alignment: requirements.alignment as usize,
        input_count: inspect.inputs().count(),
        output_count: inspect.outputs().count(),
        input_length: inspect.input_length(),
        output_length: inspect.output_length(),
        qp_capacity: capacity,
        instance_bytes: handles::instance_bytes(capacity)?,
        instance_alignment: handles::instance_alignment(),
    };
    unsafe { out.write(value) };
    Ok(())
}

pub(crate) unsafe fn io(
    pointer: *const ArtifactHandle,
    output: u32,
    index: usize,
    out: *mut CokerIoInfo,
) -> Result<(), u32> {
    let handle = unsafe { ArtifactHandle::read(pointer) }?;
    unsafe { memory::admit_output(out, &[handle.storage_region()?, handle.bytes_region()?]) }?;
    if output > 1 {
        return Err(INVALID_ARGUMENT);
    }
    let artifact = unsafe { handle.view() };
    let inspect = artifact.inspection();
    let descriptor = if output == 0 {
        inspect.inputs().nth(index)
    } else {
        inspect.outputs().nth(index)
    }
    .ok_or(BUFFER_LENGTH)?;
    unsafe {
        out.write(CokerIoInfo {
            struct_size: size_of::<CokerIoInfo>() as u32,
            abi_version: ABI_VERSION,
            index: descriptor.index,
            flat_offset: descriptor.flat_offset,
            length: descriptor.length,
        })
    };
    Ok(())
}

pub(crate) unsafe fn destroy(pointer: *mut ArtifactHandle) -> Result<(), u32> {
    unsafe { ArtifactHandle::read(pointer) }?;
    unsafe { handles::clear_magic(pointer) };
    Ok(())
}
