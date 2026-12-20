//! Caller-owned opaque C runtime ABI v1.
//!
//! The canonical public ownership, lifetime, thread, pointer and trusted-byte
//! safety contract is `include/coker_runtime.h`. These unsafe entrypoints require
//! that contract; numeric pointer checks cannot validate arbitrary allocations.
#![cfg_attr(not(feature = "std"), no_std)]

mod abi;
mod artifact;
mod handles;
mod instance;
mod memory;
#[cfg(all(feature = "freestanding", not(feature = "std")))]
mod standalone;

pub use abi::{
    CokerArtifactInfo, CokerExecutionReport, CokerIoInfo, CokerQpDiagnostic, CokerRuntimeInfo,
    CokerStorageRequirements,
};

use abi::*;
use core::{
    ffi::c_void,
    mem::{align_of, size_of},
};
use handles::{ArtifactHandle, InstanceHandle};

fn boundary(operation: impl FnOnce() -> Result<(), u32>) -> u32 {
    #[cfg(feature = "std")]
    {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(operation)) {
            Ok(Ok(())) => OK,
            Ok(Err(code)) => code,
            Err(payload) => {
                // A foreign panic payload's destructor could itself panic.
                // Never drop it outside the unwind containment boundary.
                core::mem::forget(payload);
                PANIC
            }
        }
    }
    #[cfg(not(feature = "std"))]
    {
        // Freestanding SDKs terminate through the selected C platform shim.
        // Other no_std Rust consumers supply their own final panic policy.
        operation().map_or_else(|code| code, |()| OK)
    }
}

fn ascii<const N: usize>(text: &str) -> [u8; N] {
    let mut output = [0; N];
    let count = text.len().min(N - 1);
    output[..count].copy_from_slice(&text.as_bytes()[..count]);
    output
}

/// # Safety
/// `out` satisfies the canonical header's output-struct contract.
#[no_mangle]
pub unsafe extern "C" fn coker_runtime_info(out: *mut CokerRuntimeInfo) -> u32 {
    boundary(|| {
        unsafe { memory::admit_output(out, &[]) }?;
        unsafe {
            out.write(CokerRuntimeInfo {
                struct_size: size_of::<CokerRuntimeInfo>() as u32,
                abi_version: ABI_VERSION,
                features: u32::from(cfg!(feature = "std"))
                    | (u32::from(cfg!(feature = "autodiff")) << 1),
                standard_format_version: u32::from(coker_bytecode::BYTECODE_VERSION),
                autodiff_format_version: u32::from(coker_bytecode::AUTODIFF_BYTECODE_VERSION),
                archive_pointer_bits: 64,
                float_bits: 32,
                little_endian: u32::from(cfg!(target_endian = "little")),
                version: ascii(env!("CARGO_PKG_VERSION")),
                target: ascii(env!("COKER_RUNTIME_TARGET")),
            })
        };
        Ok(())
    })
}

/// # Safety
/// `out` satisfies the canonical header's output-struct contract.
#[no_mangle]
pub unsafe extern "C" fn coker_artifact_storage_requirements(
    out: *mut CokerStorageRequirements,
) -> u32 {
    boundary(|| {
        unsafe { memory::admit_output(out, &[]) }?;
        unsafe {
            out.write(CokerStorageRequirements {
                struct_size: size_of::<CokerStorageRequirements>() as u32,
                abi_version: ABI_VERSION,
                bytes: size_of::<ArtifactHandle>(),
                alignment: align_of::<ArtifactHandle>(),
            })
        };
        Ok(())
    })
}

/// # Safety
/// The byte buffer satisfies the canonical pointer/extent contract. Contents
/// may be untrusted. Success does not retain bytes or create an artifact handle.
#[no_mangle]
pub unsafe extern "C" fn coker_artifact_validate(bytes: *const u8, byte_count: usize) -> u32 {
    boundary(|| unsafe { artifact::validate(bytes, byte_count) })
}

/// # Safety
/// In addition to the canonical storage/lifetime contract, these exact bytes
/// must already satisfy complete schema, structure and semantic validation.
#[no_mangle]
pub unsafe extern "C" fn coker_artifact_load(
    storage: *mut c_void,
    storage_bytes: usize,
    bytes: *const u8,
    byte_count: usize,
) -> u32 {
    boundary(|| unsafe { artifact::load(storage.cast(), storage_bytes, bytes, byte_count) })
}

/// # Safety
/// Live artifact and output follow the canonical ownership/disjointness contract.
#[no_mangle]
pub unsafe extern "C" fn coker_artifact_info(
    artifact: *const c_void,
    out: *mut CokerArtifactInfo,
) -> u32 {
    boundary(|| unsafe { artifact::info(artifact.cast(), out) })
}

/// # Safety
/// Live artifact and output follow the canonical ownership/disjointness contract.
#[no_mangle]
pub unsafe extern "C" fn coker_artifact_io(
    artifact: *const c_void,
    output: u32,
    index: usize,
    out: *mut CokerIoInfo,
) -> u32 {
    boundary(|| unsafe { artifact::io(artifact.cast(), output, index, out) })
}

/// # Safety
/// The live artifact has no remaining instances and obeys the canonical contract.
#[no_mangle]
pub unsafe extern "C" fn coker_artifact_destroy(artifact: *mut c_void) -> u32 {
    boundary(|| unsafe { artifact::destroy(artifact.cast()) })
}

/// # Safety
/// All caller-owned storage, live artifact, lifetime and exclusivity requirements
/// in the canonical header hold. No borrowed Rust layout is retained.
#[no_mangle]
pub unsafe extern "C" fn coker_instance_init(
    storage: *mut c_void,
    storage_bytes: usize,
    artifact: *const c_void,
    workspace: *mut u8,
    workspace_bytes: usize,
) -> u32 {
    boundary(|| unsafe {
        instance::init(
            storage.cast(),
            storage_bytes,
            artifact.cast(),
            workspace,
            workspace_bytes,
        )
    })
}

/// # Safety
/// The live instance is externally serialized. Flat buffers and report satisfy
/// the canonical lifetime, alignment, extent and disjointness requirements.
#[no_mangle]
pub unsafe extern "C" fn coker_instance_execute(
    instance: *mut c_void,
    input: *const f32,
    input_length: usize,
    output: *mut f32,
    output_length: usize,
    report: *mut CokerExecutionReport,
) -> u32 {
    let pointer = instance.cast::<InstanceHandle>();
    let code = boundary(|| unsafe {
        instance::execute(pointer, input, input_length, output, output_length, report)
    });
    if code == PANIC {
        unsafe { instance::invalidate_after_panic(pointer) };
    }
    code
}

/// # Safety
/// The live instance is externally serialized; `out` follows the canonical
/// output-struct and disjointness requirements.
#[no_mangle]
pub unsafe extern "C" fn coker_instance_diagnostic(
    instance: *const c_void,
    index: usize,
    out: *mut CokerQpDiagnostic,
) -> u32 {
    boundary(|| unsafe { instance::diagnostic(instance.cast(), index, out) })
}

/// # Safety
/// The live instance and its immutable artifact obey the canonical contract.
#[no_mangle]
pub unsafe extern "C" fn coker_instance_reset(instance: *mut c_void) -> u32 {
    let pointer = instance.cast::<InstanceHandle>();
    let code = boundary(|| unsafe { instance::reset(pointer) });
    if code == PANIC {
        unsafe { instance::invalidate_after_panic(pointer) };
    }
    code
}

/// # Safety
/// The instance storage is live and externally serialized as in the header.
#[no_mangle]
pub unsafe extern "C" fn coker_instance_destroy(instance: *mut c_void) -> u32 {
    boundary(|| unsafe { instance::destroy(instance.cast()) })
}

#[cfg(all(test, feature = "std"))]
mod tests;
