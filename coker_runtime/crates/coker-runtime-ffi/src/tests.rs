use super::*;
use coker_bytecode::{
    BytecodeModule, CompiledArtifact, GatherLayer, InputSpec, Layer, OutputSpec, Program,
    WorkspaceRequirements,
};
use std::{
    alloc::{alloc_zeroed, dealloc, GlobalAlloc, Layout, System},
    cell::Cell,
    ptr,
};

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

struct TrackingAllocator;
fn record_allocation() {
    let _ = TRACKING.try_with(|tracking| {
        if tracking.get() {
            let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
        }
    });
}
unsafe impl GlobalAlloc for TrackingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_allocation();
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_allocation();
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record_allocation();
        unsafe { System.realloc(pointer, layout, size) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) };
    }
}
#[global_allocator]
static ALLOCATOR: TrackingAllocator = TrackingAllocator;

fn allocation_free(operation: impl FnOnce()) {
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            TRACKING.with(|tracking| tracking.set(false));
        }
    }
    ALLOCATIONS.with(|count| count.set(0));
    TRACKING.with(|tracking| tracking.set(true));
    let guard = Guard;
    operation();
    drop(guard);
    assert_eq!(ALLOCATIONS.with(Cell::get), 0);
}

struct Storage {
    pointer: *mut u8,
    layout: Layout,
}
impl Storage {
    fn new(bytes: usize, alignment: usize) -> Self {
        let layout = Layout::from_size_align(bytes.max(1), alignment).unwrap();
        let pointer = unsafe { alloc_zeroed(layout) };
        assert!(!pointer.is_null());
        Self { pointer, layout }
    }
    fn handle(&self) -> *mut c_void {
        self.pointer.cast()
    }
    fn len(&self) -> usize {
        self.layout.size()
    }
}
impl Drop for Storage {
    fn drop(&mut self) {
        unsafe { dealloc(self.pointer, self.layout) };
    }
}

// Used only with the ABI's all-primitive repr(C) output structs.
fn output<T>() -> T {
    let mut value = core::mem::MaybeUninit::<T>::zeroed();
    let prefix = value.as_mut_ptr().cast::<u32>();
    unsafe {
        prefix.write(size_of::<T>() as u32);
        prefix.add(1).write(ABI_VERSION);
        value.assume_init()
    }
}

fn model(empty: bool) -> CompiledArtifact {
    let program = if empty {
        Program::new(0, vec![], vec![], vec![])
    } else {
        Program::new(
            2,
            vec![InputSpec {
                workspace_offset: 0,
                length: 1,
            }],
            vec![OutputSpec {
                workspace_offset: 1,
                length: 1,
            }],
            vec![Layer::Gather(GatherLayer {
                source_offsets: vec![0],
                destination_offset: 1,
            })],
        )
    };
    CompiledArtifact::finalize(BytecodeModule::new(
        WorkspaceRequirements {
            byte_len: if empty { 0 } else { 8 },
            alignment: 32,
        },
        vec![program],
    ))
    .unwrap()
}

struct Artifact {
    model: CompiledArtifact,
    storage: Storage,
    info: CokerArtifactInfo,
}
impl Artifact {
    fn new(empty: bool) -> Self {
        let model = model(empty);
        let mut requirements = output::<CokerStorageRequirements>();
        assert_eq!(
            unsafe { coker_artifact_storage_requirements(&mut requirements) },
            OK
        );
        let storage = Storage::new(requirements.bytes, requirements.alignment);
        allocation_free(|| {
            assert_eq!(
                unsafe {
                    coker_artifact_load(
                        storage.handle(),
                        storage.len(),
                        model.as_bytes().as_ptr(),
                        model.as_bytes().len(),
                    )
                },
                OK
            );
        });
        let mut info = output::<CokerArtifactInfo>();
        allocation_free(|| {
            assert_eq!(
                unsafe { coker_artifact_info(storage.handle(), &mut info) },
                OK
            );
        });
        Self {
            model,
            storage,
            info,
        }
    }
}
impl Drop for Artifact {
    fn drop(&mut self) {
        assert_eq!(unsafe { coker_artifact_destroy(self.storage.handle()) }, OK);
    }
}

#[test]
fn trusted_lifecycle_is_allocation_free_and_instances_are_isolated() {
    let artifact = Artifact::new(false);
    let first = Storage::new(
        artifact.info.instance_bytes,
        artifact.info.instance_alignment,
    );
    let second = Storage::new(
        artifact.info.instance_bytes,
        artifact.info.instance_alignment,
    );
    let first_workspace = Storage::new(
        artifact.info.workspace_bytes,
        artifact.info.workspace_alignment,
    );
    let second_workspace = Storage::new(
        artifact.info.workspace_bytes,
        artifact.info.workspace_alignment,
    );
    let mut report = output::<CokerExecutionReport>();
    let mut diagnostic = output::<CokerQpDiagnostic>();
    allocation_free(|| unsafe {
        for (instance, workspace) in [(&first, &first_workspace), (&second, &second_workspace)] {
            assert_eq!(
                coker_instance_init(
                    instance.handle(),
                    instance.len(),
                    artifact.storage.handle(),
                    workspace.pointer,
                    artifact.info.workspace_bytes
                ),
                OK
            );
        }
        for value in [3.0, -2.0, 11.0] {
            let input = [value];
            let mut first_output = [123.0];
            let mut second_output = [456.0];
            assert_eq!(
                coker_instance_execute(
                    first.handle(),
                    input.as_ptr(),
                    1,
                    first_output.as_mut_ptr(),
                    1,
                    &mut report
                ),
                OK
            );
            assert_eq!(first_output, input);
            assert_eq!(report.output_valid, 1);
            assert_eq!(report.qp_count, 0);
            assert_eq!(
                coker_instance_diagnostic(first.handle(), 0, &mut diagnostic),
                BUFFER_LENGTH
            );
            assert_eq!(coker_instance_reset(first.handle()), OK);
            let other = [-value];
            assert_eq!(
                coker_instance_execute(
                    second.handle(),
                    other.as_ptr(),
                    1,
                    second_output.as_mut_ptr(),
                    1,
                    &mut report
                ),
                OK
            );
            assert_eq!(second_output, other);
        }
        assert_eq!(coker_instance_destroy(first.handle()), OK);
        assert_eq!(coker_instance_reset(first.handle()), NOT_INITIALIZED);
        assert_eq!(coker_instance_destroy(first.handle()), NOT_INITIALIZED);
        assert_eq!(coker_instance_destroy(second.handle()), OK);
    });
}

#[test]
fn null_empty_buffers_keep_advertised_workspace_identity() {
    let artifact = Artifact::new(true);
    assert_eq!(artifact.info.workspace_bytes, 0);
    assert_eq!(artifact.info.workspace_alignment, 32);
    let instance = Storage::new(
        artifact.info.instance_bytes,
        artifact.info.instance_alignment,
    );
    let mut report = output::<CokerExecutionReport>();
    allocation_free(|| unsafe {
        assert_eq!(
            coker_instance_init(
                instance.handle(),
                instance.len(),
                artifact.storage.handle(),
                ptr::null_mut(),
                0
            ),
            OK
        );
        for _ in 0..3 {
            assert_eq!(
                coker_instance_execute(
                    instance.handle(),
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    0,
                    &mut report
                ),
                OK
            );
            assert_eq!(report.output_valid, 1);
            assert_eq!(coker_instance_reset(instance.handle()), OK);
        }
        assert_eq!(coker_instance_destroy(instance.handle()), OK);
    });
}

#[test]
fn admission_rejects_aliases_and_invalidates_prior_reports() {
    let artifact = Artifact::new(false);
    let instance = Storage::new(
        artifact.info.instance_bytes,
        artifact.info.instance_alignment,
    );
    let workspace = Storage::new(
        artifact.info.workspace_bytes,
        artifact.info.workspace_alignment,
    );
    let input = [7.0];
    let mut result = [900.0];
    let mut report = output::<CokerExecutionReport>();
    let mut diagnostic = output::<CokerQpDiagnostic>();
    unsafe {
        assert_eq!(
            coker_instance_init(
                instance.handle(),
                instance.len(),
                artifact.storage.handle(),
                workspace.pointer,
                artifact.info.workspace_bytes
            ),
            OK
        );
        assert_eq!(
            coker_instance_execute(
                instance.handle(),
                input.as_ptr(),
                1,
                result.as_mut_ptr(),
                1,
                &mut report
            ),
            OK
        );
        result[0] = 900.0;
        assert_eq!(
            coker_instance_execute(
                instance.handle(),
                input.as_ptr(),
                0,
                result.as_mut_ptr(),
                1,
                &mut report
            ),
            BUFFER_LENGTH
        );
        assert_eq!(result, [900.0]);
        assert_eq!(report.output_valid, 0);
        assert_eq!(report.qp_count, 0);
        assert_eq!(report.qp_status, 4);
        assert_eq!(
            coker_instance_diagnostic(instance.handle(), 0, &mut diagnostic),
            BUFFER_LENGTH
        );
        assert_eq!(
            coker_instance_execute(
                instance.handle(),
                ptr::null(),
                1,
                result.as_mut_ptr(),
                1,
                &mut report
            ),
            INVALID_ARGUMENT
        );
        assert_eq!(report.output_valid, 0);
        assert_eq!(
            coker_instance_execute(
                instance.handle(),
                input.as_ptr(),
                1,
                result.as_mut_ptr(),
                1,
                instance.pointer.cast()
            ),
            OVERLAP
        );
        assert_eq!(
            coker_instance_execute(
                instance.handle(),
                input.as_ptr(),
                1,
                result.as_mut_ptr(),
                1,
                workspace.pointer.cast()
            ),
            OVERLAP
        );
        assert_eq!(
            coker_instance_execute(
                instance.handle(),
                input.as_ptr(),
                1,
                result.as_mut_ptr(),
                1,
                artifact.model.as_bytes().as_ptr().cast_mut().cast()
            ),
            OVERLAP
        );
        assert_eq!(
            coker_artifact_info(
                artifact.storage.handle(),
                artifact.model.as_bytes().as_ptr().cast_mut().cast()
            ),
            OVERLAP
        );
        assert_eq!(
            coker_artifact_info(artifact.storage.handle(), artifact.storage.pointer.cast()),
            OVERLAP
        );
        report.abi_version = 2;
        assert_eq!(
            coker_instance_execute(
                instance.handle(),
                input.as_ptr(),
                1,
                result.as_mut_ptr(),
                1,
                &mut report
            ),
            ABI_MISMATCH
        );
        assert_eq!(report.abi_version, 2);
        assert_eq!(result, [900.0]);
        assert_eq!(coker_instance_destroy(instance.handle()), OK);
    }
}

#[test]
fn loading_rejects_invalid_storage_without_creating_a_handle() {
    let model = model(false);
    let bytes = model.as_bytes();
    let mut requirements = output::<CokerStorageRequirements>();
    let mut info = output::<CokerArtifactInfo>();
    unsafe {
        assert_eq!(coker_artifact_validate(bytes.as_ptr(), bytes.len()), OK);
        assert_eq!(coker_artifact_storage_requirements(&mut requirements), OK);
    }
    let storage = Storage::new(requirements.bytes, requirements.alignment);
    unsafe {
        for (pointer, length) in [
            (storage.handle(), storage.len() - 1),
            (storage.pointer.add(1).cast(), storage.len() - 1),
        ] {
            assert_eq!(
                coker_artifact_load(pointer, length, bytes.as_ptr(), bytes.len()),
                STORAGE
            );
        }
        for (pointer, length, expected) in [
            (usize::MAX as *const u8, 16, INVALID_ARGUMENT),
            (bytes.as_ptr(), usize::MAX, INVALID_ARGUMENT),
            (storage.pointer.cast_const(), storage.len(), OVERLAP),
        ] {
            assert_eq!(
                coker_artifact_load(storage.handle(), storage.len(), pointer, length),
                expected
            );
        }
        assert_eq!(
            coker_artifact_info(storage.handle(), &mut info),
            NOT_INITIALIZED
        );
        allocation_free(|| {
            assert_eq!(
                coker_artifact_load(storage.handle(), storage.len(), bytes.as_ptr(), bytes.len()),
                OK
            );
        });
        assert_eq!(coker_artifact_destroy(storage.handle()), OK);
        assert_eq!(coker_artifact_destroy(storage.handle()), NOT_INITIALIZED);
    }
}

#[test]
fn validation_rejects_malformed_headers_structure_and_exact_qp_capacity() {
    let model = model(false);
    let bytes = model.as_bytes();
    let bad = Storage::new(bytes.len(), model.validated().archive_alignment());
    unsafe {
        for (pointer, length, expected) in [
            (bytes.as_ptr(), 15, INVALID_ARTIFACT),
            (ptr::null(), 0, INVALID_ARTIFACT),
            (ptr::null(), 1, INVALID_ARGUMENT),
            (usize::MAX as *const u8, 16, INVALID_ARGUMENT),
            (bytes.as_ptr(), usize::MAX, INVALID_ARGUMENT),
        ] {
            assert_eq!(coker_artifact_validate(pointer, length), expected);
        }
        ptr::copy_nonoverlapping(bytes.as_ptr(), bad.pointer, bytes.len());
        bad.pointer.add(8).write(0xff);
        assert_eq!(coker_artifact_validate(bad.pointer, bad.len()), UNSUPPORTED);
        ptr::copy_nonoverlapping(bytes.as_ptr(), bad.pointer, bytes.len());
        // Keep the header valid while corrupting archived relative pointers.
        ptr::write_bytes(bad.pointer.add(16), 0xff, bytes.len() - 16);
        assert_eq!(
            coker_artifact_validate(bad.pointer, bad.len()),
            INVALID_ARTIFACT
        );
        ptr::copy_nonoverlapping(bytes.as_ptr(), bad.pointer, bytes.len());
        bad.pointer.add(12).write(1); // Ordinary graph has zero QP visits.
        assert_eq!(
            coker_artifact_validate(bad.pointer, bad.len()),
            INVALID_ARTIFACT
        );
    }
}

#[test]
fn output_prefix_size_is_checked_without_writing_an_undersized_object() {
    let mut prefix = [8u32, ABI_VERSION, 0x1234_5678];
    assert_eq!(
        unsafe { coker_runtime_info(prefix.as_mut_ptr().cast()) },
        ABI_MISMATCH
    );
    assert_eq!(prefix, [8, ABI_VERSION, 0x1234_5678]);
    let mut requirements = output::<CokerStorageRequirements>();
    requirements.abi_version = 0;
    assert_eq!(
        unsafe { coker_artifact_storage_requirements(&mut requirements) },
        ABI_MISMATCH
    );
    assert_eq!(requirements.abi_version, 0);
}
