use crate::{
    abi::{INVALID_ARGUMENT, NOT_INITIALIZED, STORAGE, WORKSPACE},
    memory::{self, Region},
};
use coker_bytecode::ValidatedArtifact;
use coker_runtime::{InstanceState, QpDiagnostic};
use core::{
    mem::{align_of, size_of, MaybeUninit},
    ptr,
};

const ARTIFACT_MAGIC: u64 = 0x434f_4b45_5241_0001;
const INSTANCE_MAGIC: u64 = 0x434f_4b45_5249_0001;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ArtifactHandle {
    pub magic: u64,
    pub identity: usize,
    pub storage_bytes: usize,
    pub bytes: *const u8,
    pub byte_count: usize,
}

impl ArtifactHandle {
    pub unsafe fn read(pointer: *const Self) -> Result<Self, u32> {
        Region::object(pointer, INVALID_ARGUMENT)?;
        // Opaque storage must be zero-initialized or have been initialized by
        // this API. Reading a magic word is not validation of forged handles.
        if unsafe { ptr::addr_of!((*pointer).magic).read() } != ARTIFACT_MAGIC {
            return Err(NOT_INITIALIZED);
        }
        let handle = unsafe { pointer.read() };
        if handle.identity != pointer as usize || handle.storage_bytes < size_of::<Self>() {
            return Err(NOT_INITIALIZED);
        }
        handle.storage_region()?;
        handle.bytes_region()?;
        Ok(handle)
    }

    pub fn storage_region(self) -> Result<Region, u32> {
        Region::new(
            self.identity as *const u8,
            self.storage_bytes,
            align_of::<Self>(),
            STORAGE,
        )
    }

    pub fn bytes_region(self) -> Result<Region, u32> {
        Region::new(self.bytes, self.byte_count, 1, INVALID_ARGUMENT)
    }

    pub unsafe fn view(&self) -> ValidatedArtifact<'_> {
        // The loading caller established validity of these exact immutable bytes.
        // Persist identity, not a borrowed Rust object or extended lifetime.
        unsafe { ValidatedArtifact::from_trusted_bytes(memory::bytes(self.bytes, self.byte_count)) }
    }

    pub unsafe fn initialize(
        storage: *mut Self,
        storage_bytes: usize,
        bytes: *const u8,
        byte_count: usize,
    ) {
        unsafe {
            storage.write(Self {
                magic: ARTIFACT_MAGIC,
                identity: storage as usize,
                storage_bytes,
                bytes,
                byte_count,
            })
        };
    }
}

#[repr(C)]
pub(crate) struct InstanceHandle {
    magic: u64,
    identity: usize,
    storage_bytes: usize,
    artifact: *const ArtifactHandle,
    workspace: *mut u8,
    workspace_bytes: usize,
    workspace_alignment: usize,
    capacity: usize,
    diagnostic_count: usize,
    pub state: MaybeUninit<InstanceState>,
}

#[derive(Clone, Copy)]
pub(crate) struct InstanceSnapshot {
    pub pointer: *mut InstanceHandle,
    pub storage_bytes: usize,
    pub artifact: *const ArtifactHandle,
    pub workspace: *mut u8,
    pub workspace_bytes: usize,
    pub workspace_alignment: usize,
    pub capacity: usize,
    pub diagnostic_count: usize,
}

pub(crate) fn instance_alignment() -> usize {
    align_of::<InstanceHandle>().max(align_of::<QpDiagnostic>())
}

const DIAGNOSTIC_OFFSET: usize = (size_of::<InstanceHandle>() + align_of::<QpDiagnostic>() - 1)
    & !(align_of::<QpDiagnostic>() - 1);

pub(crate) fn instance_bytes(capacity: usize) -> Result<usize, u32> {
    capacity
        .checked_mul(size_of::<QpDiagnostic>())
        .and_then(|tail| DIAGNOSTIC_OFFSET.checked_add(tail))
        .filter(|bytes| *bytes <= isize::MAX as usize)
        .ok_or(STORAGE)
}

impl InstanceSnapshot {
    pub unsafe fn read(pointer: *const InstanceHandle) -> Result<Self, u32> {
        Region::object(pointer, INVALID_ARGUMENT)?;
        if unsafe { ptr::addr_of!((*pointer).magic).read() } != INSTANCE_MAGIC
            || unsafe { ptr::addr_of!((*pointer).identity).read() } != pointer as usize
        {
            return Err(NOT_INITIALIZED);
        }
        // Read only initialized primitive fields. The native state is touched
        // only after the live marker and all bounds/overlap admission checks.
        let snapshot = Self {
            pointer: pointer.cast_mut(),
            storage_bytes: unsafe { ptr::addr_of!((*pointer).storage_bytes).read() },
            artifact: unsafe { ptr::addr_of!((*pointer).artifact).read() },
            workspace: unsafe { ptr::addr_of!((*pointer).workspace).read() },
            workspace_bytes: unsafe { ptr::addr_of!((*pointer).workspace_bytes).read() },
            workspace_alignment: unsafe { ptr::addr_of!((*pointer).workspace_alignment).read() },
            capacity: unsafe { ptr::addr_of!((*pointer).capacity).read() },
            diagnostic_count: unsafe { ptr::addr_of!((*pointer).diagnostic_count).read() },
        };
        if snapshot.storage_bytes < instance_bytes(snapshot.capacity)?
            || snapshot.diagnostic_count > snapshot.capacity
        {
            return Err(NOT_INITIALIZED);
        }
        snapshot.storage_region()?;
        snapshot.workspace_region()?;
        Ok(snapshot)
    }

    pub fn storage_region(self) -> Result<Region, u32> {
        Region::new(
            self.pointer,
            self.storage_bytes,
            instance_alignment(),
            STORAGE,
        )
    }

    pub fn workspace_region(self) -> Result<Region, u32> {
        Region::new(
            self.workspace,
            self.workspace_bytes,
            self.workspace_alignment,
            WORKSPACE,
        )
    }

    pub unsafe fn diagnostics(self) -> *mut QpDiagnostic {
        // The required complete tail extent was checked before this method.
        unsafe { self.pointer.cast::<u8>().add(DIAGNOSTIC_OFFSET).cast() }
    }

    pub unsafe fn invalidate(self) {
        unsafe {
            (*self.pointer).state.assume_init_mut().invalidate_results();
            ptr::addr_of_mut!((*self.pointer).diagnostic_count).write(0);
        }
    }

    pub unsafe fn set_count(self, count: usize) {
        unsafe { ptr::addr_of_mut!((*self.pointer).diagnostic_count).write(count) };
    }
}

pub(crate) unsafe fn initialize_instance(snapshot: InstanceSnapshot, state: InstanceState) {
    unsafe {
        snapshot.pointer.write(InstanceHandle {
            magic: INSTANCE_MAGIC,
            identity: snapshot.pointer as usize,
            storage_bytes: snapshot.storage_bytes,
            artifact: snapshot.artifact,
            workspace: snapshot.workspace,
            workspace_bytes: snapshot.workspace_bytes,
            workspace_alignment: snapshot.workspace_alignment,
            capacity: snapshot.capacity,
            diagnostic_count: 0,
            state: MaybeUninit::new(state),
        })
    };
    for index in 0..snapshot.capacity {
        unsafe {
            snapshot
                .diagnostics()
                .add(index)
                .write(QpDiagnostic::default())
        };
    }
}

pub(crate) unsafe fn clear_magic<T>(pointer: *mut T) {
    // Both private headers start with their initialized integer marker. No
    // owning heap or borrowed objects require destruction.
    unsafe { pointer.cast::<u64>().write(0) };
}
