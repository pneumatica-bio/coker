use crate::abi::{ABI_MISMATCH, ABI_VERSION, INVALID_ARGUMENT, OVERLAP};
use core::{
    mem::{align_of, size_of},
    slice,
};

#[derive(Clone, Copy)]
pub(crate) struct Region {
    start: usize,
    end: usize,
}

impl Region {
    pub fn new<T>(
        pointer: *const T,
        bytes: usize,
        alignment: usize,
        error: u32,
    ) -> Result<Self, u32> {
        let start = pointer as usize;
        if bytes > isize::MAX as usize
            || alignment == 0
            || !alignment.is_power_of_two()
            || (start == 0 && bytes != 0)
            || (start != 0 && !start.is_multiple_of(alignment))
        {
            return Err(error);
        }
        let end = start.checked_add(bytes).ok_or(error)?;
        Ok(Self { start, end })
    }

    pub fn object<T>(pointer: *const T, error: u32) -> Result<Self, u32> {
        if pointer.is_null() {
            return Err(error);
        }
        Self::new(pointer, size_of::<T>(), align_of::<T>(), error)
    }

    /// Conservative address-only span for deciding whether an error report may
    /// be written. This never admits a buffer or permits a reference. Overflow
    /// extends the span to the top of the address space; NULL has no allocation.
    pub fn admission_span<T>(pointer: *const T, bytes: Option<usize>) -> Self {
        let start = pointer as usize;
        let end = if start == 0 {
            0
        } else {
            bytes
                .and_then(|bytes| start.checked_add(bytes))
                .unwrap_or(usize::MAX)
        };
        Self { start, end }
    }

    pub fn overlaps(self, other: Self) -> bool {
        self.start != self.end
            && other.start != other.end
            && self.start < other.end
            && other.start < self.end
    }
}

pub(crate) fn disjoint(region: Region, others: &[Region]) -> Result<(), u32> {
    if others.iter().any(|other| region.overlaps(*other)) {
        Err(OVERLAP)
    } else {
        Ok(())
    }
}

/// The caller guarantees at least the two prefix words are readable, and a
/// matching prefix guarantees the full object extent. No mutable reference is
/// created; overlaps are rejected even before reading the prefix.
pub(crate) unsafe fn admit_output<T>(out: *mut T, protected: &[Region]) -> Result<Region, u32> {
    let range = Region::object(out, INVALID_ARGUMENT)?;
    disjoint(range, protected)?;
    let prefix = out.cast::<u32>();
    let supplied = unsafe { prefix.read() };
    let version = unsafe { prefix.add(1).read() };
    if supplied != size_of::<T>() as u32 || version != ABI_VERSION {
        return Err(ABI_MISMATCH);
    }
    Ok(range)
}

pub(crate) fn element_bytes<T>(length: usize) -> Result<usize, u32> {
    length
        .checked_mul(size_of::<T>())
        .filter(|size| *size <= isize::MAX as usize)
        .ok_or(INVALID_ARGUMENT)
}

/// Empty slice bases must still be non-null and suitably aligned. In particular
/// empty workspaces use the artifact's advertised alignment, not u8's alignment.
pub(crate) fn normalized<T>(pointer: *mut T, alignment: usize) -> *mut T {
    if pointer.is_null() {
        alignment as *mut T
    } else {
        pointer
    }
}

pub(crate) unsafe fn bytes<'a>(pointer: *const u8, length: usize) -> &'a [u8] {
    unsafe { slice::from_raw_parts(normalized(pointer.cast_mut(), 1), length) }
}

pub(crate) unsafe fn workspace<'a>(
    pointer: *mut u8,
    length: usize,
    alignment: usize,
) -> &'a mut [u8] {
    unsafe { slice::from_raw_parts_mut(normalized(pointer, alignment), length) }
}

pub(crate) unsafe fn floats<'a>(pointer: *const f32, length: usize) -> &'a [f32] {
    unsafe { slice::from_raw_parts(normalized(pointer.cast_mut(), align_of::<f32>()), length) }
}

pub(crate) unsafe fn floats_mut<'a>(pointer: *mut f32, length: usize) -> &'a mut [f32] {
    unsafe { slice::from_raw_parts_mut(normalized(pointer, align_of::<f32>()), length) }
}
