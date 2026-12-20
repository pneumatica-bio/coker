use core::{
    mem::{align_of, size_of},
    slice,
};
use pyo3::buffer::{Element, PyBuffer};

#[derive(Debug)]
pub enum BufferFailure {
    Rank,
    Contiguous,
    InvalidExtent,
    NullNonempty,
    Misaligned,
    Readonly,
    Length { expected: usize, actual: usize },
}

/// PyBuffer::get checks the element format using PyO3's Element implementation.
/// Check the remaining slice and execution-boundary requirements before any
/// Rust reference is formed. A NULL pointer is valid only for an empty buffer.
pub fn check<T: Element>(
    buffer: &PyBuffer<T>,
    expected: Option<usize>,
    writable: bool,
) -> Result<(), BufferFailure> {
    if buffer.dimensions() != 1 {
        return Err(BufferFailure::Rank);
    }
    if !buffer.is_c_contiguous() {
        return Err(BufferFailure::Contiguous);
    }
    if buffer.item_size() != size_of::<T>()
        || buffer.item_count().checked_mul(size_of::<T>()) != Some(buffer.len_bytes())
        || buffer.len_bytes() > isize::MAX as usize
        || (buffer.buf_ptr() as usize)
            .checked_add(buffer.len_bytes())
            .is_none()
    {
        return Err(BufferFailure::InvalidExtent);
    }
    if buffer.len_bytes() != 0 && buffer.buf_ptr().is_null() {
        return Err(BufferFailure::NullNonempty);
    }
    if !(buffer.buf_ptr() as usize).is_multiple_of(align_of::<T>()) {
        return Err(BufferFailure::Misaligned);
    }
    if writable && buffer.readonly() {
        return Err(BufferFailure::Readonly);
    }
    if let Some(expected) = expected {
        if buffer.item_count() != expected {
            return Err(BufferFailure::Length {
                expected,
                actual: buffer.item_count(),
            });
        }
    }
    Ok(())
}

pub fn overlap(a: (usize, usize), b: (usize, usize)) -> bool {
    a.1 != 0 && b.1 != 0 && a.0 < b.0.saturating_add(b.1) && b.0 < a.0.saturating_add(a.1)
}

pub fn range<T: Element>(buffer: &PyBuffer<T>) -> (usize, usize) {
    (buffer.buf_ptr() as usize, buffer.len_bytes())
}

pub fn readable<T: Element>(buffer: &PyBuffer<T>) -> &[T] {
    // SAFETY: callers admit the typed, contiguous aligned buffer first. Its
    // exporter stays pinned for the entire borrow, including native execution.
    let pointer = if buffer.item_count() == 0 {
        core::ptr::NonNull::<T>::dangling().as_ptr()
    } else {
        buffer.buf_ptr().cast::<T>()
    };
    unsafe { slice::from_raw_parts(pointer, buffer.item_count()) }
}

pub fn writable<T: Element>(buffer: &mut PyBuffer<T>) -> &mut [T] {
    // SAFETY: callers additionally admit writeability and non-overlap with every
    // shared input and the fixed bound workspace before forming this borrow.
    let pointer = if buffer.item_count() == 0 {
        core::ptr::NonNull::<T>::dangling().as_ptr()
    } else {
        buffer.buf_ptr().cast::<T>()
    };
    unsafe { slice::from_raw_parts_mut(pointer, buffer.item_count()) }
}
