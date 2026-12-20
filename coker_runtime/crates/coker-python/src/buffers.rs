use super::errors::{bind_error, error};
use coker_python_common::buffers::{self as host_buffers, BufferFailure};
pub(crate) use coker_python_common::buffers::{overlap, range, readable, writable};
use coker_runtime_lib::BindError;
use core::slice;
use pyo3::{
    buffer::{Element, PyBuffer},
    prelude::*,
};

pub(crate) struct Workspace {
    // Owning the PyBuffer pins the exporter and its base allocation, even after
    // the caller drops its view. The owned vector is never resized after bind.
    external: Option<PyBuffer<u8>>,
    owned: Vec<u8>,
    offset: usize,
    len: usize,
    alignment: usize,
}

impl Workspace {
    pub(crate) fn new(
        py: Python<'_>,
        object: Option<&Bound<'_, PyAny>>,
        len: usize,
        alignment: usize,
    ) -> PyResult<Self> {
        if let Some(object) = object {
            let buffer = acquire::<u8>(py, object, "workspace", 1)?;
            check(py, &buffer, "workspace", 1, None, true)?;
            if buffer.len_bytes() < len {
                return Err(bind_error(
                    py,
                    BindError::WorkspaceTooSmall {
                        expected: len,
                        actual: buffer.len_bytes(),
                    },
                ));
            }
            if !(buffer.buf_ptr() as usize).is_multiple_of(alignment) {
                return Err(bind_error(
                    py,
                    BindError::WorkspaceMisaligned {
                        required: alignment,
                    },
                ));
            }
            Ok(Self {
                external: Some(buffer),
                owned: Vec::new(),
                offset: 0,
                len,
                alignment,
            })
        } else {
            let owned = vec![0; len + alignment];
            let offset = (alignment - (owned.as_ptr() as usize % alignment)) % alignment;
            Ok(Self {
                external: None,
                owned,
                offset,
                len,
                alignment,
            })
        }
    }
    pub(crate) fn range(&self) -> (usize, usize) {
        match &self.external {
            // Reject overlap with the complete exporter view, including any
            // unused capacity outside the published execution extent.
            Some(b) => (b.buf_ptr() as usize, b.len_bytes()),
            None => (self.owned.as_ptr() as usize + self.offset, self.len),
        }
    }
    pub(crate) fn bytes(&mut self) -> &mut [u8] {
        match &self.external {
            Some(b) => {
                if self.len == 0 {
                    // A valid empty exporter may use NULL. Empty Rust slices
                    // still require a nonnull, aligned dangling pointer; use a
                    // stable, allocation-free address aligned to the admitted
                    // workspace requirement. It is never dereferenced.
                    return unsafe {
                        slice::from_raw_parts_mut(
                            core::ptr::without_provenance_mut(self.alignment),
                            0,
                        )
                    };
                }
                // SAFETY: admission checked rank/type/extent/writeability and
                // alignment. PyBuffer owns a live, fixed exporter; the runtime's
                // exclusive Python borrow serializes access. Caller buffers are
                // checked for overlap before this reference is formed.
                unsafe { slice::from_raw_parts_mut(b.buf_ptr().cast::<u8>(), self.len) }
            }
            None => &mut self.owned[self.offset..self.offset + self.len],
        }
    }
}

pub(crate) fn acquire<T: Element>(
    py: Python<'_>,
    object: &Bound<'_, PyAny>,
    name: &str,
    class: u8,
) -> PyResult<PyBuffer<T>> {
    PyBuffer::get(object).map_err(|_| {
        error(
            py,
            class,
            &format!("{name}_dtype"),
            format!("{name} must expose a native typed buffer"),
            None,
            None,
        )
    })
}

pub(crate) fn check<T: Element>(
    py: Python<'_>,
    b: &PyBuffer<T>,
    name: &str,
    class: u8,
    expected: Option<usize>,
    writable: bool,
) -> PyResult<()> {
    host_buffers::check(b, expected, writable).map_err(|failure| {
        let (kind, message, expected, actual) = match failure {
            BufferFailure::Rank => ("rank", "must have rank one", None, None),
            BufferFailure::Contiguous => ("contiguous", "must be C-contiguous", None, None),
            BufferFailure::InvalidExtent => ("dtype", "has an invalid byte extent", None, None),
            BufferFailure::NullNonempty => ("extent", "has a null nonempty buffer", None, None),
            BufferFailure::Misaligned => {
                ("misaligned", "has a misaligned base address", None, None)
            }
            BufferFailure::Readonly => ("readonly", "must be writable", None, None),
            BufferFailure::Length { expected, actual } => {
                ("length", "length mismatch", Some(expected), Some(actual))
            }
        };
        error(
            py,
            class,
            &format!("{name}_{kind}"),
            format!("{name} {message}"),
            expected,
            actual,
        )
    })
}
