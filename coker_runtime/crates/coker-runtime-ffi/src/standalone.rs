//! Final-binary support for the heap-free C deployment SDK.
//!
//! The transitive `alloc` dependency needs a global allocator even though the
//! exported deployment paths never allocate. This is an allocation prohibition,
//! not a heap implementation: every allocator operation terminates immediately.
//! Optional std hosts own their allocator and panic policy instead.
use core::{
    alloc::{GlobalAlloc, Layout},
    panic::PanicInfo,
};

const PANIC: u32 = 1;
const ALLOCATION: u32 = 2;
const DEALLOCATION: u32 = 3;

extern "C" {
    /// Implemented by platform/coker_platform.c, never by a platform Rust branch.
    /// The selected C shim must terminate without unwinding or returning.
    fn coker_platform_abort(reason: u32) -> !;
}

struct AllocationForbidden;

// SAFETY: no operation returns a pointer, reads caller memory, or returns at all.
// This preserves the allocator contract without admitting a hidden heap path.
unsafe impl GlobalAlloc for AllocationForbidden {
    unsafe fn alloc(&self, _layout: Layout) -> *mut u8 {
        unsafe { coker_platform_abort(ALLOCATION) }
    }

    unsafe fn alloc_zeroed(&self, _layout: Layout) -> *mut u8 {
        unsafe { coker_platform_abort(ALLOCATION) }
    }

    unsafe fn realloc(&self, _pointer: *mut u8, _layout: Layout, _size: usize) -> *mut u8 {
        unsafe { coker_platform_abort(ALLOCATION) }
    }

    unsafe fn dealloc(&self, _pointer: *mut u8, _layout: Layout) {
        unsafe { coker_platform_abort(DEALLOCATION) }
    }
}

#[global_allocator]
static ALLOCATION_FORBIDDEN: AllocationForbidden = AllocationForbidden;

#[panic_handler]
fn panic(_info: &PanicInfo<'_>) -> ! {
    unsafe { coker_platform_abort(PANIC) }
}
