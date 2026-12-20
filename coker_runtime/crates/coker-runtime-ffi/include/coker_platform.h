#ifndef COKER_PLATFORM_H
#define COKER_PLATFORM_H

#include <stddef.h>
#include <stdint.h>

/* This header configures platform/coker_platform.c, not the runtime ABI layout.
 * Build the shim as C11 with the same target ABI as the Rust core archive:
 *   MSVC: /GS- /Zl /Oi-
 *   GCC/Clang: -ffreestanding -fno-builtin -fno-stack-protector
 * Disable automatic CRT/default-library linkage in the final link as well.
 * The shim must not depend on libc, an OS, allocation, or returning fatal hooks.
 *
 * To add a platform, set COKER_PLATFORM_HEADER to a quoted include path and
 * provide all six COKER_PLATFORM_* hooks below. The header may use the static
 * helpers in coker_platform_portable.h. Hooks use ordinary C ABI semantics;
 * memcpy requires nonoverlap, memmove permits overlap, comparisons interpret
 * unsigned bytes, and all memory hooks must support zero length without access.
 * The abort hook receives one of the stable reason codes below and never returns
 * or unwinds. Generic halt spins forever; supplied host headers emit fatal
 * compiler instructions when available. No platform Rust changes are required.
 */
#define COKER_PLATFORM_ABI_VERSION UINT32_C(1)
#define COKER_PLATFORM_ABORT_PANIC UINT32_C(1)
#define COKER_PLATFORM_ABORT_ALLOCATION UINT32_C(2)
#define COKER_PLATFORM_ABORT_DEALLOCATION UINT32_C(3)
#define COKER_PLATFORM_ABORT_UNWIND UINT32_C(4)

#ifndef COKER_PLATFORM_CALL
#if defined(_MSC_VER)
#define COKER_PLATFORM_CALL __cdecl
#else
#define COKER_PLATFORM_CALL
#endif
#endif

#include "coker_platform_portable.h"

#ifndef COKER_PLATFORM_HEADER
#if defined(_WIN32)
#define COKER_PLATFORM_HEADER "platform/coker_platform_windows.h"
#elif defined(__linux__)
#define COKER_PLATFORM_HEADER "platform/coker_platform_linux.h"
#else
#define COKER_PLATFORM_HEADER "platform/coker_platform_generic.h"
#endif
#endif
#include COKER_PLATFORM_HEADER

#if !defined(COKER_PLATFORM_MEMCPY) || !defined(COKER_PLATFORM_MEMMOVE) || \
    !defined(COKER_PLATFORM_MEMSET) || !defined(COKER_PLATFORM_MEMCMP) || \
    !defined(COKER_PLATFORM_BCMP) || !defined(COKER_PLATFORM_ABORT)
#error "Platform header must define all six COKER_PLATFORM_* hooks"
#endif

/* A real strlen is needed by linked alloc objects on the probed MSVC target.
 * Custom shims may override it. Compiler ABI definitions, if required, belong
 * in their selected header's COKER_PLATFORM_DEFINE_COMPILER_HOOKS macro.
 */
#ifndef COKER_PLATFORM_STRLEN
#define COKER_PLATFORM_STRLEN coker_portable_strlen
#endif

/* Precompiled core/alloc can carry unwind metadata despite panic=abort. The
 * builder isolates its personality references under a private symbol. The
 * selected header must use that personality's actual function ABI, terminate
 * prohibited unwind, and never emulate or interpose a CRT handler.
 */
#ifndef COKER_PLATFORM_PRIVATE
#if defined(__GNUC__) && !defined(_MSC_VER)
#define COKER_PLATFORM_PRIVATE __attribute__((visibility("hidden")))
#else
#define COKER_PLATFORM_PRIVATE
#endif
#endif
#if defined(COKER_PLATFORM_REQUIRED_UNWIND_ABI)
#if !defined(COKER_PLATFORM_UNWIND_ABI) || \
    COKER_PLATFORM_REQUIRED_UNWIND_ABI != COKER_PLATFORM_UNWIND_ABI
#error "Selected platform header does not support the required compiler unwind ABI"
#endif
#if !defined(COKER_PLATFORM_DEFINE_UNWIND_HOOK)
#error "Selected platform header must define the required private unwind hook"
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Stable callback used by the standalone Rust panic and allocator prohibition.
 * This is not an error-returning API. Custom handlers must not call back into
 * the runtime, allocate, return, or allow an exception/unwind to escape.
 */
COKER_PLATFORM_NORETURN void COKER_PLATFORM_CALL coker_platform_abort(uint32_t reason);

#ifdef __cplusplus
}
#endif

#endif
