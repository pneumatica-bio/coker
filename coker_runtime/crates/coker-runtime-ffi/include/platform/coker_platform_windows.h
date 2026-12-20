#ifndef COKER_PLATFORM_WINDOWS_H
#define COKER_PLATFORM_WINDOWS_H

#include "coker_platform_portable.h"

#define COKER_PLATFORM_MEMCPY coker_portable_memcpy
#define COKER_PLATFORM_MEMMOVE coker_portable_memmove
#define COKER_PLATFORM_MEMSET coker_portable_memset
#define COKER_PLATFORM_MEMCMP coker_portable_memcmp
#define COKER_PLATFORM_BCMP coker_portable_bcmp

#if defined(_MSC_VER)
#include <intrin.h>
COKER_PLATFORM_NORETURN static inline void coker_windows_abort(uint32_t reason) {
    /* Compiler intrinsic: emits the fatal instruction, not a CRT/Win32 call. */
    __fastfail((unsigned int)reason);
}
#define COKER_PLATFORM_ABORT coker_windows_abort

/* Observed MSVC requirements: compiler floating-point-use data marker and
 * private fatal personality with the __CxxFrameHandler3 function ABI.
 * The SDK archive references only the private name, never a global CRT alias.
 */
/* A real toolchain-provided __chkstk wins when present. Otherwise resolve to
 * our page-touching implementation in the packaged core archive, not the CRT.
 * This compiler ABI function cannot be implemented as an ordinary x64 C call.
 */
#if defined(_M_X64)
#define COKER_PLATFORM_STACK_PROBE_LINK \
    __pragma(comment(linker, "/alternatename:__chkstk=coker_platform_stack_probe"))
#else
#define COKER_PLATFORM_STACK_PROBE_LINK
#endif
#define COKER_PLATFORM_DEFINE_COMPILER_HOOKS \
    int _fltused = 0x9875; \
    COKER_PLATFORM_STACK_PROBE_LINK
#define COKER_PLATFORM_UNWIND_ABI 1
#define COKER_PLATFORM_DEFINE_UNWIND_HOOK \
    COKER_PLATFORM_NORETURN COKER_PLATFORM_PRIVATE int COKER_PLATFORM_CALL \
    coker_platform_unwind_abort(void *record, void *frame, void *context, void *dispatcher) { \
        (void)record; \
        (void)frame; \
        (void)context; \
        (void)dispatcher; \
        coker_platform_abort(COKER_PLATFORM_ABORT_UNWIND); \
    }
#elif defined(__GNUC__) || defined(__clang__)
COKER_PLATFORM_NORETURN static inline void coker_windows_abort(uint32_t reason) {
    (void)reason;
    __builtin_trap();
}
#define COKER_PLATFORM_ABORT coker_windows_abort
#else
#define COKER_PLATFORM_ABORT coker_portable_abort
#endif

#endif
