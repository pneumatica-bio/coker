#ifndef COKER_PLATFORM_LINUX_H
#define COKER_PLATFORM_LINUX_H

#include "coker_platform_portable.h"

#define COKER_PLATFORM_MEMCPY coker_portable_memcpy
#define COKER_PLATFORM_MEMMOVE coker_portable_memmove
#define COKER_PLATFORM_MEMSET coker_portable_memset
#define COKER_PLATFORM_MEMCMP coker_portable_memcmp
#define COKER_PLATFORM_BCMP coker_portable_bcmp

#if defined(__GNUC__) || defined(__clang__)
COKER_PLATFORM_NORETURN static inline void coker_linux_abort(uint32_t reason) {
    (void)reason;
    __builtin_trap();
}
#define COKER_PLATFORM_ABORT coker_linux_abort
#else
#define COKER_PLATFORM_ABORT coker_portable_abort
#endif

/* Itanium/DWARF unwind ABIs used by ELF rust_eh_personality and _Unwind_Resume.
 * Both private symbols terminate prohibited unwinding and never replace a
 * consumer's functioning unwind runtime. ARM32 EHABI has different function
 * types and needs an explicit custom hook.
 */
#if !defined(__arm__)
#define COKER_PLATFORM_UNWIND_ABI 2
#define COKER_PLATFORM_DEFINE_UNWIND_HOOK \
    COKER_PLATFORM_NORETURN COKER_PLATFORM_PRIVATE int COKER_PLATFORM_CALL \
    coker_platform_unwind_abort(int version, uint32_t actions, uint64_t exception_class, \
                               void *exception, void *context) { \
        (void)version; \
        (void)actions; \
        (void)exception_class; \
        (void)exception; \
        (void)context; \
        coker_platform_abort(COKER_PLATFORM_ABORT_UNWIND); \
    } \
    COKER_PLATFORM_NORETURN COKER_PLATFORM_PRIVATE void COKER_PLATFORM_CALL \
    coker_platform_unwind_resume(void *exception) { \
        (void)exception; \
        coker_platform_abort(COKER_PLATFORM_ABORT_UNWIND); \
    }
#endif

#endif
