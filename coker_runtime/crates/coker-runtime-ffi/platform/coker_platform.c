/* Intentional SDK source template. Compile separately from the Rust core with
 * the flags in coker_platform.h, then archive/link the resulting object with it.
 * These are real LLVM-required C memory symbols, not libc forwarding wrappers.
 * Platform-specific instructions, calling conventions and custom hooks belong
 * in the selected header; the Rust runtime algorithms have no OS dispatch.
 */
#include "coker_platform.h"

void *COKER_PLATFORM_CALL memcpy(void *destination, const void *source, size_t count) {
    return COKER_PLATFORM_MEMCPY(destination, source, count);
}

void *COKER_PLATFORM_CALL memmove(void *destination, const void *source, size_t count) {
    return COKER_PLATFORM_MEMMOVE(destination, source, count);
}

void *COKER_PLATFORM_CALL memset(void *destination, int value, size_t count) {
    return COKER_PLATFORM_MEMSET(destination, value, count);
}

int COKER_PLATFORM_CALL memcmp(const void *left, const void *right, size_t count) {
    return COKER_PLATFORM_MEMCMP(left, right, count);
}

int COKER_PLATFORM_CALL bcmp(const void *left, const void *right, size_t count) {
    return COKER_PLATFORM_BCMP(left, right, count);
}

size_t COKER_PLATFORM_CALL strlen(const char *text) {
    return COKER_PLATFORM_STRLEN(text);
}

COKER_PLATFORM_NORETURN void COKER_PLATFORM_CALL coker_platform_abort(uint32_t reason) {
    COKER_PLATFORM_ABORT(reason);
}

#ifdef COKER_PLATFORM_DEFINE_UNWIND_HOOK
COKER_PLATFORM_DEFINE_UNWIND_HOOK
#endif

/* Only selected headers with evidenced compiler ABI requirements define this.
 * Never publish a replacement for a system-wide C++ exception personality.
 */
#ifdef COKER_PLATFORM_DEFINE_COMPILER_HOOKS
COKER_PLATFORM_DEFINE_COMPILER_HOOKS
#endif
