#ifndef COKER_PLATFORM_PORTABLE_H
#define COKER_PLATFORM_PORTABLE_H

#include <stddef.h>
#include <stdint.h>

#ifndef COKER_PLATFORM_NORETURN
#if defined(_MSC_VER)
#define COKER_PLATFORM_NORETURN __declspec(noreturn)
#elif defined(__cplusplus)
#define COKER_PLATFORM_NORETURN [[noreturn]]
#else
#define COKER_PLATFORM_NORETURN _Noreturn
#endif
#endif

/* Volatile byte accesses are intentional: compilers must not recognize these
 * loops as memory builtins and lower the builtin implementation into itself.
 * They also keep the template independent of alignment and vector ISA support.
 * No pointer is dereferenced or advanced for zero length. As with C memcpy,
 * memcpy requires disjoint ranges; memmove supports either overlap direction.
 */
static inline void *coker_portable_memcpy(void *destination, const void *source,
                                         size_t count) {
    volatile unsigned char *out = (volatile unsigned char *)destination;
    const volatile unsigned char *in = (const volatile unsigned char *)source;
    size_t index;
    for (index = 0; index < count; ++index) {
        out[index] = in[index];
    }
    return destination;
}

static inline void *coker_portable_memmove(void *destination, const void *source,
                                          size_t count) {
    volatile unsigned char *out = (volatile unsigned char *)destination;
    const volatile unsigned char *in = (const volatile unsigned char *)source;
    if ((uintptr_t)destination <= (uintptr_t)source) {
        size_t index;
        for (index = 0; index < count; ++index) {
            out[index] = in[index];
        }
    } else {
        while (count != 0) {
            --count;
            out[count] = in[count];
        }
    }
    return destination;
}

static inline void *coker_portable_memset(void *destination, int value,
                                         size_t count) {
    volatile unsigned char *out = (volatile unsigned char *)destination;
    size_t index;
    for (index = 0; index < count; ++index) {
        out[index] = (unsigned char)value;
    }
    return destination;
}

static inline int coker_portable_memcmp(const void *left, const void *right,
                                        size_t count) {
    const volatile unsigned char *a = (const volatile unsigned char *)left;
    const volatile unsigned char *b = (const volatile unsigned char *)right;
    size_t index;
    for (index = 0; index < count; ++index) {
        unsigned char first = a[index];
        unsigned char second = b[index];
        if (first != second) {
            return first < second ? -1 : 1;
        }
    }
    return 0;
}

static inline int coker_portable_bcmp(const void *left, const void *right,
                                      size_t count) {
    return coker_portable_memcmp(left, right, count) != 0;
}

/* LLVM-linked alloc objects can reference strlen even when the deployment API
 * never allocates. Read actual bytes; volatile prevents builtin self-lowering.
 * As with C strlen, the caller supplies a live NUL-terminated byte string.
 */
static inline size_t coker_portable_strlen(const char *text) {
    const volatile unsigned char *bytes = (const volatile unsigned char *)text;
    size_t length = 0;
    while (bytes[length] != 0) {
        ++length;
    }
    return length;
}

/* A generic machine has no universally available trap instruction. A volatile
 * permanent halt is real nonreturning fatal handling, not a success/no-op
 * fallback. A platform header can replace this with a trap, watchdog/reset,
 * or application fatal handler, but may never return or unwind into Rust.
 */
COKER_PLATFORM_NORETURN static inline void coker_portable_abort(uint32_t reason) {
    volatile uint32_t fatal_reason = reason;
    for (;;) {
        (void)fatal_reason;
    }
}

#endif
