#ifndef COKER_PLATFORM_GENERIC_H
#define COKER_PLATFORM_GENERIC_H

#include "coker_platform_portable.h"

#define COKER_PLATFORM_MEMCPY coker_portable_memcpy
#define COKER_PLATFORM_MEMMOVE coker_portable_memmove
#define COKER_PLATFORM_MEMSET coker_portable_memset
#define COKER_PLATFORM_MEMCMP coker_portable_memcmp
#define COKER_PLATFORM_BCMP coker_portable_bcmp
#define COKER_PLATFORM_ABORT coker_portable_abort

/* Generic targets do not share one unwind ABI. If the target's panic-abort
 * archive still needs a personality, a custom platform header must explicitly
 * define COKER_PLATFORM_UNWIND_ABI and COKER_PLATFORM_DEFINE_UNWIND_HOOK with its
 * actual function type. Never assume a host SEH or Itanium ABI for a new MCU.
 */

#endif
