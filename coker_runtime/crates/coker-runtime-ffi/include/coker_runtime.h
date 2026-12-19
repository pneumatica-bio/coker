#ifndef COKER_RUNTIME_H
#define COKER_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define COKER_ABI_VERSION UINT32_C(1)

/* Integer codes, never compiler-dependent enum representations. */
#define COKER_OK UINT32_C(0)
#define COKER_INVALID_ARGUMENT UINT32_C(1)
#define COKER_INVALID_ARTIFACT UINT32_C(2)
#define COKER_UNSUPPORTED UINT32_C(3)
#define COKER_STORAGE UINT32_C(4)
#define COKER_WORKSPACE UINT32_C(5)
#define COKER_BUFFER_LENGTH UINT32_C(6)
#define COKER_OVERLAP UINT32_C(7)
#define COKER_QP_OUTCOME UINT32_C(8)
#define COKER_EXECUTION UINT32_C(9)
#define COKER_PANIC UINT32_C(10)
#define COKER_NOT_INITIALIZED UINT32_C(11)
#define COKER_ABI_MISMATCH UINT32_C(12)

#define COKER_QP_SOLVED UINT32_C(0)
#define COKER_QP_ITERATION_LIMIT UINT32_C(1)
#define COKER_QP_PRIMAL_INFEASIBLE UINT32_C(2)
#define COKER_QP_NUMERICAL_FAILURE UINT32_C(3)
#define COKER_QP_INVALID_INPUT UINT32_C(4)
#define COKER_PROFILE_STANDARD UINT32_C(0)
#define COKER_PROFILE_AUTODIFF UINT32_C(1)
#define COKER_FEATURE_HOST_VALIDATION UINT32_C(1)
#define COKER_FEATURE_AUTODIFF_PROFILE UINT32_C(2)
#define COKER_CAPABILITY_ORDINARY UINT32_C(1)
#define COKER_CAPABILITY_INTERNAL_CALLS UINT32_C(2)
#define COKER_CAPABILITY_EMBEDDED_QP_LDL UINT32_C(4)
#define COKER_CAPABILITY_AUTODIFF UINT32_C(8)
#define COKER_CAPABILITY_QP_AUTODIFF UINT32_C(16)

typedef struct CokerStorageRequirements {
    uint32_t struct_size, abi_version;
    size_t bytes, alignment;
} CokerStorageRequirements;

typedef struct CokerRuntimeInfo {
    uint32_t struct_size, abi_version;
    uint32_t features, standard_format_version, autodiff_format_version;
    uint32_t archive_pointer_bits, float_bits, little_endian;
    uint8_t version[32], target[128];
} CokerRuntimeInfo;

typedef struct CokerArtifactInfo {
    uint32_t struct_size, abi_version;
    uint32_t profile, format_version, capabilities, reserved;
    uint8_t format_magic[8];
    size_t artifact_bytes, archive_alignment, workspace_bytes, workspace_alignment;
    size_t input_count, output_count, input_length, output_length, qp_capacity;
    size_t instance_bytes, instance_alignment;
} CokerArtifactInfo;

typedef struct CokerIoInfo {
    uint32_t struct_size, abi_version;
    size_t index, flat_offset, length;
} CokerIoInfo;

typedef struct CokerExecutionReport {
    uint32_t struct_size, abi_version;
    uint32_t qp_status, output_valid;
    int32_t iterations;
    uint32_t reserved;
    float primal_residual, dual_residual;
    size_t qp_count, failed_qps;
} CokerExecutionReport;

typedef struct CokerQpDiagnostic {
    uint32_t struct_size, abi_version;
    uint32_t qp_status, output_valid;
    int32_t iterations;
    uint32_t executable_id;
    size_t layer_index;
    float primal_residual, dual_residual;
    uint32_t certificate_present, certificate_valid;
    double multiplier_l1_norm, stationarity_residual, stationarity_margin;
    double contradiction, contradiction_margin, minimum_inequality_multiplier;
    double nonnegative_margin;
} CokerQpDiagnostic;

/* ABI v1 ownership and safety contract:
 * - Initialize every output struct's struct_size = sizeof(the struct) and
 *   abi_version = COKER_ABI_VERSION. Wrong sizes/versions are rejected without
 *   writing the struct. All pointers designate live allocations of the supplied
 *   extent and required alignment; numeric checks cannot prove pointer validity.
 * - Obtain artifact storage with coker_artifact_storage_requirements; obtain
 *   instance/workspace requirements with coker_artifact_info after admission.
 *   Opaque storage is caller-owned, zero-initialized before first init, fixed in
 *   address, and never inspected/copied/modified by the caller while live.
 *   An init destination must not already be live. Failed init does not create a
 *   handle. Destroy invalidates a live handle and does not free caller memory.
 * - Artifact bytes are immutable, aligned, and alive through artifact destroy.
 *   Destroy all instances before destroying/reinitializing their artifact.
 *   Immutable artifacts may be shared. Each instance has separate storage and
 *   workspace; externally serialize every operation on an instance, including
 *   queries, reset, and destroy. The caller must not mutate a live workspace.
 * - Any region accessed by these calls is disjoint from every other such region
 *   when either is writable (including entire supplied opaque/workspace storage
 *   and output structs). Input and archive bytes may overlap: both are read-only.
 *   Numeric overflow, null, alignment, size, and detectable overlap are rejected
 *   before constructing borrowed views. NULL is allowed only for zero-length
 *   input/output/workspace/byte buffers, never handles or output structs.
 * - coker_artifact_validate checks arbitrary serialized bytes independently on
 *   optional std host builds and may allocate temporarily. It retains no bytes
 *   or handle. The freestanding deployment SDK reports UNSUPPORTED: external
 *   bytes require explicit complete host/compiler validation before loading,
 *   with unchanged contents and alignment between these operations.
 * - coker_artifact_load REQUIRES these exact immutable bytes to have already
 *   passed complete schema/structure/semantic validation (or the matching
 *   compiler's validated generation), including alignment, complete AD layout
 *   and exact QP execution capacity. Loading does NOT validate bytes.
 *   Loading, binding, execution, queries, reset and destroy allocate no heap.
 * - AD-profile primal execution requires an autodiff-enabled runtime; this ABI
 *   does not expose derivative entrypoints. Metadata never exposes Rust layouts.
 * - execute requires exact flat float lengths and a report. It publishes output
 *   only on OK. QP_OUTCOME preserves caller output and provides actual aggregate
 *   outcomes and ordered per-occurrence diagnostics (including certificates).
 *   qp_status is meaningful only when qp_count > 0; a successful ordinary
 *   execution has qp_count=0 and the native no-QP sentinel INVALID_INPUT.
 *   Other execution/admission errors invalidate prior results and diagnostics.
 *   With a valid, disjoint ABI-compatible report, admission errors clear it to
 *   output_valid=0, qp_count=0, qp_status=INVALID_INPUT. An invalid/overlapping
 *   report cannot be written. A diagnostic index >= the last execution's actual
 *   qp_count returns BUFFER_LENGTH; reset clears that count and cold-starts state.
 * - Properly initialized live handles are a precondition; forged/corrupted opaque
 *   bytes are not an untrusted input format. Calls after destroy return
 *   NOT_INITIALIZED while the zeroed/destroyed storage allocation remains live.
 * - Optional std host builds catch Rust unwinding panics and return PANIC.
 *   Freestanding SDKs never allocate and terminate on panic or unexpected Rust
 *   allocation/deallocation through nonreturning coker_platform_abort(reason)
 *   supplied by the selected C platform shim (see coker_platform.h). No unwind
 *   may cross this ABI. Other no_std Rust hosts supply their own final handlers.
 *   No STM32 qualification is implied by host builds or emulation.
 */
uint32_t coker_runtime_info(CokerRuntimeInfo *out);
uint32_t coker_artifact_storage_requirements(CokerStorageRequirements *out);
uint32_t coker_artifact_validate(const uint8_t *bytes, size_t byte_count);
uint32_t coker_artifact_load(void *storage, size_t storage_bytes,
                           const uint8_t *bytes, size_t byte_count);
uint32_t coker_artifact_info(const void *artifact, CokerArtifactInfo *out);
uint32_t coker_artifact_io(const void *artifact, uint32_t output,
                           size_t index, CokerIoInfo *out);
uint32_t coker_artifact_destroy(void *artifact);
uint32_t coker_instance_init(void *storage, size_t storage_bytes,
                            const void *artifact, uint8_t *workspace,
                            size_t workspace_bytes);
uint32_t coker_instance_execute(void *instance, const float *input,
                               size_t input_length, float *output,
                               size_t output_length, CokerExecutionReport *report);
uint32_t coker_instance_diagnostic(const void *instance, size_t index,
                                  CokerQpDiagnostic *out);
uint32_t coker_instance_reset(void *instance);
uint32_t coker_instance_destroy(void *instance);

#ifdef __cplusplus
}
#endif
#endif
