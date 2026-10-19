#ifndef DS41_STORE_FFI_H
#define DS41_STORE_FFI_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
#define DS41_NOEXCEPT noexcept
extern "C" {
#else
#define DS41_NOEXCEPT
#endif
/* ABI 1: opaque owned handles. Close/release exactly once. Tensor views borrow
 * strings/payload from their handle; retain an expert separately for each
 * independent consumer. No exception crosses this boundary. Failure is NULL/0
 * with thread-local ds41_store_error(); a later operation replaces that error.
 * pending_ready/publish/cancel return 1=false/not-ready, 2=true/ready, 0=error.
 * Tensor view SHA256 covers a standalone slice, or the ENTIRE expert for a
 * part.
 */
typedef struct Ds41TensorView {
  const void *data;
  size_t bytes, total_bytes, offset;
  const char *name, *dtype, *shape, *source_identity, *sha256;
} Ds41TensorView;
uint32_t ds41_store_abi_version(void) DS41_NOEXCEPT;
const char *ds41_store_error(void) DS41_NOEXCEPT;
void *ds41_store_open(const char *catalog) DS41_NOEXCEPT;
void ds41_store_close(void *store) DS41_NOEXCEPT;
void *ds41_tensor_read(void *store, const char *name, size_t offset,
                       size_t bytes) DS41_NOEXCEPT;
/* Gathered rows use U8 [count,row_bytes] metadata and own their output. */
void *ds41_tensor_rows_read(void *store, const char *name, size_t row_bytes,
                            const uint64_t *rows, size_t count,
                            size_t workers) DS41_NOEXCEPT;
void ds41_tensor_release(void *slice) DS41_NOEXCEPT;
int ds41_tensor_get_view(void *slice, Ds41TensorView *view) DS41_NOEXCEPT;
void *ds41_cache_open(void *store, size_t budget, size_t workers) DS41_NOEXCEPT;
void ds41_cache_close(void *cache) DS41_NOEXCEPT;
void *ds41_cache_request(void *cache, int family, int layer,
                         int expert) DS41_NOEXCEPT;
void ds41_pending_release(void *pending) DS41_NOEXCEPT;
int ds41_pending_ready(void *pending) DS41_NOEXCEPT;
void *ds41_pending_result(void *pending) DS41_NOEXCEPT;
void *ds41_expert_retain(void *lease) DS41_NOEXCEPT;
void ds41_expert_release(void *lease) DS41_NOEXCEPT;
int ds41_expert_part(void *lease, int projection, int kind,
                     Ds41TensorView *view) DS41_NOEXCEPT;
int ds41_cache_budget(void *cache, size_t bytes) DS41_NOEXCEPT;
int ds41_cache_publish(void *cache, const int *triples,
                       size_t count) DS41_NOEXCEPT;
void *ds41_cache_snapshot(void *cache, const int *triples,
                          size_t count) DS41_NOEXCEPT;
void ds41_snapshot_release(void *snapshot) DS41_NOEXCEPT;
void *ds41_snapshot_expert(void *snapshot, int family, int layer,
                           int expert) DS41_NOEXCEPT;
int ds41_snapshot_epoch(void *snapshot, uint64_t *out) DS41_NOEXCEPT;
int ds41_cache_cancel(void *cache, int family, int layer,
                      int expert) DS41_NOEXCEPT;
const char *ds41_cache_stats(void *cache) DS41_NOEXCEPT;
#ifdef __cplusplus
}
#endif
#undef DS41_NOEXCEPT
#endif
