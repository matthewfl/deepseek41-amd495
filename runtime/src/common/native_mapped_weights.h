// Single-copy pinned host weights with native HIP/GGML buffer identity.
// Allocation/bootstrap only; no GPU weight mirror and no precision conversion.
#pragma once
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"
#include "linux_memory_pressure.h"
#include <algorithm>
#include <hip/hip_runtime.h>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>
namespace luce::common {
struct NativeMappedWeightPolicy {
  size_t max_payload_bytes = 8ull << 30;
  uint64_t future_workspace_bytes = 16ull << 30,
           host_reserve_bytes = 8ull << 30;
};
struct NativeMappedContext {
  ggml_backend_buffer_t buffer = nullptr;
  void *host = nullptr, *device = nullptr;
  size_t payload_bytes = 0, metadata_bytes = 0, tensors = 0;
};
namespace native_mapped_detail {
struct Owner {
  void *host = nullptr;
  size_t bytes = 0, metadata_bytes = 0;
  int device = 0;
  bool locked = false;
};
inline void release(void *p) noexcept {
  auto *owner = static_cast<Owner *>(p);
  const size_t metadata = owner->metadata_bytes;
  int previous = 0;
  (void)hipGetDevice(&previous);
  (void)hipSetDevice(owner->device);
  if (owner->locked)
    (void)munlock(owner->host, owner->bytes);
  if (owner->host)
    (void)hipHostFree(owner->host);
  (void)hipSetDevice(previous);
  owner->~Owner();
  (void)munlock(p, metadata);
  (void)munmap(p, metadata);
}
inline size_t align(size_t n, size_t a) {
  if (!a || n > SIZE_MAX - (a - 1))
    throw std::overflow_error("mapped weight alignment overflow");
  return (n + a - 1) / a * a;
}
} // namespace native_mapped_detail
// The policy reserves FUTURE workspace/host guard in addition to actual weight
// bytes. It does not subtract an extra future MTP reserve: this allocation IS
// that previously unmaterialized draft. Caller updates its ledger after
// success.
inline NativeMappedContext
allocate_native_mapped_weights(ggml_context *ctx, ggml_backend_t backend,
                               const NativeMappedWeightPolicy &policy,
                               std::string &error) {
  NativeMappedContext result;
  auto fail = [&](const std::string &why) {
    error = why;
    return NativeMappedContext{};
  };
  if (!ctx || !backend || !ggml_backend_is_cuda(backend))
    return fail("mapped draft requires native HIP backend");
  int device = 0;
  if (hipGetDevice(&device) != hipSuccess)
    return fail("mapped draft device lookup failed");
  auto buft = ggml_backend_get_default_buffer_type(backend);
  if (buft != ggml_backend_cuda_buffer_type(device))
    return fail("mapped draft does not support split/meta device buffers");
  std::vector<std::pair<ggml_tensor *, size_t>> tensors;
  size_t total = 0;
  try {
    for (auto *t = ggml_get_first_tensor(ctx); t;
         t = ggml_get_next_tensor(ctx, t)) {
      if (t->buffer || t->data || t->view_src)
        return fail("mapped draft needs fresh non-view weight leaves");
      total = native_mapped_detail::align(
          total, ggml_backend_buft_get_alignment(buft));
      const size_t bytes = ggml_backend_buft_get_alloc_size(buft, t);
      if (!bytes || bytes > SIZE_MAX - total)
        return fail("mapped draft size overflow");
      tensors.push_back({t, total});
      total += bytes;
    }
    const long queried_page = sysconf(_SC_PAGESIZE);
    if (queried_page <= 0)
      return fail("mapped draft page size unavailable");
    const size_t page = size_t(queried_page);
    total = native_mapped_detail::align(total, page);
    if (!total || total > policy.max_payload_bytes)
      return fail("mapped draft exceeds admitted payload cap");
    uint64_t required = total;
    for (uint64_t reserve : {uint64_t(page), policy.future_workspace_bytes,
                             policy.host_reserve_bytes}) {
      if (reserve > UINT64_MAX - required)
        return fail("mapped draft reserve overflow");
      required += reserve;
    }
    const auto sample = LinuxPressureProbe{}.sample();
    const uint64_t available =
        std::min(sample.available, sample.cgroup_headroom);
    if (available < required)
      return fail(
          "mapped draft physical/cgroup admission failed before allocation: available=" +
          std::to_string(available) + " required=" + std::to_string(required) +
          " deficit=" + std::to_string(required - available) +
          " payload=" + std::to_string(total) + " owner=" + std::to_string(page) +
          " future_workspace=" + std::to_string(policy.future_workspace_bytes) +
          " host_guard=" + std::to_string(policy.host_reserve_bytes) +
          " mem_available=" + std::to_string(sample.available) +
          " cgroup_headroom=" + std::to_string(sample.cgroup_headroom));
    void *metadata = mmap(nullptr, page, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (metadata == MAP_FAILED)
      return fail("mapped draft owner mmap failed");
    if (mlock(metadata, page)) {
      munmap(metadata, page);
      return fail("mapped draft owner mlock failed");
    }
    auto *owner = new (metadata) native_mapped_detail::Owner;
    owner->metadata_bytes = page;
    owner->device = device;
    owner->bytes = total;
    std::unique_ptr<native_mapped_detail::Owner, void (*)(void *)> guard(
        owner, native_mapped_detail::release);
    if (hipHostMalloc(&owner->host, total,
                      hipHostMallocMapped | hipHostMallocNonCoherent) !=
        hipSuccess) {
      guard.reset();
      return fail("mapped draft HIP pinned allocation failed");
    }
    if (mlock(owner->host, total)) {
      guard.reset();
      return fail("mapped draft payload mlock failed");
    }
    owner->locked = true;
    void *device_ptr = nullptr;
    if (hipHostGetDevicePointer(&device_ptr, owner->host, 0) != hipSuccess) {
      guard.reset();
      return fail("mapped draft GPU mapping failed");
    }
    result.buffer = ggml_backend_cuda_buffer_from_device_ptr(
        device, device_ptr, total, owner, native_mapped_detail::release);
    if (!result.buffer) {
      guard.reset();
      return fail("mapped draft native wrapper failed");
    }
    (void)guard.release(); // native buffer now owns the only payload owner
    result.host = owner->host;
    result.device = device_ptr;
    result.payload_bytes = total;
    result.metadata_bytes = page;
    result.tensors = tensors.size();
    ggml_backend_buffer_set_usage(result.buffer,
                                  GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (auto &entry : tensors)
      if (ggml_backend_tensor_alloc(result.buffer, entry.first,
                                    static_cast<char *>(device_ptr) +
                                        entry.second) != GGML_STATUS_SUCCESS) {
        (void)hipDeviceSynchronize();
        for (auto &reset : tensors) {
          reset.first->buffer = nullptr;
          reset.first->data = nullptr;
        }
        ggml_backend_buffer_free(result.buffer);
        return fail("mapped draft tensor binding failed");
      }
    if (hipDeviceSynchronize() != hipSuccess)
      throw std::runtime_error(
          "mapped draft initial padding completion failed");
    return result;
  } catch (const std::exception &e) {
    if (result.buffer) {
      (void)hipDeviceSynchronize();
      for (auto &entry : tensors) {
        entry.first->buffer = nullptr;
        entry.first->data = nullptr;
      }
      ggml_backend_buffer_free(result.buffer);
    }
    return fail(e.what());
  }
}
} // namespace luce::common
