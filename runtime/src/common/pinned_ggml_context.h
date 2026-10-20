#pragma once
#include "ggml-context-owner.h"
#include "ggml-backend.h"
#include "pinned_owner_pool.h"
#include <cstddef>
#include <memory>
#include <new>
namespace luce::common {
struct PinnedGgmlEnvironment {
    ggml_backend_t backend;
    std::shared_ptr<PinnedOwnerPool> pool;
};
inline thread_local PinnedGgmlEnvironment *pinned_ggml_environment = nullptr;
class ScopedPinnedGgmlEnvironment {
    PinnedGgmlEnvironment environment_;
    PinnedGgmlEnvironment *previous_;

  public:
    ScopedPinnedGgmlEnvironment(ggml_backend_t backend, std::shared_ptr<PinnedOwnerPool> pool)
        : environment_{backend, std::move(pool)}, previous_(pinned_ggml_environment) {
        if (!environment_.backend || !environment_.pool)
            throw std::invalid_argument("native GGML environment");
        pinned_ggml_environment = &environment_;
    }
    ScopedPinnedGgmlEnvironment(const ScopedPinnedGgmlEnvironment &) = delete;
    ~ScopedPinnedGgmlEnvironment() { pinned_ggml_environment = previous_; }
};
namespace detail {
struct alignas(std::max_align_t) PinnedContextHeader {
    std::shared_ptr<PinnedOwnerPool> pool;
    std::shared_ptr<void> metadata_owner;
    size_t bytes;
};
inline void release_pinned_context(void *control, void *) {
    auto *header = static_cast<PinnedContextHeader *>(control) - 1;
    auto pool = std::move(header->pool);
    const auto bytes = header->bytes;
    header->~PinnedContextHeader();
    pool->resource()->deallocate(header, bytes, alignof(PinnedContextHeader));
}
} // namespace detail
// Metadata payload must already have its own pinned/admitted owner. Only the
// opaque context control object is carved from the existing metadata pool.
inline ggml_context *pinned_ggml_init(ggml_init_params params,
                                      std::shared_ptr<PinnedOwnerPool> pool,
                                      std::shared_ptr<void> metadata_owner) {
    if (!pool || !metadata_owner || !params.mem_buffer || !params.mem_size ||
        ggml_context_control_alignment() > alignof(detail::PinnedContextHeader))
        throw std::invalid_argument(
            "pinned context requires external metadata and admitted control pool");
    const size_t control_bytes = ggml_context_control_size();
    if (control_bytes > size_t(-1) - sizeof(detail::PinnedContextHeader))
        throw std::bad_alloc();
    const size_t bytes = sizeof(detail::PinnedContextHeader) + control_bytes;
    auto *header = static_cast<detail::PinnedContextHeader *>(
        pool->resource()->allocate(bytes, alignof(detail::PinnedContextHeader)));
    new (header) detail::PinnedContextHeader{pool, std::move(metadata_owner), bytes};
    void *control = header + 1;
    bool taken = false;
    auto *context = ggml_init_with_control(params, control, control_bytes,
                                           detail::release_pinned_context, nullptr, &taken);
    if (!context && !taken)
        detail::release_pinned_context(control, nullptr);
    return context;
}
} // namespace luce::common
