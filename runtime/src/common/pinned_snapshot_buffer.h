#pragma once
// Optional host snapshots must own an admission token and an isolated locked
// mapping. Never mlock allocator heap pages shared with unrelated allocations.
#include "ggml-alloc.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-cuda-workspace.h"
#include "optional_workspace_loans.h"
#include <cstring>
#include <cstdlib>
#include <cerrno>
#include <limits>
#include <memory>
#include <functional>
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif
namespace luce::common {
struct SnapshotMemoryReservation {
    std::shared_ptr<void> lease;
    size_t bytes = 0;
    // Optional physical accounting callback; must not throw. Runs after the
    // mapping is released, before the reservation lease is destroyed.
    std::function<void(bool)> after_unmap;
};
// Parsed identically at startup admission and at backend quota creation.
inline size_t session_snapshot_quota_bytes() {
    const char *value = std::getenv("LUCE_DS41_SESSION_SNAPSHOT_MIB");
    if (!value)
        return 0;
    char *end = nullptr;
    errno = 0;
    const auto mib = std::strtoull(value, &end, 10);
    if (errno || !*value || !end || *end || mib > 16384)
        throw std::invalid_argument("session snapshot quota must be0..16384MiB");
    return size_t(mib) << 20;
}
namespace pinned_snapshot_detail {
struct Allocation {
    void *data = nullptr;
    size_t mapped = 0;
    std::shared_ptr<void> reservation;
    std::function<void(bool)> after_unmap;
    ggml_backend_buffer_type type{};
    ~Allocation() {
#if defined(__linux__)
        bool released=true;
        if (data) {
            munlock(data, mapped);
            released=munmap(data,mapped)==0;
        }
        if(after_unmap)after_unmap(released);
#endif
    }
};
inline ggml_backend_buffer_t allocate(ggml_backend_buffer_type_t buft, size_t bytes) {
#if defined(__linux__)
    auto &reservation = *static_cast<SnapshotMemoryReservation *>(buft->context);
    const long page = sysconf(_SC_PAGESIZE);
    if (!reservation.lease || page <= 0 || bytes == 0 ||
        bytes > std::numeric_limits<size_t>::max() - size_t(page) + 1)
        return nullptr;
    const size_t mapped = ((bytes + size_t(page) - 1) / size_t(page)) * size_t(page);
    if (mapped > reservation.bytes)
        return nullptr;
    std::unique_ptr<Allocation> owner(new (std::nothrow) Allocation);
    if (!owner)
        return nullptr;
    void *data = mmap(nullptr, mapped, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (data == MAP_FAILED)
        return nullptr;
    owner->data = data;
    owner->mapped = mapped;
    if (mlock(data, mapped) != 0)
        return nullptr;
    owner->reservation = reservation.lease;
    owner->after_unmap = reservation.after_unmap;
    owner->type = *ggml_backend_cpu_buffer_type();
    owner->type.context = nullptr;
    owner->type.iface.get_name = [](ggml_backend_buffer_type_t) { return "LOCKED_SNAPSHOT_CPU"; };
    // A saved buffer cannot authorize a second uncharged allocation.
    owner->type.iface.alloc_buffer = [](ggml_backend_buffer_type_t,
                                        size_t) -> ggml_backend_buffer_t { return nullptr; };
    auto buffer = ggml_backend_cpu_buffer_from_ptr(data, bytes);
    if (!buffer)
        return nullptr;
    buffer->context = owner.get();
    buffer->buft = &owner->type;
    buffer->iface.get_base = [](ggml_backend_buffer_t b) {
        return static_cast<Allocation *>(b->context)->data;
    };
    buffer->iface.clear = [](ggml_backend_buffer_t b, uint8_t value) {
        std::memset(static_cast<Allocation *>(b->context)->data, value, b->size);
    };
    buffer->iface.free_buffer = [](ggml_backend_buffer_t b) {
        delete static_cast<Allocation *>(b->context);
    };
    owner.release();
    return buffer;
#else
    (void)buft;
    (void)bytes;
    return nullptr;
#endif
}
} // namespace pinned_snapshot_detail
inline ggml_backend_buffer_t
allocate_pinned_snapshot_context(ggml_context *ctx, SnapshotMemoryReservation reservation) {
    if (!ctx || !reservation.lease || reservation.bytes == 0)
        return nullptr;
    auto type = *ggml_backend_cpu_buffer_type();
    type.context = &reservation;
    type.iface.alloc_buffer = pinned_snapshot_detail::allocate;
    return ggml_backend_alloc_ctx_tensors_from_buft(ctx, &type);
}
// One mandatory physical reservation follows the actual locked mapping.
// Failed allocation leaves the reservation pending; successful unmap retires
// it. A failed unmap does not manufacture physical-free credit.
inline ggml_backend_buffer_t allocate_admitted_pinned_snapshot_context(
        ggml_context *ctx, size_t bytes,
        std::unique_ptr<ggml_cuda_workspace_reservation> ticket) {
    if (!ctx || !bytes || !ticket) return nullptr;
    struct Admission {
        std::unique_ptr<ggml_cuda_workspace_reservation> ticket;
        bool materialized = false;
    };
    auto admission = std::make_shared<Admission>();
    admission->ticket = std::move(ticket);
    auto *buffer = allocate_pinned_snapshot_context(ctx, {admission, bytes,
        [admission](bool released) {
            if (admission->materialized && released)
                admission->ticket->retire_after_physical_free();
        }});
    if (buffer) {
        admission->ticket->mark_materialized_device(false);
        admission->materialized = true;
    }
    return buffer;
}
// Size the declared context before booking; the returned buffer retains the
// loan until after physical munlock/unmap. No allocation on denied admission.
inline ggml_backend_buffer_t
allocate_budgeted_pinned_snapshot_context(ggml_context *ctx, OptionalWorkspaceLoans &loans) {
    if (!ctx)
        return nullptr;
    const size_t bytes =
        ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, ggml_backend_cpu_buffer_type());
    auto reservation = loans.try_borrow(bytes);
    if (!reservation)
        return nullptr;
    return allocate_pinned_snapshot_context(ctx, {std::move(reservation.lease), reservation.bytes});
}
} // namespace luce::common
