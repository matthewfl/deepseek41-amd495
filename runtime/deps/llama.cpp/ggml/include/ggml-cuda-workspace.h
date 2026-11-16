#pragma once
#include "ggml-backend.h"
#ifdef __cplusplus
#include <memory>
#include <memory_resource>
#include <cstddef>
#include <new>
#include <stdexcept>
#include <utility>
// Additive C++ integration seam; deliberately not included by common.cuh.
// Tickets represent preallocation admission, not a logical tensor arena lease.
// The provider must retain its bank/root prepaid lease in every reservation.
enum class ggml_cuda_workspace_kind { PoolPhysical, GraphBuffer, HostPhysical, HostGraphBuffer };
// Overflow-safe placement decision, independent of model size/configuration.
inline bool ggml_cuda_admitted_graph_needs_mapping(size_t bytes,size_t native_free) {
    constexpr size_t runway=size_t(512)<<20;
    return native_free<runway || bytes>native_free-runway;
}
class ggml_cuda_workspace_reservation {
    struct alignas(std::max_align_t) Header {
        std::shared_ptr<void> owner;
        std::pmr::memory_resource* resource;
        size_t bytes;
    };
public:
    static void*operator new(size_t bytes,std::shared_ptr<void>owner,std::pmr::memory_resource*resource){
        if(bytes>size_t(-1)-sizeof(Header))throw std::bad_alloc();
        const size_t total=bytes+sizeof(Header);
        void*raw=resource?resource->allocate(total,alignof(Header)) : ::operator new(total);
        new(raw)Header{std::move(owner),resource,total};return static_cast<Header*>(raw)+1;
    }
    static void*operator new(size_t bytes){return operator new(bytes,{},nullptr);}
    static void operator delete(void*p)noexcept {
        if(!p)return;
        auto*h=static_cast<Header*>(p)-1;
        auto owner=std::move(h->owner);auto*r=h->resource;auto bytes=h->bytes;
        h->~Header();if(r)r->deallocate(h,bytes,alignof(Header));else ::operator delete(h);
    }
    static void operator delete(void*p,std::shared_ptr<void>,std::pmr::memory_resource*)noexcept{operator delete(p);}
    virtual ~ggml_cuda_workspace_reservation() = default;
    // Only a provider that already reserved host physical capacity may permit
    // GraphBuffer or PoolPhysical placement outside the native integrated-GPU heap.
    virtual bool allows_locked_host_mapping() const noexcept { return false; }
    virtual void mark_materialized() noexcept = 0;
    // Attribution only: managed/hostmapped allocations must not be subtracted
    // from device-free telemetry as if they were proven device-heap bytes.
    virtual void mark_materialized_device(bool device_charged) noexcept { (void)device_charged;mark_materialized(); }
    // Called only after the owning driver allocation has actually freed/unmapped.
    virtual void retire_after_physical_free() noexcept = 0;
};
class ggml_cuda_workspace_provider {
public:
    virtual ~ggml_cuda_workspace_provider() = default;
    virtual std::shared_ptr<void> metadata_owner()const{return {};}
    virtual std::pmr::memory_resource*metadata_resource()const{return nullptr;}
    // Separately admitted fixed payload, never general control PMR storage.
    virtual std::pmr::memory_resource *eager_replay_signature_resource() const { return nullptr; }
    // Optional subdivision of an ALREADY reserved opaque runtime allowance.
    // Not a physical-memory measurement or a new bank charge. One live permit
    // owns the conservative GraphExec allowance through executable destruction.
    virtual std::shared_ptr<const void> acquire_eager_replay_opaque(size_t) { return {}; }
    virtual bool eager_replay_opaque_live() const { return false; }
    // nullptr or bad_alloc means admission failure BEFORE driver allocation.
    virtual std::unique_ptr<ggml_cuda_workspace_reservation> reserve(
        size_t bytes, ggml_cuda_workspace_kind kind) = 0;
};
// Pool sizing is defined only for the qualified local eager gfx1151 legacy
// pool profile. Unknown operators/branches make complete=false; partial totals
// MUST NOT be consumed as an execution allowance. No payload is read.
struct ggml_cuda_graph_pool_estimate {
    bool complete = false;
    size_t transient_charge = 0;
    size_t retained_charge = 0;
    size_t total_charge = 0;
    size_t largest_request = 0;
    size_t unsupported_nodes = 0;
    int first_unsupported_node = -1;
    const char *reason = nullptr;
};
GGML_BACKEND_API bool ggml_backend_cuda_size_graph_pool(
    ggml_backend_buffer_type_t, ggml_cgraph *, ggml_cuda_graph_pool_estimate *);
// Owner-thread preparation before ANY prefix submission. Returns false unless
// stream0 is complete, outside capture/concurrent execution. Only the previous
// graph's activation memo owners retire; arbitrary pool owners are untouched.
GGML_BACKEND_API bool ggml_backend_cuda_retire_completed_graph_memos(ggml_backend_t);
// Owner-thread, read-only preflight for consecutive asynchronous graph views.
// Proves both the backend stream/profile and fixed admitted arena backing path;
// does not allocate, execute, publish, or authorize HIP capture.
GGML_BACKEND_API bool ggml_backend_cuda_preflight_eager_arena(
    ggml_backend_t, ggml_cgraph *, ggml_cuda_graph_pool_estimate *);
// Internal production-plan capability, not a user-selected memory knob.
// The owner is the already-bound bank provider; its startup plan must include
// every backend ceiling plus graph/persistent/platform owners. Physical allocations
// still obtain ordinary PoolPhysical tickets; this does not double-reserve.
class ggml_cuda_eager_pool_budget {
    std::shared_ptr<ggml_cuda_workspace_provider> provider_;
    size_t bytes_;

  public:
    ggml_cuda_eager_pool_budget(std::shared_ptr<ggml_cuda_workspace_provider> provider,
                                size_t bytes)
        : provider_(std::move(provider)), bytes_(bytes) {
        if (!provider_ || !bytes_ || bytes_ % 4096)
            throw std::invalid_argument("eager pool budget");
    }
    const std::shared_ptr<ggml_cuda_workspace_provider> &provider() const { return provider_; }
    size_t bytes() const { return bytes_; }
};
struct ggml_cuda_eager_pool_stats {
    size_t limit, physical_charge, active_charge, peak_charge, evicted_charge, oversized_skipped;
};
// Owner-idle transition only. Supported: integrated gfx1151, legacy pool,
// stream0, no HIP graph support/capture. Every allocation checks actual stream
// capture status and provider identity; an eager TLS override is unnecessary.
// nullptr disables.
GGML_BACKEND_API bool
ggml_backend_cuda_set_eager_pool_budget(ggml_backend_t backend,
                                        std::shared_ptr<ggml_cuda_eager_pool_budget> budget);
// Request guard shared by the host implementation and model-free CPU tests.
// An arena graph scope remains an owner even between its allocations.
inline bool ggml_cuda_eager_pool_resize_allowed(size_t installed,size_t expected,
        size_t requested,size_t active,bool graph_scope) noexcept {
    return installed && installed==expected && requested && requested%4096==0 &&
        !active && !graph_scope;
}
// Funded owner-idle handoff, not an admission decision. The caller must hold
// exclusive backend ownership, retire graph/memo borrowers, and admit the new
// complete cap in the existing provider's bank BEFORE invoking this function.
// Keeps provider identity, fences and frees old physical backing/replay before
// installing the new cap. Never allocates replacement backing eagerly. Stale
// expected limits, live allocations/scopes/capture and unsupported profiles
// reject without changing policy or physical accounting. Allocation failure
// while preparing the replacement policy also leaves the old policy installed.
GGML_BACKEND_API bool ggml_backend_cuda_resize_eager_pool_budget(
    ggml_backend_t backend,size_t expected_limit,size_t requested_limit);
// Snapshot on the same execution owner thread, not a concurrent metrics API.
GGML_BACKEND_API bool ggml_backend_cuda_get_eager_pool_stats(ggml_backend_t backend,
                                                             ggml_cuda_eager_pool_stats *stats);
GGML_BACKEND_API std::unique_ptr<ggml_cuda_workspace_reservation>
ggml_backend_cuda_reserve_workspace(ggml_backend_t backend, size_t bytes,
                                    ggml_cuda_workspace_kind kind);
// Device-wide binding, including every context's pool on that device. Install
// after separately admitted model weights but BEFORE KV/workspace allocation.
// Replacement/detach requires all scoped tickets and pooled capacities gone.
// External-owner wrappers (baseline/hot/MTP) remain their original owner's charge.
GGML_BACKEND_API bool ggml_backend_cuda_set_workspace_provider(
    ggml_backend_t backend, std::shared_ptr<ggml_cuda_workspace_provider> provider);
GGML_BACKEND_API bool ggml_backend_cuda_clear_workspace_provider(
    int device, const std::shared_ptr<ggml_cuda_workspace_provider>& expected);
#endif
