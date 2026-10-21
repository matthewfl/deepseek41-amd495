#pragma once
#include "ggml-cuda-workspace.h"

// Native allocation remains the normal pool path. Only an explicitly admitted
// workspace owner may turn a native OOM into a locked same-address host mapping.
// Allocation callbacks also let small fixtures inject OOM without filling VRAM.
template<class NativeAllocate, class LockedAllocate>
cudaError_t ggml_cuda_pool_allocate_physical(
        bool admitted_mapping, bool &locked_host,
        NativeAllocate native_allocate, LockedAllocate locked_allocate) {
    locked_host = false;
    const cudaError_t status = native_allocate();
#if defined(GGML_USE_HIP)
    const bool out_of_memory = status == hipErrorOutOfMemory;
#else
    const bool out_of_memory = status == cudaErrorMemoryAllocation;
#endif
    if (!out_of_memory || !admitted_mapping)
        return status;
    (void)cudaGetLastError();
    if (!locked_allocate())
        return status;
    locked_host = true;
    return cudaSuccess;
}

// Owned by the pool until physical release, including while on its free list.
struct ggml_cuda_pool_physical_record {
    std::unique_ptr<ggml_cuda_workspace_reservation> ticket;
    bool locked_host = false;

    void materialized(bool host_mapping) {
        locked_host = host_mapping;
        ticket->mark_materialized_device(!locked_host);
    }
    template<class NativeFree, class LockedFree>
    cudaError_t release(NativeFree native_free, LockedFree locked_free) {
        const auto status = locked_host ? locked_free() : native_free();
        if (status == cudaSuccess)
            ticket->retire_after_physical_free();
        return status;
    }
};
