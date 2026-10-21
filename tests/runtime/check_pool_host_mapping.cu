#include "common.cuh"
#include "pool-allocation.h"
#include "workspace-provider.h"
#include "common/mandatory_workspace_cuda_provider.h"
#include <cassert>
#include <iostream>
#include <sys/mman.h>

using namespace luce::common;

static __global__ void fill(float *data, size_t count, int bias) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) data[i] = float(i % 251 + bias);
}

int main() {
    setenv("LUCE_HIP_NO_AUTO_UMA", "1", 1);
    constexpr size_t MiB = 1u << 20, bytes = 64 * MiB, count = bytes / sizeof(float);
    assert(hipSetDevice(0) == hipSuccess);
    auto pool = PinnedOwnerPool::create();
    auto bank = MandatoryWorkspaceBank::create_pinned(pool, 80 * MiB);
    auto provider = pinned_shared_owner<MandatoryWorkspaceCudaProvider>(pool, bank, MiB, pool);
    ggml_cuda_workspace_binding binding;
    assert(binding.set(provider));
    auto ticket = binding.reserve(bytes, ggml_cuda_workspace_kind::PoolPhysical);
    assert(ticket && ticket->allows_locked_host_mapping());
    ggml_cuda_pool_physical_record record{std::move(ticket), false};
    void *pointer = nullptr;
    bool mapped = false;
    int native_calls = 0, mapped_calls = 0;
    const auto status = ggml_cuda_pool_allocate_physical(true, mapped,
        [&] { ++native_calls; return hipErrorOutOfMemory; },
        [&] {
            ++mapped_calls;
            assert(hipHostMalloc(&pointer, bytes, hipHostMallocNonCoherent) == hipSuccess);
            void *device = nullptr;
            assert(hipHostGetDevicePointer(&device, pointer, 0) == hipSuccess && device == pointer);
            assert(mlock(pointer, bytes) == 0);
            return true;
        });
    assert(status == hipSuccess && mapped && native_calls == 1 && mapped_calls == 1);
    record.materialized(mapped);
    assert(bank->snapshot().physical == bytes);
    assert(!binding.clear_if(provider));

    auto *values = static_cast<float *>(pointer);
    fill<<<(count + 255) / 256, 256>>>(values, count, 1);
    assert(hipDeviceSynchronize() == hipSuccess);
    for (size_t i = 0; i < count; ++i) assert(values[i] == float(i % 251 + 1));

    // Capture only after allocation/prewarm. Logical cache retirement must not
    // free the physical owner while an executable retains its scratch address.
    auto cached = std::move(record);
    assert(cached.locked_host && bank->snapshot().physical == bytes);
    hipStream_t stream;
    hipGraph_t graph;
    hipGraphExec_t executable;
    assert(hipStreamCreate(&stream) == hipSuccess);
    assert(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) == hipSuccess);
    fill<<<(count + 255) / 256, 256, 0, stream>>>(values, count, 3);
    assert(hipStreamEndCapture(stream, &graph) == hipSuccess);
    assert(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0) == hipSuccess);
    assert(hipGraphLaunch(executable, stream) == hipSuccess);
    assert(hipStreamSynchronize(stream) == hipSuccess);
    for (size_t i = 0; i < count; ++i) assert(values[i] == float(i % 251 + 3));
    assert(hipGraphExecDestroy(executable) == hipSuccess);
    assert(hipGraphDestroy(graph) == hipSuccess);
    assert(hipStreamDestroy(stream) == hipSuccess);

    // A failed physical free cannot manufacture reusable ticket credit.
    assert(cached.release([] { return hipErrorInvalidValue; },
                          [] { return hipErrorOutOfMemory; }) == hipErrorOutOfMemory);
    assert(bank->snapshot().physical == bytes);
    int wrong_free = 0, correct_free = 0;
    assert(cached.release([&] { ++wrong_free; return hipErrorInvalidValue; }, [&] {
        ++correct_free;
        assert(munlock(pointer, bytes) == 0);
        return hipHostFree(pointer);
    }) == hipSuccess);
    assert(wrong_free == 0 && correct_free == 1 && bank->snapshot().physical == 0);
    cached.ticket.reset();
    assert(binding.clear_if(provider));

    // No admission and non-OOM failures must never invoke mapped allocation.
    bool denied_mapping = true;
    assert(ggml_cuda_pool_allocate_physical(false, denied_mapping,
        [] { return hipErrorOutOfMemory; }, [&] { ++mapped_calls; return true; }) == hipErrorOutOfMemory);
    assert(!denied_mapping && mapped_calls == 1);
    assert(ggml_cuda_pool_allocate_physical(true, denied_mapping,
        [] { return hipErrorInvalidValue; }, [&] { ++mapped_calls; return true; }) == hipErrorInvalidValue);
    assert(!denied_mapping && mapped_calls == 1);
    assert(ggml_cuda_pool_allocate_physical(true, denied_mapping,
        [] { return hipSuccess; }, [&] { ++mapped_calls; return true; }) == hipSuccess);
    assert(!denied_mapping && mapped_calls == 1);
    // Failed mapped allocation never marks physical/device bytes and the
    // unused reservation is still released normally by its tracked owner.
    assert(binding.set(provider));
    ggml_cuda_pool_physical_record failed{
        binding.reserve(bytes, ggml_cuda_workspace_kind::PoolPhysical), false};
    assert(failed.ticket && bank->snapshot().physical == 0);
    bool failed_mapping = true;
    assert(ggml_cuda_pool_allocate_physical(true, failed_mapping,
        [] { return hipErrorOutOfMemory; }, [] { return false; }) == hipErrorOutOfMemory);
    assert(!failed_mapping && bank->snapshot().physical == 0);
    failed.ticket.reset();
    assert(bank->snapshot().used == MiB && binding.clear_if(provider));
    provider->context_destroyed();
    assert(bank->snapshot().used == 0 && !bank->snapshot().poisoned);
    std::cout << "PASS admitted native-OOM pool placement, real64MiB pinned GPU capture/replay, cached free-kind/refund, unauthorized/nonOOM rejection\n";
}
