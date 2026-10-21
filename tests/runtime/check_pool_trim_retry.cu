#include "common.cuh"
#include "workspace-provider.h"
#include "ggml-backend-impl.h"
#include "common/mandatory_workspace_cuda_provider.h"
#include <cassert>
#include <iostream>

using namespace luce::common;

static __global__ void fill(float *data, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) data[i] = float(i % 251);
}

int main() {
    setenv("LUCE_HIP_NO_AUTO_UMA", "1", 1);
    constexpr size_t MiB = 1u << 20;
    auto backend = ggml_backend_cuda_init(0);
    assert(backend);
    auto metadata = PinnedOwnerPool::create();
    auto bank = MandatoryWorkspaceBank::create_pinned(metadata, 128 * MiB);
    auto provider = pinned_shared_owner<MandatoryWorkspaceCudaProvider>(metadata, bank, MiB, metadata);
    assert(ggml_backend_cuda_set_workspace_provider(backend, provider));
    auto &context = *static_cast<ggml_backend_cuda_context *>(backend->context);
    auto &pool = context.pool();
    assert(pool.is_legacy());
    size_t actual = 0;
    auto *pointer = static_cast<float *>(pool.alloc(64 * MiB, &actual));
    assert(pointer && actual >= 64 * MiB);
    const size_t count = actual / sizeof(float);
    auto stream = context.stream();
    fill<<<(count + 255) / 256, 256, 0, stream>>>(pointer, count);
    assert(hipStreamSynchronize(stream) == hipSuccess);

    // Warm and replay a real capture that retains this temporary address.
    hipGraph_t graph;
    hipGraphExec_t executable;
    assert(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) == hipSuccess);
    fill<<<(count + 255) / 256, 256, 0, stream>>>(pointer, count);
    assert(hipStreamEndCapture(stream, &graph) == hipSuccess);
    assert(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0) == hipSuccess);
    assert(hipGraphLaunch(executable, stream) == hipSuccess);
    assert(hipStreamSynchronize(stream) == hipSuccess);
#ifdef USE_CUDA_GRAPH
    auto captured = std::make_unique<ggml_cuda_graph>();
    captured->graph = graph;
    captured->instance = executable;
    context.cuda_graphs.emplace(pointer, std::move(captured));
#else
    // A build without GGML capture support cannot own executable lifetimes;
    // retire this external fixture capture before trimming its pointer.
    assert(hipGraphExecDestroy(executable) == hipSuccess);
    assert(hipGraphDestroy(graph) == hipSuccess);
#endif
    pool.free(pointer, actual);
    ggml_cuda_scratch_stats before{};
    assert(ggml_backend_cuda_get_scratch_stats(backend, &before));
    assert(before.cached == actual);
    assert(bank->snapshot().physical == ggml_cuda_workspace_page_charge(actual));
    auto type = ggml_backend_get_default_buffer_type(backend);
    // A ~67 MiB cached physical owner makes this bank admission fail, just
    // like the observed ~70 MiB full-model shortfall. No native VRAM OOM.
    auto first = ggml_backend_buft_alloc_buffer(type, 127 * MiB);
    assert(!first && bank->snapshot().denials != 0);
    const size_t freed = ggml_backend_cuda_trim_pool(backend);
    ggml_cuda_scratch_stats after{};
    assert(ggml_backend_cuda_get_scratch_stats(backend, &after));
    assert(freed == actual && after.physical == 0 && bank->snapshot().physical == 0);
#ifdef USE_CUDA_GRAPH
    assert(context.cuda_graphs.empty());
#endif
    auto retry = ggml_backend_buft_alloc_buffer(type, 127 * MiB);
    assert(retry && bank->snapshot().physical == 127 * MiB);
    ggml_backend_buffer_free(retry);
    ggml_backend_free(backend);
    assert(ggml_backend_cuda_clear_workspace_provider(0, provider));
    provider->context_destroyed();
    assert(bank->snapshot().used == 0 && !bank->snapshot().poisoned);
    std::cout << "PASS actual pool cached charge -> bank denial -> fenced context trim -> retry; freed="
              << freed << " capture_cache="
#ifdef USE_CUDA_GRAPH
              << "enabled\n";
#else
              << "disabled (external capture explicitly retired)\n";
#endif
}
