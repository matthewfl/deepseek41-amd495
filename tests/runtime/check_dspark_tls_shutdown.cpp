#ifdef NDEBUG
#error assertions required
#endif
#include "deepseek4/deepseek4_graph.cpp"
#include "common/mandatory_workspace_cuda_provider.h"
#include <cassert>
#include <thread>
using namespace luce::common;

static void allocate_graph(ggml_backend_t backend, ggml_context *&ctx,
                           ggml_gallocr_t &alloc, ggml_cgraph *&graph) {
    ctx = ggml_init({1u << 20, nullptr, true});
    assert(ctx);
    auto *input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1024);
    auto *output = ggml_add(ctx, input, input);
    graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    assert(alloc && ggml_gallocr_alloc_graph(alloc, graph));
    float data[1024]{};
    ggml_backend_tensor_set(input, data, 0, sizeof(data));
    assert(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS);
}

int main() {
    setenv("LUCE_HIP_NO_AUTO_UMA", "1", 1);
    auto backend = ggml_backend_cuda_init(0);
    assert(backend);
    auto pool = PinnedOwnerPool::create();
    auto bank = MandatoryWorkspaceBank::create_pinned(pool, 64u << 20);
    auto provider = pinned_shared_owner<MandatoryWorkspaceCudaProvider>(pool, bank, 1u << 20, pool);
    assert(ggml_backend_cuda_set_workspace_provider(backend, provider));
    for (int cycle = 0; cycle < 3; ++cycle) {
        std::thread worker([&] {
            auto populate = [&] {
                g_dspark_ctx_kv.backend = backend;
                for (int slot = 1; slot <= 4; ++slot) {
                    auto &g = g_dspark_ctx_kv.graphs[slot];
                    allocate_graph(backend, g.ctx, g.alloc, g.gf);
                }
                auto &draft = g_dspark_draft_cache;
                draft.backend = backend;
                allocate_graph(backend, draft.ctx, draft.alloc, draft.gf);
                assert(bank->snapshot().physical > 0);
                assert(!ggml_backend_cuda_clear_workspace_provider(0, provider));
            };
            populate();
            // Explicit reset remains idempotent and the same owner is reusable.
            reset_deepseek4_dspark_runtime_cache();
            reset_deepseek4_dspark_runtime_cache();
            assert(bank->snapshot().physical == 0);
            populate();
            // Return with five live raw graph allocators: owning-thread TLS
            // destruction must fence and free them before main frees the draft.
        });
        worker.join();
        assert(bank->snapshot().physical == 0 && !bank->snapshot().poisoned);
        reset_deepseek4_dspark_runtime_cache(); // Main has a different TLS owner.
    }
    ggml_backend_cuda_trim_pool(backend);
    ggml_backend_free(backend);
    assert(ggml_backend_cuda_clear_workspace_provider(0, provider));
    provider->context_destroyed();
    assert(bank->snapshot().used == 0 && !bank->snapshot().poisoned);
    std::puts("PASS DSpark owning-thread TLS exit fences and frees five real graph buffers; explicit reset/reuse, three cycles, strict detach");
}
