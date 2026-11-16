#include "common.cuh"
#include "workspace-provider.h"
#include "ggml-backend-impl.h"
#include "common/mandatory_workspace_cuda_provider.h"
#include "common/cuda_graph_overrides.h"

#include <cassert>
#include <iostream>
#include <vector>

using namespace luce::common;

static __global__ void initialize(float *data, size_t count, unsigned seed) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        data[i] = float((i * 1664525u + seed) % 251u);
}

static __global__ void combine(const float *a, size_t na, const float *b, size_t nb, float *output,
                               size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        output[i] = a[i % na] * 2.0f + b[i % nb];
}

int main() {
    setenv("LUCE_HIP_NO_AUTO_UMA", "1", 1);
    constexpr size_t MiB = 1u << 20;
    auto backend = ggml_backend_cuda_init(0);
    assert(backend);
    auto metadata = PinnedOwnerPool::create();
    auto bank = MandatoryWorkspaceBank::create_pinned(metadata, 64 * MiB);
    auto provider =
        pinned_shared_owner<MandatoryWorkspaceCudaProvider>(metadata, bank, MiB, metadata);
    assert(ggml_backend_cuda_set_workspace_provider(backend, provider));
    auto budget = std::make_shared<ggml_cuda_eager_pool_budget>(provider, 8 * MiB);
    auto &context = *static_cast<ggml_backend_cuda_context *>(backend->context);
    context.curr_stream_no = 1;
    (void)context.pool();
    context.curr_stream_no = 0;
    assert(!ggml_backend_cuda_set_eager_pool_budget(backend, budget));
    context.pools[context.device][1].reset();
    assert(ggml_backend_cuda_set_eager_pool_budget(backend, budget));
    auto &pool = context.pool();
    // The supported backend is physically eager even without a TLS request
    // to disable graphs (as used by normal DSpark draft/head execution).
    const bool previous_override = ggml_backend_cuda_set_graphs_disabled_override(false);
    size_t initial_bytes = 0;
    auto *initial = pool.alloc(4096, &initial_bytes);
    assert(initial && initial_bytes >= 4096);
    pool.free(initial, initial_bytes);
    ggml_backend_cuda_trim_pool(backend);
    assert(!bank->snapshot().physical);
    ggml_backend_cuda_set_graphs_disabled_override(previous_override);
    // Explicit stale-checked owner-idle growth/shrink changes only the policy,
    // retires cached backing first and never changes the funded bank capacity.
    const auto funded_capacity=bank->snapshot().capacity;
    assert(!ggml_backend_cuda_resize_eager_pool_budget(backend,4*MiB,16*MiB));
    assert(!ggml_backend_cuda_resize_eager_pool_budget(backend,8*MiB,0));
    assert(ggml_backend_cuda_resize_eager_pool_budget(backend,8*MiB,16*MiB));
    size_t resize_bytes=0;auto *resize_owner=pool.alloc(2*MiB,&resize_bytes);
    ggml_cuda_eager_pool_stats retained{};
    assert(ggml_backend_cuda_get_eager_pool_stats(backend,&retained));
    assert(retained.limit==16*MiB && retained.active_charge && retained.physical_charge);
    assert(!ggml_backend_cuda_resize_eager_pool_budget(backend,16*MiB,4*MiB));
    ggml_cuda_eager_pool_stats unchanged{};
    assert(ggml_backend_cuda_get_eager_pool_stats(backend,&unchanged));
    assert(unchanged.limit==retained.limit && unchanged.active_charge==retained.active_charge &&
        unchanged.physical_charge==retained.physical_charge);
    pool.free(resize_owner,resize_bytes);
    assert(ggml_backend_cuda_resize_eager_pool_budget(backend,16*MiB,4*MiB));
    assert(ggml_backend_cuda_get_eager_pool_stats(backend,&unchanged));
    assert(unchanged.limit==4*MiB && !unchanged.active_charge && !unchanged.physical_charge);
    assert(bank->snapshot().capacity==funded_capacity && !bank->snapshot().physical);
    assert(!ggml_backend_cuda_resize_eager_pool_budget(backend,16*MiB,8*MiB));
    assert(ggml_backend_cuda_resize_eager_pool_budget(backend,4*MiB,8*MiB));
    {
        // Keep the normal explicit eager scope covered as well.
        ScopedCudaGraphOverrides eager(true, 0, false, 16, true);
        bool wrong_stream_rejected = false;
        context.curr_stream_no = 1;
        try {
            (void)context.pool();
        } catch (const std::logic_error &) {
            wrong_stream_rejected = true;
        }
        context.curr_stream_no = 0;
        assert(wrong_stream_rejected);
        assert(hipStreamBeginCapture(context.stream(), hipStreamCaptureModeThreadLocal) == hipSuccess);
        assert(!ggml_backend_cuda_set_eager_pool_budget(backend, budget));
        assert(!ggml_backend_cuda_resize_eager_pool_budget(backend,8*MiB,16*MiB));
        bool capture_rejected = false;
        try {
            size_t unused = 0;
            (void)pool.alloc(4096, &unused);
        } catch (const std::logic_error &) {
            capture_rejected = true;
        }
        hipGraph_t captured = nullptr;
        assert(hipStreamEndCapture(context.stream(), &captured) == hipSuccess);
        assert(captured && hipGraphDestroy(captured) == hipSuccess);
        assert(capture_rejected);
        size_t a_bytes = 0, cached_bytes = 0, b_bytes = 0, output_bytes = 0;
        auto *a = static_cast<float *>(pool.alloc(2 * MiB, &a_bytes));
        auto *cached = static_cast<float *>(pool.alloc(4 * MiB, &cached_bytes));
        auto stream = context.stream();
        const size_t cached_count = cached_bytes / sizeof(float);
        initialize<<<(cached_count + 255) / 256, 256, 0, stream>>>(cached, cached_count, 79);
        // Retirement below must also protect a queued reader of this victim.
        assert(hipMemcpyAsync(a, cached, a_bytes, hipMemcpyDeviceToDevice, stream) == hipSuccess);
        pool.free(cached, cached_bytes);
        auto *b = static_cast<float *>(pool.alloc(128 * 1024, &b_bytes));
        assert(b != cached); // Oversized best-fit must not inflate live charge.
        const size_t na = a_bytes / sizeof(float), nb = b_bytes / sizeof(float);
        initialize<<<(nb + 255) / 256, 256, 0, stream>>>(b, nb, 53);
        // This miss must fence queued readers and evict only the free 4MiB
        // owner. Both active input addresses remain valid and unchanged.
        auto *output = static_cast<float *>(pool.alloc(3 * MiB, &output_bytes));
        const size_t count = output_bytes / sizeof(float);
        combine<<<(count + 255) / 256, 256, 0, stream>>>(a, na, b, nb, output, count);
        std::vector<float> actual(count);
        assert(hipMemcpyAsync(actual.data(), output, output_bytes, hipMemcpyDeviceToHost, stream) ==
               hipSuccess);
        assert(hipStreamSynchronize(stream) == hipSuccess);
        for (size_t i = 0; i < count; ++i) {
            const float av = float(((i % na) * 1664525u + 79) % 251u);
            const float bv = float(((i % nb) * 1664525u + 53) % 251u);
            assert(actual[i] == av * 2.0f + bv);
        }
        ggml_cuda_eager_pool_stats before{};
        assert(ggml_backend_cuda_get_eager_pool_stats(backend, &before));
        assert(before.oversized_skipped &&
               before.evicted_charge == ggml_cuda_workspace_page_charge(cached_bytes));
        assert(before.physical_charge == before.active_charge);
        assert(before.peak_charge <= budget->bytes());
        assert(bank->snapshot().physical == before.physical_charge);
        // Lowering cannot retire live owners or silently replace their budget.
        auto smaller = std::make_shared<ggml_cuda_eager_pool_budget>(provider, 4 * MiB);
        assert(!ggml_backend_cuda_set_eager_pool_budget(backend, smaller));
        bool denied = false;
        try {
            size_t unused = 0;
            pool.alloc(7 * MiB, &unused);
        } catch (const std::bad_alloc &) {
            denied = true;
        }
        assert(denied);
        ggml_cuda_eager_pool_stats after{};
        assert(ggml_backend_cuda_get_eager_pool_stats(backend, &after));
        assert(after.physical_charge == before.physical_charge &&
               after.active_charge == before.active_charge);
        pool.free(output, output_bytes);
        pool.free(b, b_bytes);
        pool.free(a, a_bytes);
        assert(ggml_backend_cuda_get_eager_pool_stats(backend, &after));
        assert(!after.active_charge && after.physical_charge <= budget->bytes());
        ggml_backend_cuda_trim_pool(backend);
        assert(ggml_backend_cuda_get_eager_pool_stats(backend, &after));
        assert(!after.physical_charge && !bank->snapshot().physical);
        // Use the exact retained owner type used by MMVQ's per-evaluation
        // activation memo. It must remain active across cache misses, and the
        // existing owner-idle trim must release the memo before its pool.
        ggml_backend_cuda_context::luce_q8_memo_entry memo;
        memo.buf = std::make_unique<ggml_cuda_pool_alloc<char>>(pool, 2 * MiB);
        context.luce_q8_memo.push_back(std::move(memo));
        auto *memo_data = reinterpret_cast<float *>(context.luce_q8_memo.back().buf->ptr);
        size_t victim_bytes = 0, new_bytes = 0;
        auto *victim = pool.alloc(4 * MiB, &victim_bytes);
        pool.free(victim, victim_bytes);
        auto *temporary = pool.alloc(3 * MiB, &new_bytes);
        initialize<<<1, 256, 0, stream>>>(memo_data, 256, 91);
        std::vector<float> memo_output(256);
        assert(hipMemcpyAsync(memo_output.data(), memo_data, 256 * sizeof(float),
                              hipMemcpyDeviceToHost, stream) == hipSuccess);
        assert(hipStreamSynchronize(stream) == hipSuccess);
        for (size_t i = 0; i < memo_output.size(); ++i)
            assert(memo_output[i] == float((i * 1664525u + 91) % 251u));
        assert(!ggml_backend_cuda_set_eager_pool_budget(backend, smaller));
        pool.free(temporary, new_bytes);
        assert(!context.luce_q8_memo.empty());
        ggml_backend_cuda_trim_pool(backend);
        assert(context.luce_q8_memo.empty());
        assert(ggml_backend_cuda_get_eager_pool_stats(backend, &after));
        assert(!after.active_charge && !after.physical_charge && !bank->snapshot().physical);
        assert(after.peak_charge <= budget->bytes());
        std::cout << "PASS bounded eager pool: exact random operator, active protection, "
                  << "oversized skip, fenced cached eviction; peak=" << before.peak_charge
                  << " evicted=" << before.evicted_charge << '\n';
    }
    assert(ggml_backend_cuda_set_eager_pool_budget(backend, nullptr));
    ggml_backend_free(backend);
    assert(ggml_backend_cuda_clear_workspace_provider(0, provider));
    provider->context_destroyed();
    assert(!bank->snapshot().used && !bank->snapshot().poisoned);
}
