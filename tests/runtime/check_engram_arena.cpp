#include "deepseek4/deepseek4_engram.h"
#include "deepseek4/prefill_arena_guard.h"
#include "deepseek4/deepseek4_internal.h"
#include "common/mandatory_workspace_cuda_provider.h"
#include "common/pinned_ggml_context.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include <cassert>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <unistd.h>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>
using namespace luce::common;

struct MetadataTrackingProvider final : ggml_cuda_workspace_provider {
    std::shared_ptr<MandatoryWorkspaceCudaProvider> delegate;
    std::atomic<size_t> host_calls{0}, host_physical{0};
    struct Ticket final : ggml_cuda_workspace_reservation {
        std::unique_ptr<ggml_cuda_workspace_reservation> inner;
        MetadataTrackingProvider *owner;
        size_t bytes;
        bool physical = false;
        Ticket(std::unique_ptr<ggml_cuda_workspace_reservation> value,
               MetadataTrackingProvider *provider, size_t size)
            : inner(std::move(value)), owner(provider), bytes(size) {}
        bool allows_locked_host_mapping() const noexcept override {
            return inner->allows_locked_host_mapping();
        }
        void mark_materialized() noexcept override { mark_materialized_device(true); }
        void mark_materialized_device(bool device) noexcept override {
            assert(!physical); physical = true;
            owner->host_physical += bytes;
            inner->mark_materialized_device(device);
        }
        void retire_after_physical_free() noexcept override {
            assert(physical); physical = false;
            owner->host_physical -= bytes;
            inner->retire_after_physical_free();
        }
    };
    std::shared_ptr<void> metadata_owner() const override { return delegate->metadata_owner(); }
    std::pmr::memory_resource *metadata_resource() const override { return delegate->metadata_resource(); }
    std::unique_ptr<ggml_cuda_workspace_reservation> reserve(size_t bytes,
                                                            ggml_cuda_workspace_kind kind) override {
        auto ticket = delegate->reserve(bytes, kind);
        if (!ticket || kind != ggml_cuda_workspace_kind::HostGraphBuffer) return ticket;
        ++host_calls;
        return std::make_unique<Ticket>(std::move(ticket), this, bytes);
    }
};
static size_t locked_bytes() {
    auto *file = std::fopen("/proc/self/status", "r"); assert(file);
    char line[256]; size_t kib = 0;
    while (std::fgets(line, sizeof(line), file))
        if (std::sscanf(line, "VmLck: %zu kB", &kib) == 1) break;
    std::fclose(file);
    return kib * 1024;
}

// Model-free actual Engram apply, including its projection and external
// in-place residual. Alternate row shapes to force allocator plan replacement.
static void check(ggml_backend_t backend, ggml_gallocr_t shared, int rows, ggml_type affine_type,
                  MetadataTrackingProvider *tracking) {
    constexpr int width = 32, copies = 4, key_width = 64;
    auto *context = ggml_init({256 * ggml_tensor_overhead() + ggml_graph_overhead_custom(128, false), nullptr, true});
    assert(context);
    DeepSeek4Layer layer{};
    layer.engram_wkv = ggml_new_tensor_2d(context, GGML_TYPE_F32, key_width, width * (copies + 1));
    layer.engram_q = ggml_new_tensor_2d(context, affine_type, width, copies);
    layer.engram_k = ggml_new_tensor_2d(context, affine_type, width, copies);
    auto *reference = ggml_new_tensor_2d(context, GGML_TYPE_F32, width * copies, rows);
    auto *actual = ggml_new_tensor_2d(context, GGML_TYPE_F32, width * copies, rows);
    auto buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    assert(buffer);
    std::vector<float> weights(key_width * width * (copies + 1)), affine(width * copies);
    std::vector<float> initial(width * copies * rows), keys(key_width * rows);
    for (size_t i = 0; i < weights.size(); ++i) weights[i] = float(int(i % 19) - 9) / 128;
    for (size_t i = 0; i < affine.size(); ++i) affine[i] = float(int(i % 9) - 4) / 16;
    for (size_t i = 0; i < initial.size(); ++i) initial[i] = float(int(i % 23) - 11) / 64;
    for (size_t i = 0; i < keys.size(); ++i) keys[i] = float(int(i % 17) - 8) / 32;
    std::vector<ggml_bf16_t> bf16(affine.size());
    ggml_fp32_to_bf16_row_ref(affine.data(), bf16.data(), affine.size());
    ggml_backend_tensor_set(layer.engram_wkv, weights.data(), 0, ggml_nbytes(layer.engram_wkv));
    for (auto *tensor : {layer.engram_q, layer.engram_k})
        ggml_backend_tensor_set(tensor, affine_type == GGML_TYPE_F32
            ? static_cast<const void *>(affine.data()) : static_cast<const void *>(bf16.data()),
            0, ggml_nbytes(tensor));
    ggml_backend_tensor_set(reference, initial.data(), 0, ggml_nbytes(reference));
    ggml_backend_tensor_set(actual, initial.data(), 0, ggml_nbytes(actual));
    const size_t host_calls_before = tracking ? tracking->host_calls.load() : 0;
    const size_t host_physical_before = tracking ? tracking->host_physical.load() : 0;
    const size_t locked_before = tracking ? locked_bytes() : 0;
    {
        DeepSeek4EngramApplyRunner owned, borrowed;
        assert(owned.run_device(backend, layer, width, copies, 1e-6f, reference, keys.data(), rows));
        std::vector<float> expected(initial.size()), got(initial.size());
        ggml_backend_tensor_get(reference, expected.data(), 0, ggml_nbytes(reference));
        // Keep one runner alive across private -> borrowed -> private ->
        // borrowed transitions. Each apply starts from identical canonical
        // values so stale buffers or an accidentally retained borrow are visible.
        for (bool lend : {false, true, false, true}) {
            ggml_backend_tensor_set(actual, initial.data(), 0, ggml_nbytes(actual));
            assert(borrowed.run_device(backend, layer, width, copies, 1e-6f,
                actual, keys.data(), rows, lend ? shared : nullptr));
            ggml_backend_tensor_get(actual, got.data(), 0, ggml_nbytes(actual));
            for (size_t i = 0; i < got.size(); ++i) {
                assert(std::isfinite(got[i]));
                assert(std::abs(got[i] - expected[i]) < 1e-6f);
            }
        }
        // Exercise the production chunk runner's exact-receipt hook. A denied
        // receipt and an insufficient cap must not allocate or update residuals.
        auto guarded_arena = ggml_gallocr_new_with_max_chunk_size(
            ggml_backend_get_default_buffer_type(backend), prefill_single_chunk_bytes);
        assert(guarded_arena);
        DeepSeek4EngramAllocationGuard guard{size_t(64)<<20, prefill_single_chunk_bytes, {}};
        ggml_backend_tensor_set(actual, initial.data(), 0, ggml_nbytes(actual));
        assert(!borrowed.run_device(backend,layer,width,copies,1e-6f,
            actual,keys.data(),rows,guarded_arena,{},0,&guard));
        int checked_rows = 0;
        guard.validate = [&](ggml_cgraph *gf,int first,int count) {
            assert(gf && ggml_graph_n_nodes(gf)>0);
            assert(first==checked_rows && count>0);
            checked_rows += count;
            return false;
        };
        assert(!borrowed.run_device(backend,layer,width,copies,1e-6f,
            actual,keys.data(),rows,guarded_arena,{},0,&guard));
        assert(checked_rows==std::min(rows,deepseek4_engram_apply_chunk_tokens()));
        guard.validate = [](ggml_cgraph*,int,int){return true;};
        guard.cap = 1;
        assert(!borrowed.run_device(backend,layer,width,copies,1e-6f,
            actual,keys.data(),rows,guarded_arena,{},0,&guard));
        assert(ggml_gallocr_get_buffer_size(guarded_arena,0)==0);
        ggml_backend_tensor_get(actual,got.data(),0,ggml_nbytes(actual));
        assert(got==initial);
        guard.cap = size_t(64)<<20;
        checked_rows = 0;
        guard.validate = [&](ggml_cgraph*,int first,int count) {
            assert(first==checked_rows && count>0);
            checked_rows += count;
            return true;
        };
        assert(borrowed.run_device(backend,layer,width,copies,1e-6f,
            actual,keys.data(),rows,guarded_arena,{},0,&guard));
        assert(checked_rows==rows);
        ggml_backend_tensor_get(actual,got.data(),0,ggml_nbytes(actual));
        for(size_t i=0;i<got.size();++i) assert(std::abs(got[i]-expected[i])<1e-6f);
        // Short checkpoint tails keep an owned apply arena. They still need
        // the same exact graph validation and byte-cap enforcement.
        ggml_backend_tensor_set(actual, initial.data(), 0, ggml_nbytes(actual));
        guard.validate = [](ggml_cgraph *, int, int) { return false; };
        assert(!borrowed.run_device(backend, layer, width, copies, 1e-6f,
            actual, keys.data(), rows, nullptr, {}, 0, &guard));
        guard.validate = [](ggml_cgraph *, int, int) { return true; };
        guard.cap = 1;
        assert(!borrowed.run_device(backend, layer, width, copies, 1e-6f,
            actual, keys.data(), rows, nullptr, {}, 0, &guard));
        ggml_backend_tensor_get(actual, got.data(), 0, ggml_nbytes(actual));
        assert(got == initial);
        guard.cap = size_t(64) << 20;
        assert(borrowed.run_device(backend, layer, width, copies, 1e-6f,
            actual, keys.data(), rows, nullptr, {}, 0, &guard));
        ggml_backend_tensor_get(actual, got.data(), 0, ggml_nbytes(actual));
        for (size_t i = 0; i < got.size(); ++i) assert(std::abs(got[i] - expected[i]) < 1e-6f);
        ggml_backend_synchronize(backend);
        ggml_gallocr_free(guarded_arena);
        size_t metadata_bytes = 0;
        if (tracking) {
            const size_t page = size_t(::sysconf(_SC_PAGESIZE));
            metadata_bytes = (deepseek4_engram_apply_metadata_bytes() + page - 1) / page * page;
            // Exactly one admitted, locked mapping per runner, retained across
            // repeated chunks and private/borrowed allocator transitions.
            assert(tracking->host_calls == host_calls_before + 2);
            assert(tracking->host_physical == host_physical_before + 2 * metadata_bytes);
            assert(locked_bytes() >= locked_before + 2 * metadata_bytes);
        }
        // Public cache teardown releases the host ticket immediately, even
        // though this runner object remains alive. Internal transitions above
        // kept that same mapping, and no call may free the shared allocator.
        borrowed.release();
        if (tracking) assert(tracking->host_physical == host_physical_before + metadata_bytes);
        owned.release();
        if (tracking) assert(tracking->host_physical == host_physical_before);
        // Null/unbound residual is not proof of independent physical ownership.
        auto unbound = *actual; unbound.data = nullptr; unbound.buffer = nullptr;
        assert(!borrowed.run_device(backend, layer, width, copies, 1e-6f, &unbound, keys.data(), rows, shared));
    }
    if (tracking) assert(tracking->host_physical == host_physical_before);
    // Reuse that same allocator for a different consumer after runner teardown.
    auto *next = ggml_scale(context, actual, 2.f);
    auto *graph = ggml_new_graph_custom(context, 128, false);
    ggml_build_forward_expand(graph, next);
    assert(ggml_gallocr_alloc_graph(shared, graph));
    assert(ggml_gallocr_owns_tensor(shared, next));
    assert(!ggml_gallocr_owns_tensor(shared, actual));
    assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    // A caller must never supply a residual inside the allocator being lent.
    DeepSeek4EngramApplyRunner reject;
    assert(!reject.run_device(backend, layer, width, copies, 1e-6f, next, keys.data(), rows, shared));
#ifndef DS41_ENGRAM_ARENA_CPU_ONLY
    if (ggml_backend_is_cuda(backend))
        ggml_backend_cuda_graph_invalidate_range(backend,
            ggml_get_mem_buffer(context), ggml_get_mem_size(context));
#endif
    ggml_backend_buffer_free(buffer);
    ggml_free(context);
}
int main(int argc, char **argv) {
#ifdef DS41_ENGRAM_ARENA_CPU_ONLY
    const bool cpu = true;
    auto backend = ggml_backend_cpu_init();
#else
    const bool cpu = argc == 2 && std::strcmp(argv[1], "--cpu") == 0;
    // The physical workspace provider intentionally rejects automatic UMA.
    // Select the same admitted placement contract as other provider fixtures
    // before creating the HIP context; direct/GDB runs need no launcher env.
    if (!cpu) setenv("LUCE_HIP_NO_AUTO_UMA", "1", 1);
    auto backend = cpu ? ggml_backend_cpu_init() : ggml_backend_cuda_init(0);
#endif
    assert(backend);
    std::shared_ptr<PinnedOwnerPool> pool;
    std::shared_ptr<MandatoryWorkspaceBank> bank;
    std::shared_ptr<MetadataTrackingProvider> tracking;
    std::optional<ScopedPinnedGgmlEnvironment> environment;
#ifndef DS41_ENGRAM_ARENA_CPU_ONLY
    if (!cpu) {
        pool = PinnedOwnerPool::create();
        bank = MandatoryWorkspaceBank::create_pinned(pool, size_t(128) << 20);
        tracking = std::make_shared<MetadataTrackingProvider>();
        tracking->delegate = pinned_shared_owner<MandatoryWorkspaceCudaProvider>(pool, bank, 4096, pool);
        assert(ggml_backend_cuda_set_workspace_provider(backend, tracking));
        environment.emplace(backend, pool);
    }
#endif
    auto shared = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    assert(shared);
    for (int rows : {6, 8, 9, 63, 64, 96, 129, 257})
        for (auto type : {GGML_TYPE_F32, GGML_TYPE_BF16}) check(backend, shared, rows, type, tracking.get());
    ggml_gallocr_free(shared);
    environment.reset();
#ifndef DS41_ENGRAM_ARENA_CPU_ONLY
    if (tracking) {
        assert(tracking->host_physical == 0);
        ggml_backend_cuda_trim_pool(backend);
        assert(ggml_backend_cuda_clear_workspace_provider(0, tracking));
        tracking->delegate->context_destroyed();
        assert(bank->snapshot().physical == 0 && bank->snapshot().used == 0);
    }
#endif
    ggml_backend_free(backend);
    std::cout << "PASS Engram borrowed arena ownership, replans, tail shapes and BF16 affine\n";
}
