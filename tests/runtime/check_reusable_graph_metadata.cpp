#include "common/reusable_graph_metadata.h"
#include "common/mandatory_workspace_cuda_provider.h"
#include "ggml-cpu.h"
#include <cassert>
#include <memory>
using namespace luce::common;
template<class F> static void rejected(F &&fn) {
    bool threw = false;
    try { fn(); } catch (const std::logic_error &) { threw = true; }
    assert(threw);
}
int main() {
    auto backend = ggml_backend_cpu_init(), other_backend = ggml_backend_cpu_init();
    assert(backend && other_backend);
    auto pool = PinnedOwnerPool::create(), other_pool = PinnedOwnerPool::create();
    auto bank = MandatoryWorkspaceBank::create_pinned(pool, size_t(32) << 20);
    auto provider = std::make_shared<MandatoryWorkspaceCudaProvider>(bank, 4096, pool);
    int reservations = 0;
    auto reserve = [&](size_t bytes) {
        // Growth/replacement must retire the old physical ticket first.
        assert(bank->snapshot().physical == 0);
        ++reservations;
        return provider->reserve(bytes, ggml_cuda_workspace_kind::HostGraphBuffer);
    };
    {
        ReusableGraphMetadata mapping;
        auto context = [&](ggml_backend_t b, std::shared_ptr<PinnedOwnerPool> p, size_t bytes) {
            return mapping.context(b, std::move(p), bytes, reserve);
        };
        auto *ctx = context(backend, pool, 1 << 20); assert(ctx);
        auto *first_address = mapping.data();
        auto *leaf = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 5120, 4096);
        assert(leaf);
        rejected([&] { (void)context(backend, pool, 1 << 20); });
        rejected([&] { (void)context(backend, pool, 2 << 20); });
        rejected([&] { (void)context(other_backend, other_pool, 2 << 20); });
        rejected([&] { mapping.reset(); });
        ggml_free(ctx);
        // Attention -> smaller FFN -> attention share one physical reservation.
        for (size_t bytes : {size_t(128) << 10, size_t(1) << 20}) {
            ctx = context(backend, pool, bytes); assert(ctx);
            assert(mapping.data() == first_address && mapping.size() == 1 << 20);
            ggml_free(ctx);
        }
        assert(reservations == 1);
        // Exception unwinding returns the context lease before the next reuse.
        try {
            std::unique_ptr<ggml_context, decltype(&ggml_free)> owned(
                context(backend, pool, 128 << 10), ggml_free);
            assert(owned);
            throw std::runtime_error("graph definition failure");
        } catch (const std::runtime_error &) {}
        ctx = context(backend, pool, 2 << 20); assert(ctx); ggml_free(ctx);
        assert(reservations == 2 && mapping.size() == 2 << 20);
        ctx = context(other_backend, pool, 1 << 20); assert(ctx); ggml_free(ctx);
        assert(reservations == 3);
        ctx = context(other_backend, other_pool, 1 << 20); assert(ctx); ggml_free(ctx);
        assert(reservations == 4);
        mapping.reset();
        assert(mapping.size() == 0 && !mapping.data() && bank->snapshot().physical == 0);
        // Allocation failure leaves an empty reusable owner, not a stale ticket.
        bool failed = false;
        try { (void)mapping.context(backend, pool, 1 << 20,
            [](size_t) { return std::unique_ptr<ggml_cuda_workspace_reservation>{}; });
        } catch (const std::invalid_argument &) { failed = true; }
        assert(failed && !mapping.data());
    }
    // Destruction never throws if a caller retains a context. Its own control
    // protects the physical owner until that final context is freed.
    ggml_context *retained = nullptr;
    {
        ReusableGraphMetadata mapping;
        retained = mapping.context(backend, pool, 1 << 20, reserve);
        assert(retained);
    }
    assert(bank->snapshot().physical == 1 << 20);
    ggml_free(retained);
    assert(bank->snapshot().physical == 0 && !bank->snapshot().poisoned);
    ggml_backend_free(other_backend); ggml_backend_free(backend);
}
