// Host snapshot freshness across completed journal copies, without any expert
// publication, source loader invocation or synthetic numerical kernel.
#include "deepseek4/adaptive_mixed_registry.h"
#include <cassert>
#include <iostream>

using Registry = luce::deepseek4::AdaptiveMixedRegistry;
using Storage = luce::common::PinnedExpertStorage;

int main() {
    assert(hipSetDevice(0) == hipSuccess);
    hipStream_t stream{};
    assert(hipStreamCreate(&stream) == hipSuccess);
    uint64_t *table = nullptr, *journal = nullptr;
    uint8_t *formats = nullptr;
    void *payload = nullptr;
    assert(hipMalloc(&table, 12 * sizeof(uint64_t)) == hipSuccess);
    assert(hipMalloc(&journal, 4 * sizeof(uint64_t)) == hipSuccess);
    assert(hipMalloc(&formats, 2) == hipSuccess);
    assert(hipMalloc(&payload, 256) == hipSuccess);
    {
        Registry registry(256, 256, 2, 1u << 20,
            [](int, int, auto &) -> std::shared_ptr<Storage> {
                assert(false); // This test must never prepare a version.
                return {};
            }, 0, false, false);
        std::vector<uintptr_t> baseline(12, 0);
        for (int projection = 0; projection < 3; ++projection)
            for (int expert = 0; expert < 2; ++expert)
                baseline[size_t(projection) * 2 + expert] = uintptr_t(payload);
        assert(hipMemcpy(table, baseline.data(), 12 * sizeof(uint64_t), hipMemcpyHostToDevice) == hipSuccess);
        assert(hipMemset(formats, 16, 2) == hipSuccess);
        registry.bind_layer(0, table, formats, baseline);
        registry.bind_journal(journal, 1, false);
        registry.before_graph(stream);
        const auto initial = registry.maintenance_snapshot();
        const auto completed = [&](std::array<uint64_t, 4> counters) {
            assert(hipMemcpy(journal, counters.data(), sizeof(counters), hipMemcpyHostToDevice) == hipSuccess);
            for (int i = 0; i < 16; ++i) registry.after_graph(stream);
            assert(hipStreamSynchronize(stream) == hipSuccess);
            registry.before_graph(stream); // Consume the existing completed copy.
            // Do NOT call stats(): that used to conceal the missing publication.
            return registry.maintenance_snapshot();
        };
        const auto first = completed({100, 200, 20, 30});
        assert(first.owner_valid && first.owner.steps == 16);
        assert(first.owner.routed_total == 300 && first.owner.hot_total == 50);
        assert(first.owner.published == initial.owner.published && first.owner.demoted == 0);
        const auto second = completed({200, 400, 50, 100});
        assert(second.owner.steps == 32);
        assert(second.owner.routed_total == 600 && second.owner.hot_total == 150);
        assert(second.owner.window_routes == 300 && second.owner.window_hot == 100);
        assert(second.owner.published == first.owner.published && second.owner.hot_versions == 0);
    }
    assert(hipFree(payload) == hipSuccess);
    assert(hipFree(formats) == hipSuccess);
    assert(hipFree(journal) == hipSuccess);
    assert(hipFree(table) == hipSuccess);
    assert(hipStreamDestroy(stream) == hipSuccess);
    std::cout << "PASS owner metrics follow completed journal counters without expert publications\n";
}
