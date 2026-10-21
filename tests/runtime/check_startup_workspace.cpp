#include "deepseek4/startup_workspace_plan.h"
#include "deepseek4/mtp_memory_admission.h"
#include <cassert>
#include <cstdio>
using namespace luce::common;
using namespace luce::deepseek4;
int main() {
    std::vector<DeepSeek4LayerGeometry> layers;
    for (int i = 0; i < 40; ++i) {
        const bool source = i == 2 || i == 8 || i == 14 || i == 20;
        layers.push_back(deepseek4_layer_geometry_from_ratio(i < 2    ? 0
                                                             : i < 20 ? 2
                                                                      : 1,
                                                             512, 128, 128, source, source));
    }
    const auto serial = startup_workspace_plan(0, nullptr, layers, 129280, 5120, 512);
    assert(serial.capacity == (16ull << 30));
    assert(startup_workspace_plan(512, nullptr, layers, 129280, 5120, 512).capacity ==
           (8ull << 30));
    uint32_t blocks = 0;
    assert(plan_deepseek4_paged_pool_blocks(73728, 2, 0, blocks) && blocks == 1152);
    DeepSeek4PagedCachePlan p;
    assert(plan_deepseek4_paged_cache(512, 128, 2, 73728, blocks, layers, p));
    const auto concurrent = startup_workspace_plan(0, &p, layers, 129280, 5120, 512);
    assert(concurrent.paged_persistent == 482394112);
    assert(concurrent.checkpoint_state ==
           workspace_align(5242880 + 24576 + 512 + 131072, 4096) * 6);
    assert(concurrent.transport == workspace_align((129280 + 5120 + 576) * 20, 4096));
    assert(concurrent.capacity == serial.capacity + concurrent.paged_persistent +
                                      concurrent.checkpoint_state + concurrent.transport);
    // Actual second-64K failure after safe trimming: first top-k scratch needs
    // 18,534,400 bytes beyond the old bank. This is not a full peak proof.
    assert(17066057728ull + 132345856ull > serial.capacity);
    assert(17066057728ull + 132345856ull < concurrent.capacity);
    assert(plan_deepseek4_paged_pool_blocks(73728, 2, 1024, blocks) && blocks == 8);
    assert(plan_deepseek4_paged_cache(512, 128, 2, 73728, blocks, layers, p));
    assert(startup_workspace_plan(0, &p, layers, 129280, 5120, 512).paged_persistent <
           concurrent.paged_persistent);
    // All downstream consumers receive this capacity, not the serial default:
    // materialized KV credit reduces only the unallocated MTP/pressure promise.
    const uint64_t physical = concurrent.paged_persistent + concurrent.transport;
    assert(mtp_unallocated_workspace(concurrent.capacity, physical) + physical ==
           concurrent.capacity);
    assert(mtp_additional_admission(8ull << 30, 8ull << 30,
                                    mtp_unallocated_workspace(concurrent.capacity, physical)) ==
           (16ull << 30) + concurrent.capacity - physical);
    assert(plan_deepseek4_paged_pool_blocks(73728, 1, 0, blocks));
    assert(plan_deepseek4_paged_cache(512, 128, 1, 73728, blocks, layers, p));
    const auto one = startup_workspace_plan(0, &p, layers, 129280, 5120, 512);
    assert(concurrent.paged_persistent == 2 * one.paged_persistent);
    assert(concurrent.checkpoint_state / 6 == one.checkpoint_state / 5);
    bool diagnostic_paged = false;
    try {
        (void)startup_workspace_plan(512, &p, layers, 129280, 5120, 512);
    } catch (const std::invalid_argument &) {
        diagnostic_paged = true;
    }
    assert(diagnostic_paged);
    bool overflow = false;
    try {
        (void)startup_workspace_plan(0, &p, layers, UINT64_MAX, 5120, 512);
    } catch (const std::overflow_error &) {
        overflow = true;
    }
    assert(overflow);
    p.slots = DEEPSEEK4_MAX_PAGED_SEQUENCES + 1;
    bool invalid = false;
    try {
        (void)startup_workspace_plan(0, &p, layers, 129280, 5120, 512);
    } catch (const std::invalid_argument &) {
        invalid = true;
    }
    assert(invalid);
    std::printf(
        "workspace capacity=%llu paged=%llu checkpoint=%llu transport=%llu\n",
        (unsigned long long)concurrent.capacity, (unsigned long long)concurrent.paged_persistent,
        (unsigned long long)concurrent.checkpoint_state, (unsigned long long)concurrent.transport);
}
