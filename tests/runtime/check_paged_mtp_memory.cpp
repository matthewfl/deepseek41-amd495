#include "deepseek4/startup_workspace_plan.h"
#include "deepseek4/mtp_memory_admission.h"
#include <cassert>
#include <cstdio>
using namespace luce::common;
using namespace luce::deepseek4;
int main() {
    assert(mtp_remaining_workspace(16ull<<30,19ull<<30,18ull<<30)==18ull<<30);
    assert(mtp_remaining_workspace(16ull<<30,UINT64_MAX,UINT64_MAX)==16ull<<30);
    bool bad_capacity=false;
    try {mtp_remaining_workspace(16ull<<30,19ull<<30,20ull<<30);}
    catch(const std::invalid_argument &){bad_capacity=true;}
    assert(bad_capacity);
    std::vector<DeepSeek4LayerGeometry> layers;
    for (int i = 0; i < 40; ++i) {
        bool source = i == 2 || i == 8 || i == 14 || i == 20;
        layers.push_back(deepseek4_layer_geometry_from_ratio(i < 2    ? 0
                                                             : i < 20 ? 2
                                                                      : 1,
                                                             512, 128, 128, source, source));
    }
    // Fixture inputs represent metadata/planner outputs, not a measured runtime
    // scratch claim. Production must supply the execution owner's actual bound.
    PagedMtpMemoryGeometry g;
    g.capture_layers = 3;
    g.embedding = 5120;
    g.verify_rows = 5;
    g.draft_block = 5; g.vocabulary = 129280; g.max_context = 65536;
    g.target_hc = 4;
    g.projected = {512, 128, 3};
    g.shared_weight_bytes = 7949971456ull;
    g.shared_round_scratch_bytes = 5 * (129280ull + 3 * 5120) * 4;
    g.shared_target_rollback_bytes = 40 * 5 * 512 * 2 + 3 * 512 * 2 * 8 + 512;
    assert(dspark_projected_context_bytes(g.projected) == 1572864);
    uint64_t previous_shared = 0;
    for (uint32_t slots : {1, 2, 4}) {
        g.slots = slots;
        const auto plan = plan_paged_mtp_memory(g);
        assert(plan.slot_features == 7864320);
        assert(plan.slot_projected_context == 1572864);
        assert(plan.slot_host_context == 786432);
        assert(plan.all_slots == slots * (10223616ull + plan.slot_request_scratch + plan.slot_sampling_metadata));
        assert(plan.shared_weights == g.shared_weight_bytes);
        const auto shared = plan.shared_round + plan.shared_rollback;
        if (previous_shared)
            assert(shared == previous_shared);
        previous_shared = shared;
        // Cache admission protects these existing mandatory owners; the
        // watermark is not an additional allocation or capacity charge.
        const auto feature_watermark=workspace_mul(plan.slot_features,slots);
        assert(plan.slot_features==7864320);
        assert(feature_watermark==uint64_t(slots)*7864320);
        if(slots==4)assert(feature_watermark==31457280);
        assert(plan.prefix_features ==
               (DEEPSEEK4_MAX_PREFIX_CHECKPOINTS + slots) * plan.slot_features);
        assert(plan.shared_cold_capture == 10485760);
        assert(plan.workspace_bytes ==
               plan.all_slots + shared + plan.prefix_features + plan.shared_cold_capture);
        assert(plan.total_bytes == g.shared_weight_bytes + plan.workspace_bytes);
        assert(mtp_startup_reserve(plan) == g.shared_weight_bytes);
        uint32_t blocks = 0;
        assert(plan_deepseek4_paged_pool_blocks(73728, slots, 0, blocks));
        DeepSeek4PagedCachePlan paged;
        assert(plan_deepseek4_paged_cache(512, 128, slots, 73728, blocks, layers, paged));
        const auto ar = startup_workspace_plan(0, &paged, layers, 129280, 5120, 512);
        const auto mtp = startup_workspace_plan(0, &paged, layers, 129280, 5120, 512, &g);
        assert(ar.replay_signature == (8ull << 20));
        assert(mtp.replay_signature == ar.replay_signature);
        assert(mtp.capacity == ar.capacity + plan.workspace_bytes);
        assert(mtp.shared_mtp_weights == plan.shared_weights);
        assert(mtp.capacity + mtp_startup_reserve(plan) == ar.capacity + plan.total_bytes);
        if (slots == 2)
            assert(ar.capacity == 17718992896ull + (8ull << 20));
    }
    assert(startup_workspace_plan(0, nullptr, layers, 129280, 5120, 512).capacity == (16ull << 30) + (8ull << 20));
    assert(startup_workspace_plan(512, nullptr, layers, 129280, 5120, 512).capacity ==
           (8ull << 30) + (8ull << 20));
    assert(mtp_startup_reserve(true) == (8ull << 30));
    bool unplanned = false;
    try {
        (void)mtp_startup_reserve(PagedMtpMemoryPlan{});
    } catch (const std::invalid_argument &) {
        unplanned = true;
    }
    assert(unplanned);
    const auto old_geometry = g;
    for (uint64_t invalid_rows : {0, 6}) {
        g.verify_rows = invalid_rows;
        bool bad_rows = false;
        try {
            (void)plan_paged_mtp_memory(g);
        } catch (const std::invalid_argument &) {
            bad_rows = true;
        }
        assert(bad_rows);
    }
    g = old_geometry;

    g.projected.head_dim = UINT64_MAX;
    bool bad_context = false;
    try {
        (void)plan_paged_mtp_memory(g);
    } catch (const std::invalid_argument &) {
        bad_context = true;
    }
    assert(bad_context);
    g = old_geometry;
    g.shared_round_scratch_bytes = 1;
    bool short_round = false;
    try {
        (void)plan_paged_mtp_memory(g);
    } catch (const std::invalid_argument &) {
        short_round = true;
    }
    assert(short_round);
    g = old_geometry;

    g.embedding = UINT64_MAX;
    bool rejected = false;
    try {
        (void)plan_paged_mtp_memory(g);
    } catch (const std::overflow_error &) {
        rejected = true;
    }
    assert(rejected);
    g.embedding = 5120;
    g.shared_weight_bytes = UINT64_MAX;
    rejected = false;
    try {
        (void)plan_paged_mtp_memory(g);
    } catch (const std::overflow_error &) {
        rejected = true;
    }
    assert(rejected);
    g.shared_weight_bytes = 7949971456ull;
    g.slots = 0;
    rejected = false;
    try {
        (void)plan_paged_mtp_memory(g);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    assert(rejected);
    std::puts(
        "paged MTP 1/2/4 slots: one weight allocation, one shared round, bounded slot windows");
}
