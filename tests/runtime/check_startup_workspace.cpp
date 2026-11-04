#include "deepseek4/startup_execution_profile.h"
#include "deepseek4/startup_workspace_plan.h"
#include "deepseek4/mtp_memory_admission.h"
#include <cassert>
#include <cstdio>
using namespace luce::common;
using namespace luce::deepseek4;
int main() {
    assert(typed_startup_execution_profile(2,4096));
    assert(typed_startup_execution_profile(2,73728));
    assert(typed_startup_execution_profile(4,401408));
    for (auto [slots, context] : {std::pair{4u,401407u}, {4u,401409u},
            {2u,401408u}, {3u,401408u}, {1u,401408u}, {4u,73728u}})
        assert(!typed_startup_execution_profile(slots,context));
    std::vector<DeepSeek4LayerGeometry> layers;
    for (int i = 0; i < 40; ++i) {
        const bool source = i == 2 || i == 8 || i == 14 || i == 20;
        layers.push_back(deepseek4_layer_geometry_from_ratio(i < 2    ? 0
                                                             : i < 20 ? 2
                                                                      : 1,
                                                             512, 128, 128, source, source));
    }
    const auto serial = startup_workspace_plan(0, nullptr, layers, 129280, 5120, 512);
    assert(serial.capacity == (16ull << 30)+(8ull<<20));
    assert(startup_workspace_plan(512, nullptr, layers, 129280, 5120, 512).capacity ==
           (8ull << 30)+(8ull<<20));
    uint32_t blocks = 0;
    assert(plan_deepseek4_paged_pool_blocks(401408, 4, 0, blocks) && blocks == 12544);
    DeepSeek4PagedCachePlan four_plan;
    assert(plan_deepseek4_paged_cache(512, 128, 4, 401408, blocks, layers, four_plan));
    const auto four = startup_workspace_plan(0, &four_plan, layers, 129280, 5120, 512);
    assert(four_plan.max_ctx == 401408 && four_plan.slots == 4);
    assert(four.execution == (16ull << 30));
    assert(four.paged_persistent > 4ull * 482394112);
    assert(plan_deepseek4_paged_pool_blocks(73728, 2, 0, blocks) && blocks == 1152);
    DeepSeek4PagedCachePlan p;
    assert(plan_deepseek4_paged_cache(512, 128, 2, 73728, blocks, layers, p));
    const auto concurrent = startup_workspace_plan(0, &p, layers, 129280, 5120, 512);
    assert(serial.replay_signature==(8u<<20)&&concurrent.replay_signature==serial.replay_signature);
    assert(concurrent.paged_persistent == 482394112);
    assert(concurrent.checkpoint_state ==
           workspace_align(5242880 + 24576 + 512 + 131072, 4096) * (DEEPSEEK4_MAX_PREFIX_CHECKPOINTS + 2));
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
    assert(concurrent.checkpoint_state / (DEEPSEEK4_MAX_PREFIX_CHECKPOINTS + 2) ==
           one.checkpoint_state / (DEEPSEEK4_MAX_PREFIX_CHECKPOINTS + 1));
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
    constexpr uint64_t GiB = 1ull << 30;
    assert(serial.execution_floor == 16 * GiB && serial.preferred_execution == 16 * GiB);
    assert(!serial.derived_execution_complete);
    auto with_mtp = concurrent;
    with_mtp.mtp_workspace = GiB;
    with_mtp.shared_mtp_weights = 7 * GiB; // Immutable, outside capacity.
    with_mtp.capacity = workspace_add(with_mtp.capacity, GiB);
    const uint64_t fixed_workspace = startup_workspace_fixed_bytes(with_mtp);
    const auto derived = with_derived_execution_workspace(with_mtp, {true, 10 * GiB});
    assert(derived.execution_floor == 10 * GiB && derived.execution == 16 * GiB);
    assert(derived.preferred_execution == 16 * GiB && derived.derived_execution_complete);
    const uint64_t immutable = 100 * GiB + with_mtp.shared_mtp_weights;
    const auto full = admit_startup_workspace(
        derived, immutable + fixed_workspace + 50 * GiB + 12 * GiB,
        immutable, 50 * GiB, 5 * GiB);
    assert(!full.baseline.partial && full.baseline.resident_limit == 50 * GiB);
    assert(full.workspace.execution == 12 * GiB);
    assert(full.workspace.capacity == fixed_workspace + 12 * GiB);
    const auto preferred = admit_startup_workspace(
        derived, immutable + fixed_workspace + 50 * GiB + 20 * GiB,
        immutable, 50 * GiB, 5 * GiB);
    assert(preferred.workspace.execution == 16 * GiB && !preferred.baseline.partial);
    const auto partial = admit_startup_workspace(
        derived, immutable + fixed_workspace + 30 * GiB + 10 * GiB,
        immutable, 50 * GiB, 5 * GiB);
    assert(partial.baseline.partial && partial.baseline.resident_limit == 30 * GiB);
    assert(partial.workspace.execution == 10 * GiB);
    for (const auto &selected : {full.workspace, preferred.workspace, partial.workspace}) {
        assert(selected.paged_persistent == with_mtp.paged_persistent);
        assert(selected.checkpoint_state == with_mtp.checkpoint_state);
        assert(selected.transport == with_mtp.transport);
        assert(selected.mtp_workspace == with_mtp.mtp_workspace);
        assert(selected.shared_mtp_weights == with_mtp.shared_mtp_weights);
    }
    // Without complete evidence the legacy16GiB remains compulsory; available
    // memory which could fit all experts at10GiB does not lower it implicitly.
    const auto legacy = admit_startup_workspace(
        with_mtp, immutable + fixed_workspace + 50 * GiB + 12 * GiB,
        immutable, 50 * GiB, 5 * GiB);
    assert(legacy.workspace.execution == 16 * GiB);
    assert(legacy.baseline.partial && legacy.baseline.resident_limit == 46 * GiB);
    const auto floor_full = admit_startup_workspace(
        derived, immutable + fixed_workspace + 50 * GiB + 20 * GiB,
        immutable, 50 * GiB, 5 * GiB, StartupWorkspacePreference::floor_only);
    assert(!floor_full.baseline.partial && floor_full.baseline.resident_limit == 50 * GiB);
    assert(floor_full.workspace.execution == 10 * GiB);
    assert(floor_full.workspace.preferred_execution == 16 * GiB);
    const auto floor_partial = admit_startup_workspace(
        derived, immutable + fixed_workspace + 30 * GiB + 10 * GiB,
        immutable, 50 * GiB, 5 * GiB, StartupWorkspacePreference::floor_only);
    assert(floor_partial.baseline.partial && floor_partial.baseline.resident_limit == 30 * GiB);
    assert(floor_partial.workspace.execution == 10 * GiB);
    // Select a smaller *derived topology* before partial baseline admission.
    // Fixed coexistence buckets remain identical; the second topology recovers
    // full coverage at a host capacity where the original floor loses experts.
    const auto smaller_topology = with_derived_execution_workspace(derived, {true, 8 * GiB});
    const uint64_t tight_host = immutable + fixed_workspace + 50 * GiB + 8 * GiB;
    const auto large_partial = admit_startup_workspace(derived, tight_host, immutable,
        50 * GiB, 5 * GiB, StartupWorkspacePreference::floor_only);
    const auto smaller_full = admit_startup_workspace(smaller_topology, tight_host, immutable,
        50 * GiB, 5 * GiB, StartupWorkspacePreference::floor_only);
    assert(large_partial.baseline.partial && large_partial.baseline.resident_limit == 48 * GiB);
    assert(!smaller_full.baseline.partial && smaller_full.baseline.resident_limit == 50 * GiB);
    assert(startup_workspace_fixed_bytes(smaller_full.workspace) == fixed_workspace);
    // When neither topology fits full coverage, the smaller real working set
    // still preserves more experts; holding the larger promise is needless loss.
    const uint64_t partial_host = immutable + fixed_workspace + 30 * GiB + 8 * GiB;
    const auto larger_missing = admit_startup_workspace(derived, partial_host, immutable,
        50 * GiB, 5 * GiB, StartupWorkspacePreference::floor_only);
    const auto fewer_missing = admit_startup_workspace(smaller_topology, partial_host, immutable,
        50 * GiB, 5 * GiB, StartupWorkspacePreference::floor_only);
    assert(larger_missing.baseline.partial && fewer_missing.baseline.partial);
    assert(larger_missing.baseline.resident_limit == 28 * GiB);
    assert(fewer_missing.baseline.resident_limit == 30 * GiB);
    // The original floor cannot fit even the minimum layer, while the smaller
    // topology safely admits it without relaxing immutable/host reservations.
    const auto minimum_only = admit_startup_workspace(smaller_topology,
        immutable + fixed_workspace + 8 * GiB + 5 * GiB, immutable,
        50 * GiB, 5 * GiB, StartupWorkspacePreference::floor_only);
    assert(minimum_only.baseline.partial && minimum_only.baseline.resident_limit == 5 * GiB);
    const auto legacy_floor = admit_startup_workspace(
        with_mtp, immutable + fixed_workspace + 50 * GiB + 20 * GiB,
        immutable, 50 * GiB, 5 * GiB, StartupWorkspacePreference::floor_only);
    assert(legacy_floor.workspace.execution == 16 * GiB);
    for (const auto &selected : {floor_full.workspace, floor_partial.workspace,
                                 legacy_floor.workspace}) {
        assert(startup_workspace_fixed_bytes(selected) == fixed_workspace);
        assert(selected.paged_persistent == with_mtp.paged_persistent);
        assert(selected.checkpoint_state == with_mtp.checkpoint_state);
        assert(selected.transport == with_mtp.transport);
        assert(selected.mtp_workspace == with_mtp.mtp_workspace);
        assert(selected.shared_mtp_weights == with_mtp.shared_mtp_weights);
        assert(selected.capacity == fixed_workspace + selected.execution);
    }
    const auto larger = with_derived_execution_workspace(serial, {true, 18 * GiB});
    assert(larger.execution_floor == 18 * GiB && larger.preferred_execution == 18 * GiB);
    const auto rejects = [](const auto &operation) {
        bool rejected = false;
        try { operation(); } catch (const std::exception &) { rejected = true; }
        assert(rejected);
    };
    rejects([&] { (void)with_derived_execution_workspace(serial, {false, 10 * GiB}); });
    rejects([&] { (void)with_derived_execution_workspace(serial, {true, 0}); });
    rejects([&] { (void)admit_startup_workspace(derived, 0, immutable, 50 * GiB, 5 * GiB); });
    rejects([&] { (void)admit_startup_workspace(derived,
        immutable + fixed_workspace + 14 * GiB, immutable, 50 * GiB, 5 * GiB); });
    rejects([&] { (void)admit_startup_workspace(derived, UINT64_MAX, UINT64_MAX,
                                               50 * GiB, 5 * GiB); });
    auto overflowing = serial;
    overflowing.mtp_workspace = UINT64_MAX;
    overflowing.transport = 1;
    rejects([&] { (void)startup_workspace_fixed_bytes(overflowing); });
    rejects([&] { (void)with_derived_execution_workspace(concurrent, {true, UINT64_MAX}); });
    auto forged_legacy = serial;
    forged_legacy.execution_floor = 10 * GiB;
    rejects([&] { (void)admit_startup_workspace(forged_legacy, 100 * GiB, 0,
                                               50 * GiB, 5 * GiB); });
    rejects([&] { (void)workspace_align(1, 0); });
    std::printf(
        "workspace capacity=%llu paged=%llu checkpoint=%llu transport=%llu\n",
        (unsigned long long)concurrent.capacity, (unsigned long long)concurrent.paged_persistent,
        (unsigned long long)concurrent.checkpoint_state, (unsigned long long)concurrent.transport);
}
