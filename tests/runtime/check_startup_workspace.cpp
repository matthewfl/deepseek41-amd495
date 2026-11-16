#include "deepseek4/startup_execution_profile.h"
#include "deepseek4/startup_physical_readmission.h"
#include "deepseek4/startup_workspace_plan.h"
#include "deepseek4/paged_workspace_admission.h"
#include "deepseek4/mtp_memory_admission.h"
#include <cassert>
#include <cstdio>
using namespace luce::common;
using namespace luce::deepseek4;
int main() {
    // Raw receipts survive pool transitions; only owner-side effective copies
    // replace the kernel component. Growth and pressure shrink are symmetric.
    assert(execution_floor_with_kernel_pool(1000,300,700)==1400);
    assert(execution_floor_with_kernel_pool(1000,300,300)==1000);
    assert(execution_floor_with_kernel_pool(1400,700,300)==1000);
    bool invalid_pool=false,overflow_pool=false;
    try{(void)execution_floor_with_kernel_pool(299,300,700);}
    catch(const std::invalid_argument&){invalid_pool=true;}
    try{(void)execution_floor_with_kernel_pool(UINT64_MAX,0,1);}
    catch(const std::overflow_error&){overflow_pool=true;}
    assert(invalid_pool && overflow_pool);

    assert(typed_startup_execution_profile(2,4096));
    assert(typed_startup_execution_profile(2,73728));
    assert(typed_startup_execution_profile(4,401408));
    for (unsigned slots : {1u,2u,3u,4u})
        for (unsigned context : {128u,4096u,73728u,131072u,401407u,401408u,401409u,460800u,524288u})
            assert(typed_startup_execution_profile(slots,context));
    for (auto [slots, context] : {std::pair{0u,460800u}, {5u,73728u},
            {2u,127u}, {4u,524289u}})
        assert(!typed_startup_execution_profile(slots,context));
    std::vector<DeepSeek4LayerGeometry> layers;
    for (int i = 0; i < 40; ++i) {
        const bool source = i == 2 || i == 8 || i == 14 || i == 20;
        layers.push_back(deepseek4_layer_geometry_from_ratio(i < 2    ? 0
                                                             : i < 20 ? 2
                                                                      : 1,
                                                             512, 128, 128, source, source));
    }
    // Loader order: candidate proofs precede selection/publication. Reading
    // the output field here used to silently retain the entire configured pool.
    struct Candidate {bool complete;uint32_t history_ceiling;};
    std::array<Candidate,3> candidates{{{true,8192},{true,8192},{true,8192}}};
    uint32_t unselected_output_history=0;
    assert(unselected_output_history==0);
    const auto initial_history=startup_paged_workspace_history(candidates,460800);
    assert(initial_history==8192);
    auto rejected_history=[&] {
        bool rejected=false;
        try{(void)startup_paged_workspace_history(candidates,460800);}
        catch(const std::invalid_argument&){rejected=true;}
        assert(rejected);
    };
    candidates[1].history_ceiling=16384;rejected_history();
    candidates[1].history_ceiling=8192;candidates[2].complete=false;rejected_history();
    candidates[2].complete=true;
    // Real serving geometry: keep all four logical streams and max context,
    // but admit the physical pool for warm history. No slot capability is lost.
    uint32_t full_blocks=0,warm_blocks=0;
    assert(plan_deepseek4_paged_pool_blocks(460800,4,0,full_blocks));
    assert(plan_deepseek4_paged_pool_blocks(initial_history,4,0,warm_blocks));
    DeepSeek4PagedCachePlan full_kv,warm_kv;
    assert(plan_deepseek4_paged_cache(512,128,4,460800,full_blocks,layers,full_kv));
    assert(plan_deepseek4_paged_cache(512,128,4,460800,warm_blocks,layers,warm_kv));
    assert(full_kv.total_persistent_bytes-warm_kv.total_persistent_bytes>5ull*1024*1024*1024);
    assert(warm_kv.slots==4 && warm_kv.max_ctx==460800);
    const auto migration=plan_paged_workspace_migration(1000,300,200,400);
    assert(migration.peak_capacity==1400 && migration.steady_capacity==1200 && migration.fixed_after==500);
    const auto shrink=plan_paged_workspace_migration(1000,500,400,100);
    assert(shrink.peak_capacity==1100 && shrink.steady_capacity==700 && shrink.fixed_after==200);
    bool invalid_migration=false,overflow_migration=false;
    try{(void)plan_paged_workspace_migration(100,50,51,1);}catch(const std::invalid_argument&){invalid_migration=true;}
    try{(void)plan_paged_workspace_migration(UINT64_MAX,50,50,1);}catch(const std::overflow_error&){overflow_migration=true;}
    assert(invalid_migration && overflow_migration);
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
    // Actual-model full401408/four-slot AR receipts. A complete proof may
    // legitimately exceed the old16GiB preference; fixed owners never shrink.
    StartupWorkspacePlan ar;
    ar.execution=ar.execution_floor=ar.preferred_execution=16*GiB;
    ar.paged_persistent=5159092224;ar.checkpoint_state=64831488;
    ar.transport=2752512;ar.replay_signature=8388608;
    const auto ar_fixed=startup_workspace_fixed_bytes(ar);
    assert(ar_fixed==5235064832);
    ar.capacity=ar_fixed+ar.execution;
    constexpr uint64_t ar2048_floor=17542787072,ar4096_floor=27385667584;
    const auto ar2048=with_derived_execution_workspace(ar,{true,ar2048_floor});
    const auto ar4096=with_derived_execution_workspace(ar,{true,ar4096_floor});
    assert(ar2048.execution==ar2048_floor&&ar2048.execution_floor==ar2048_floor);
    assert(ar2048.capacity==22777851904&&ar4096.capacity==32620732416);
    assert(startup_workspace_fixed_bytes(ar2048)==ar_fixed&&startup_workspace_fixed_bytes(ar4096)==ar_fixed);
    const uint64_t full_baseline=50*GiB,other_immutable=10*GiB;
    const uint64_t physical_budget=ar_fixed+ar2048_floor+full_baseline+other_immutable;
    const auto ar_fit=admit_startup_workspace(ar2048,physical_budget,other_immutable,
        full_baseline,full_baseline,StartupWorkspacePreference::floor_only);
    assert(!ar_fit.baseline.partial&&ar_fit.workspace.execution==ar2048_floor);
    bool ar4096_rejected=false;
    try{(void)admit_startup_workspace(ar4096,physical_budget,other_immutable,
        full_baseline,full_baseline,StartupWorkspacePreference::floor_only);}
    catch(const std::exception&){ar4096_rejected=true;}
    assert(ar4096_rejected);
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
