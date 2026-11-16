#pragma once
#include "ggml-backend.h"
#include "common/vision_workspace_policy.h"
#include "paged_verifier_working_set.h"
#include "mtp_graph_working_set.h"
#include "deepseek4_prefill_owners.h"
#include <map>
#include <optional>
#include <cstdint>
#include <cstddef>
#include <array>
#include <string>
#include <stdexcept>
#include <limits>
namespace luce::common {
class PreparedModelDescriptors;
class PreparedDSparkDescriptors;
// Scoped to one immutable descriptor pair/backend and startup policy. Never
// reuse across model reloads or environment/policy changes. Prefill row tiers
// do not change verifier or draft topology, so share those exact proofs.
struct StartupExecutionSizingCache {
    PreparedModelDescriptors &target;
    const PreparedDSparkDescriptors &draft;
    ggml_backend_buffer_type_t buft;
    std::map<std::pair<uint32_t, bool>, PagedVerifierWorkingSet> verifiers;
    std::optional<MtpGraphWorkingSet> mtp;
};
struct StartupExecutionWorkingSet {
    bool complete = false;
    bool image_prefill_topologies = false; // true receipt covers text and image graph owners
    std::string reason;
    uint64_t execution_floor = 0, kernel_pool_bytes = 0;
    uint64_t vision_workspace_bytes = 0;
    int maximum_prefill_rows = 0;
    uint32_t history_ceiling = 0;
    uint64_t prefill_cohort_phase_arena_bytes = 0, prefill_cohort_packed_arena_bytes = 0;
    uint32_t prefill_cohort_members = 0, prefill_cohort_history = 0, prefill_cohort_member_rows = 0;
    uint64_t prefill_native = 0, prefill_host = 0, prefill_metadata = 0;
    uint64_t shared_hc = 0, verifier = 0, mtp = 0;
    uint64_t engram_immutable = 0, opaque_platform = 0, opaque_replay = 0;
    uint32_t cohort_rows = 0, cohort_min_context = 0, cohort_max_context = 0;
    size_t cohort_topology_families = 0;
    uint64_t phase_exclusive_saved = 0;
    uint64_t prefill_resumable_native = 0;
    bool cohort_hilo_allocation_complete = false;
    uint64_t cohort_hilo_pool_request = 0, cohort_hilo_pool_charge = 0;
};
// Conservative additive allowance in the SAME mandatory bank: retained
// BF16 encoder weights and bounded encoder arena/workspace. CPU image staging
// remains under the existing host guard.
// No phase-exclusive credit and no second external physical promise.
inline void add_startup_vision_workspace(StartupExecutionWorkingSet &result, bool images) {
    if (!images) return;
    constexpr uint64_t bytes = DS41_VISION_WORKSPACE_BYTES;
    if (result.vision_workspace_bytes || result.execution_floor > std::numeric_limits<uint64_t>::max()-bytes)
        throw std::overflow_error("duplicate or overflowing vision execution allowance");
    result.vision_workspace_bytes = bytes;
    result.execution_floor += bytes;
}
// Startup/initial physical readmission only: callers prove that no encoder
// owns weights, a graph, or an in-flight allocation. Runtime operating proofs
// must retain this allowance until their live-owner phase check removes it.
inline void omit_absent_startup_encoder(StartupExecutionWorkingSet &result, bool encoder_absent) {
    if (!encoder_absent || result.image_prefill_topologies) return;
    const auto bytes=result.vision_workspace_bytes;
    if (bytes>result.execution_floor)
        throw std::logic_error("startup encoder allowance exceeds execution floor");
    result.execution_floor-=bytes;
    result.vision_workspace_bytes=0;
}
// Authenticated, payload-free normal DS4.1/DSpark execution ownership.
// Canonical paged KV, checkpoints, session windows/target rollback and immutable
// target/draft weights are separate startup-plan buckets. Extra graph-cache
// capacity is optional. The opaque platform allowance is reserved, not free.
StartupExecutionWorkingSet size_startup_execution_working_set(
    PreparedModelDescriptors &, const PreparedDSparkDescriptors &,
    ggml_backend_buffer_type_t, int maximum_prefill_rows = 4096);
StartupExecutionWorkingSet size_startup_execution_working_set(
    PreparedModelDescriptors &, const PreparedDSparkDescriptors &,
    ggml_backend_buffer_type_t, int maximum_prefill_rows, bool preserve_concurrent_captures,
    uint32_t history_ceiling = 0, StartupExecutionSizingCache *cache = nullptr,
    bool include_image_topologies = true,
    // Optional exact serial-text quantum. This produces an interval-scoped
    // receipt only; callers must never publish it as a broad row/history proof.
    const DeepSeek4PrefillOwnerRequest *exact_interval = nullptr,
    DeepSeek4PrefillOwnerPlan *interval_receipt = nullptr);
StartupExecutionWorkingSet size_startup_cohort_execution_working_set(
    PreparedModelDescriptors &, const PreparedDSparkDescriptors &,
    ggml_backend_buffer_type_t);
// Complete conservative AR prefill + full gathered-fallback coexistence.
// No draft owners or phase-exclusive credits. Requested chunk must be proven.
StartupExecutionWorkingSet size_startup_ar_execution_working_set(
    PreparedModelDescriptors &, ggml_backend_buffer_type_t, int requested_prefill_rows);
// Diagnostic complete allocation producer; enabling the coordinator remains a
// separate runtime decision requiring this generation/child-retirement fence.
struct StartupPrefillCohortWorkingSet {
    StartupExecutionWorkingSet execution;
    uint64_t cohort_prefill_bytes = 0, ordinary_prefill_bytes = 0;
    uint64_t cohort_native = 0, cohort_host = 0, cohort_metadata = 0;
    uint64_t packed_ffn = 0, serial_attention = 0;
    uint64_t histories_and_selections = 0, retained_boundary = 0;
    size_t packed_graph_nodes = 0;
    int members = 0, history_ceiling = 0, member_rows = 0;
    bool requires_generation_retirement_fence = true;
};
StartupPrefillCohortWorkingSet size_startup_prefill_cohort_working_set(
    PreparedModelDescriptors &, ggml_backend_buffer_type_t, int member_rows = 512);
// Kernel-only policy inside the existing execution bank. No execution floor,
// baseline credit, draft artifact, or MTP owner is introduced by this result.
struct ArKernelPoolWorkingSet {
    bool complete = false;
    std::string reason;
    uint64_t kernel_pool_bytes = 0;
    int maximum_prefill_rows = 0;
};
ArKernelPoolWorkingSet size_ar_kernel_pool_working_set(
    PreparedModelDescriptors &, ggml_backend_buffer_type_t);
// Ordered largest first; each authenticated producer is sized exactly once.
// Text-only tiers require the initial startup contract: no live encoder owner.
// The standalone runtime operating proof deliberately does not omit one.
using StartupExecutionTiers = std::array<StartupExecutionWorkingSet, 3>;
StartupExecutionTiers size_startup_execution_tiers(
    PreparedModelDescriptors &, const PreparedDSparkDescriptors &, ggml_backend_buffer_type_t,
    uint32_t history_ceiling = 0, int requested_prefill_rows = 4096,
    bool include_image_topologies = true);
} // namespace luce::common
