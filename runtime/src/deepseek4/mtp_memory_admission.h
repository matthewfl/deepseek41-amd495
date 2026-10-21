#pragma once
#include <cstdint>
#include "paged_mtp_memory_plan.h"
#include <limits>
#include <stdexcept>
namespace luce::deepseek4 {
struct StartupMtpReservation { bool requested = false; };
inline uint64_t mtp_startup_reserve(bool requested) {
    return requested ? (8ull << 30) : 0;
}
// Paged weights have one metadata-derived immutable charge, independent of
// slots. Slot state and serialized round/rollback owners are in the workspace
// bank; do not add them again to this permanent bucket or multiply weights.
inline uint64_t mtp_startup_reserve(const PagedMtpMemoryPlan &plan) {
    if(!plan.shared_weights)throw std::invalid_argument("unplanned paged MTP weight reservation");
    return plan.shared_weights;
}
// MemAvailable already excludes materialized bank storage. Only that measured
// physical charge earns credit, never unused leases, receipts or capacity.
inline uint64_t mtp_unallocated_workspace(uint64_t capacity,uint64_t physical) {
    if(physical>capacity)throw std::logic_error("MTP workspace physical charge exceeds capacity");
    return capacity-physical;
}
inline uint64_t mtp_additional_admission(uint64_t allocation,uint64_t host_guard,uint64_t unallocated_workspace) {
    if(host_guard>UINT64_MAX-allocation || unallocated_workspace>UINT64_MAX-allocation-host_guard)
        throw std::overflow_error("MTP physical admission overflow");
    return allocation+host_guard+unallocated_workspace;
}
}

namespace luce::deepseek4 {
inline uint64_t mtp_materialization_deficit(uint64_t available, uint64_t future_draft,
                                           uint64_t workspace, uint64_t host_guard) {
    const auto required = mtp_additional_admission(future_draft, host_guard, workspace);
    return available < required ? required - available : 0;
}
}
