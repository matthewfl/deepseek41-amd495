#pragma once
#include "vision_workspace_policy.h"
#include <cstddef>
#include <cstdint>
namespace luce::common {
// Inputs are latched backend/model state, never a fresh environment lookup.
// Native AR and metadata-planned paged MTP close distinct ownership domains.
// Permanent separately admitted session/MTP weights are not workspace receipts.
struct QualifiedWorkspaceProfileInput {
    bool native_hip_bound = false, adaptive_ds41 = false, monolithic_local = false;
    // Encoder allocations or an in-flight load, never model capability alone.
    bool vision_owners_live = false;
    size_t admitted_vision_workspace = 0;
    bool mtp_requested = false, mtp_live = false, pflash_live = false;
    size_t admitted_paged_mtp_workspace = 0;
    bool optional_released_workspace = false;
    size_t mtp_workspace_booked = 0, opaque_reserved = 0;
};
struct QualifiedWorkspaceProfile {
    uint32_t coverage = 0;
    const char *reason = "unqualified native workspace profile";
    bool no_receipt_profile = false;
};
inline QualifiedWorkspaceProfile
qualify_workspace_profile(const QualifiedWorkspaceProfileInput &i) noexcept {
    if (!i.native_hip_bound || !i.adaptive_ds41 || !i.monolithic_local)
        return {0, "requires bound native HIP adaptive DS4.1 monolithic local model", false};
    if (i.vision_owners_live && i.admitted_vision_workspace < DS41_VISION_WORKSPACE_BYTES)
        return {0, "image owners require a complete admitted encoder workspace", false};
    if (i.pflash_live)
        return {0, "PFlash scratch transfer is not qualified", false};
    if ((i.mtp_requested || i.mtp_live) && !i.admitted_paged_mtp_workspace)
        return {0, "MTP requires a complete admitted paged ownership plan", false};
    if (i.optional_released_workspace || i.mtp_workspace_booked)
        return {0, "released-workspace borrower is active or attachable", false};
    if (i.opaque_reserved < (size_t(1) << 30))
        return {0, "opaque platform reservation below audited 1GiB bound", false};
    if (i.mtp_requested || i.mtp_live) {
        // Weights remain a separate immutable promise. All mutable paged target,
        // drafter, sampler and rollback payloads are inside the planned bank;
        // the injected verifier never borrows the dense rollback receipt domain.
        return {16u | 32u, "native planned paged MTP: bounded owners; opaque platform bounded",
                false};
    }
    // Required bit values are deliberately explicit to keep this pure CPU
    // policy independent of the allocator implementation and owner-pool API.
    return {16u | 32u,
            "native AR: no workspace-receipt borrowers; opaque platform bounded", true};
}
} // namespace luce::common
