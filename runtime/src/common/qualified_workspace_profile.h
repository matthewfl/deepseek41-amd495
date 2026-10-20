#pragma once
#include <cstddef>
#include <cstdint>
namespace luce::common {
// Inputs are latched backend/model state, never a fresh environment lookup.
// Only the audited native text-only AR profile closes the receipt/platform
// domains. Permanent separately admitted session/MTP buckets are not receipts.
struct QualifiedWorkspaceProfileInput {
    bool native_hip_bound = false, adaptive_ds41 = false, monolithic_text = false;
    bool mtp_requested = false, mtp_live = false, pflash_live = false;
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
    if (!i.native_hip_bound || !i.adaptive_ds41 || !i.monolithic_text)
        return {0, "requires bound native HIP adaptive DS4.1 text-only monolithic model", false};
    if (i.mtp_requested || i.mtp_live || i.pflash_live)
        return {0, "MTP/PFlash scratch transfer is not qualified in the no-receipt profile", false};
    if (i.optional_released_workspace || i.mtp_workspace_booked)
        return {0, "released-workspace borrower is active or attachable", false};
    if (i.opaque_reserved < (size_t(1) << 30))
        return {0, "opaque platform reservation below audited 1GiB bound", false};
    // Required bit values are deliberately explicit to keep this pure CPU
    // policy independent of the allocator implementation and owner-pool API.
    return {16u | 32u,
            "native text-only AR: no workspace-receipt borrowers; opaque platform bounded", true};
}
} // namespace luce::common
