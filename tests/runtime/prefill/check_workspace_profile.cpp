#include "common/optional_workspace_loans.h"
#include "common/qualified_workspace_profile.h"
#include "deepseek4/paged_mtp_memory_plan.h"
#include <cassert>
#include <iostream>
using namespace luce::common;
int main() {
    QualifiedWorkspaceProfileInput input;
    input.native_hip_bound = input.adaptive_ds41 = input.monolithic_local = true;
    input.opaque_reserved = size_t(1) << 30;
    auto result = qualify_workspace_profile(input);
    assert(result.no_receipt_profile && result.coverage == 48);
    input.vision_owners_live = true;
    assert(!qualify_workspace_profile(input).coverage);
    input.admitted_vision_workspace = DS41_VISION_WORKSPACE_BYTES;
    assert(qualify_workspace_profile(input).coverage == 48);
    input.admitted_vision_workspace -= 1;
    assert(!qualify_workspace_profile(input).coverage);
    input.vision_owners_live = false;
    auto pool = PinnedOwnerPool::create();
    OptionalWorkspaceLoans sessions(pool, 1u << 20, 0, 1u << 20,
                                    OptionalWorkspaceLoans::Category::AdmittedPersistentSessions);
    input.optional_released_workspace = sessions.requires_workspace_drain();
    assert(!input.optional_released_workspace && qualify_workspace_profile(input).coverage == 48);
    OptionalWorkspaceLoans released(pool, 1u << 20, 0, 1u << 20,
                                    OptionalWorkspaceLoans::Category::ReleasedWorkspace);
    input.optional_released_workspace = released.requires_workspace_drain();
    assert(!qualify_workspace_profile(input).coverage);
    input.optional_released_workspace = false;
    input.mtp_requested = true;
    assert(!qualify_workspace_profile(input).coverage);
    input.mtp_requested = false;
    input.mtp_live = true;
    assert(!qualify_workspace_profile(input).coverage);
    input.mtp_live = false;
    input.pflash_live = true;
    assert(!qualify_workspace_profile(input).coverage);
    input.pflash_live = false;
    luce::deepseek4::PagedMtpMemoryGeometry geometry;
    bool incomplete = false;
    try {
        luce::deepseek4::plan_paged_mtp_memory(geometry);
    } catch (const std::invalid_argument &) {
        incomplete = true;
    }
    assert(incomplete);
    geometry.slots = 2;
    geometry.embedding = 5120;
    geometry.capture_layers = 3;
    geometry.verify_rows = 5;
    geometry.target_hc = 4;
    geometry.draft_block = 5;
    geometry.vocabulary = 129280;
    geometry.max_context = 65536;
    geometry.projected = {512, 128, 3};
    geometry.shared_weight_bytes = 1;
    geometry.shared_round_scratch_bytes = 5 * 3 * 5120 * 4;
    geometry.shared_target_rollback_bytes = 1;
    const auto complete_plan = luce::deepseek4::plan_paged_mtp_memory(geometry);
    input.admitted_paged_mtp_workspace = complete_plan.workspace_bytes;
    input.mtp_requested = true;
    result = qualify_workspace_profile(input);
    assert(result.coverage == 48 && !result.no_receipt_profile);
    input.mtp_live = true;
    assert(qualify_workspace_profile(input).coverage == 48);
    input.optional_released_workspace = true;
    assert(!qualify_workspace_profile(input).coverage);
    input.optional_released_workspace = false;
    input.mtp_workspace_booked = 1;
    assert(!qualify_workspace_profile(input).coverage);
    input.mtp_workspace_booked = 0;
    input.opaque_reserved -= 1;
    assert(!qualify_workspace_profile(input).coverage);
    ++input.opaque_reserved;
    input.pflash_live = true;
    assert(!qualify_workspace_profile(input).coverage);
    input.pflash_live = false;
    input.mtp_requested = input.mtp_live = false;
    input.admitted_paged_mtp_workspace = false;
    input.mtp_workspace_booked = 1;
    assert(!qualify_workspace_profile(input).coverage);
    input.mtp_workspace_booked = 0;
    input.opaque_reserved -= 1;
    assert(!qualify_workspace_profile(input).coverage);
    ++input.opaque_reserved;
    input.monolithic_local = false;
    assert(!qualify_workspace_profile(input).coverage);
    input.monolithic_local = true;
    input.native_hip_bound = false;
    assert(!qualify_workspace_profile(input).coverage);
    std::cout << "PASS distinct AR/planned-paged-MTP profiles; unplanned MTP, borrowers and opaque "
                 "deficits denied\n";
}
