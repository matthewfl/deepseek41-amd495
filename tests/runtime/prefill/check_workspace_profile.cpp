#include "common/qualified_workspace_profile.h"
#include "common/optional_workspace_loans.h"
#include <cassert>
#include <iostream>
using namespace luce::common;
int main(){
 QualifiedWorkspaceProfileInput input;input.native_hip_bound=input.adaptive_ds41=input.monolithic_text=true;input.opaque_reserved=size_t(1)<<30;
 auto result=qualify_workspace_profile(input);assert(result.no_receipt_profile&&result.coverage==48);
 auto pool=PinnedOwnerPool::create();OptionalWorkspaceLoans sessions(pool,1u<<20,0,1u<<20,OptionalWorkspaceLoans::Category::AdmittedPersistentSessions);
 input.optional_released_workspace=sessions.requires_workspace_drain();assert(!input.optional_released_workspace&&qualify_workspace_profile(input).coverage==48);
 OptionalWorkspaceLoans released(pool,1u<<20,0,1u<<20,OptionalWorkspaceLoans::Category::ReleasedWorkspace);
 input.optional_released_workspace=released.requires_workspace_drain();assert(!qualify_workspace_profile(input).coverage);input.optional_released_workspace=false;
 input.mtp_requested=true;assert(!qualify_workspace_profile(input).coverage);input.mtp_requested=false;
 input.mtp_live=true;assert(!qualify_workspace_profile(input).coverage);input.mtp_live=false;
 input.pflash_live=true;assert(!qualify_workspace_profile(input).coverage);input.pflash_live=false;
 input.mtp_workspace_booked=1;assert(!qualify_workspace_profile(input).coverage);input.mtp_workspace_booked=0;
 input.opaque_reserved-=1;assert(!qualify_workspace_profile(input).coverage);++input.opaque_reserved;
 input.monolithic_text=false;assert(!qualify_workspace_profile(input).coverage);input.monolithic_text=true;
 input.native_hip_bound=false;assert(!qualify_workspace_profile(input).coverage);
 std::cout<<"PASS profile noMTP/actualstate/opaque bounds; persistent-session quota allowed; released-workspace borrower denied; Stager/Decode neverasserted\n";
}
