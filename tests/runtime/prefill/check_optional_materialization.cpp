#include "deepseek4/optional_materialization_policy.h"
#include "deepseek4/mtp_memory_admission.h"
#include <cassert>
#include <iostream>
int main() {
    using namespace luce::deepseek4;
    using A=OptionalMaterializationAction;
    constexpr uint64_t GiB=1ull<<30;
    const uint64_t mtp=8*GiB, vision=4*GiB, host=8*GiB, workspace=16*GiB;
    uint64_t available=32*GiB, physical=6*GiB;
    auto action=[&](bool candidate) {
        return optional_materialization_action(
            mtp_materialization_deficit(available,mtp+vision,workspace,host),physical,candidate);
    };
    assert(action(true)==A::retire_optional);
    // Descriptor demotion and a pending worker release confer no RAM credit.
    assert(action(false)==A::wait_for_release);
    physical-=2*GiB; // Even a physical budget refund needs fresh host telemetry.
    assert(action(true)==A::retire_optional);
    available+=2*GiB;
    assert(action(true)==A::retire_optional);
    physical-=2*GiB;available+=2*GiB;
    assert(action(true)==A::admitted); // Preserve remaining hot payload.
    available=32*GiB;physical=0;
    assert(action(false)==A::reclaim_baseline);
    available=36*GiB;
    assert(action(false)==A::admitted);
    assert(mtp==8*GiB && host==8*GiB && workspace==16*GiB);
    std::cout<<"PASS optional-first retirement requires fresh physical admission and preserves draft/host/workspace promises\n";
}
