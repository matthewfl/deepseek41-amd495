// CPU-only ownership control test; no cache/graph/GPU allocation or admission.
#include "deepseek4/adaptive_prefill_stager.h"
#include <array>
#include <cassert>
#include <cstdio>
using namespace luce::common;
int main() {
    auto metadata=PinnedOwnerPool::create();
    auto bank=MandatoryWorkspaceBank::create_pinned(metadata,1u<<20);
    bank->set_coverage(MandatoryWorkspaceBank::Required);
    auto opaque=bank->try_reserve_opaque(4096);
    assert(opaque);
    auto root=pinned_shared_owner<AdaptivePrefillGeneration>(metadata,bank,bank->try_begin_stager());
    const auto generation=bank->snapshot().stager_generation;
    assert(generation&&!bank->try_begin_stager());
    std::array<std::shared_ptr<AdaptivePrefillGeneration>,4> members;
    std::array<MandatoryWorkspaceBank::Ticket,4> children;
    for(size_t i=0;i<members.size();++i) {
        members[i]=root;
        children[i]=bank->try_acquire_stager(members[i]->permit,4096);
        assert(children[i]&&bank->snapshot().stager_generation==generation);
    }
    root.reset();
    for(auto &member:members)member.reset();
    // Cancelled asynchronous payloads still prevent both a serial stager and
    // another cohort generation from admission until their actual tickets end.
    assert(bank->snapshot().stager_generation==generation&&!bank->try_begin_stager());
    for(auto &child:children)child.reset();
    assert(bank->snapshot().stager_generation==0);
    auto serial=bank->try_begin_stager();assert(serial);
    assert(bank->snapshot().stager_generation!=generation);
    serial.reset();assert(bank->snapshot().stager_generation==0);
    AdaptivePrefillCohortAdmission weights;
    weights.admitted_prefill_cohort_members=4;
    weights.admitted_prefill_cohort_history=131072;
    weights.admitted_prefill_cohort_member_rows=512;
    int32_t token=0;std::array<AdaptivePrefillCohortRequest,4> requests;
    for(size_t i=0;i<4;++i)requests[i]={i+1,i+1,int(i),131071,0,&token};
    assert(!adaptive_prefill_cohort_eligible(weights,requests.data(),1));
    assert(!adaptive_prefill_cohort_eligible(weights,requests.data(),3));
    assert(adaptive_prefill_cohort_eligible(weights,requests.data(),4));
    for(uint32_t rows:{512u,1024u,2048u}){weights.admitted_prefill_cohort_member_rows=rows;
        assert(adaptive_prefill_cohort_eligible(weights,requests.data(),4));}
    for(uint32_t rows:{0u,511u,768u,1025u,4096u}){weights.admitted_prefill_cohort_member_rows=rows;
        assert(!adaptive_prefill_cohort_eligible(weights,requests.data(),4));}
    weights.admitted_prefill_cohort_member_rows=512;
    requests[3].prefix=65535;
    assert(!adaptive_prefill_cohort_eligible(weights,requests.data(),4));
    requests[3].prefix=131071;weights.admitted_prefill_cohort_members=0;
    assert(!adaptive_prefill_cohort_eligible(weights,requests.data(),4));
    puts("PASS one shared generation / four children / async cancellation / serial exclusion; 1/3-member and unequal/unadmitted fallback predicates");
}
