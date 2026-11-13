// CPU-only ownership control test; no cache/graph/GPU allocation or admission.
#include "deepseek4/adaptive_prefill_stager.h"
#include "deepseek4/deepseek4_prefill_owners.h"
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
    // Reservation algebra only: the producer supplies the actual context
    // capacity; this fixture does not substitute for graph metadata sizing.
    for(size_t rows:{512u,1024u,2048u}) {
        const size_t attention=(48u<<20)+rows*(32u<<10);
        const size_t other=83u<<20;
        for(size_t count=1;count<=4;++count) {
            const auto bytes=prefill_cohort_member_metadata_bytes(attention+other,attention,count);
            assert(bytes==attention+other*count);
            assert((attention+other)*count-bytes==(count-1)*attention);
        }
        if(rows==2048)assert(attention*3==(336u<<20));
    }
    for(size_t count:{0u,5u}) {
        bool rejected=false;try{(void)prefill_cohort_member_metadata_bytes(10,5,count);}
        catch(const std::invalid_argument&){rejected=true;}assert(rejected);
    }
    bool bad_split=false;try{(void)prefill_cohort_member_metadata_bytes(10,11,4);}
    catch(const std::invalid_argument&){bad_split=true;}assert(bad_split);
    bool overflow=false;try{(void)prefill_cohort_member_metadata_bytes(SIZE_MAX,1,4);}
    catch(const std::overflow_error&){overflow=true;}assert(overflow);
    AdaptivePrefillCohortAdmission weights;
    weights.admitted_prefill_cohort_members=4;
    weights.admitted_prefill_cohort_history=131072;
    weights.admitted_prefill_cohort_member_rows=512;
    int32_t token=0;std::array<AdaptivePrefillCohortRequest,4> requests;
    for(size_t i=0;i<4;++i)requests[i]={i+1,i+1,int(i),131071,0,&token};
    for(int profile=0;profile<3;++profile) {
        requests[0].serving_profile=ServingProfile(profile);
        assert(adaptive_prefill_cohort_eligible(weights,requests.data(),1));
    }
    requests[0].serving_profile=ServingProfile(3);
    assert(!adaptive_prefill_cohort_eligible(weights,requests.data(),1));
    requests[0].serving_profile=ServingProfile::full;
    assert(!adaptive_prefill_cohort_eligible(weights,nullptr,1));
    assert(!adaptive_prefill_cohort_eligible(weights,requests.data(),0));
    assert(!adaptive_prefill_cohort_eligible(weights,requests.data(),5));
    for(size_t count=1;count<=4;++count) {
        assert(adaptive_prefill_cohort_eligible(weights,requests.data(),count));
        weights.admitted_prefill_cohort_members=uint32_t(count-1);
        assert(!adaptive_prefill_cohort_eligible(weights,requests.data(),count));
        weights.admitted_prefill_cohort_members=4;
    }
    // Unused capacity is not a request: poisoned trailing entries must not
    // affect a singleton or smaller admitted cohort.
    const auto last=requests[3];requests[3]={};
    assert(adaptive_prefill_cohort_eligible(weights,requests.data(),3));
    assert(!adaptive_prefill_cohort_eligible(weights,requests.data(),4));
    requests[3]=last;
    for(uint32_t rows:{512u,1024u,2048u}){weights.admitted_prefill_cohort_member_rows=rows;
        for(size_t count=1;count<=4;++count)
            assert(adaptive_prefill_cohort_eligible(weights,requests.data(),count));}
    for(uint32_t rows:{0u,511u,768u,1025u,4096u}){weights.admitted_prefill_cohort_member_rows=rows;
        assert(!adaptive_prefill_cohort_eligible(weights,requests.data(),4));}
    weights.admitted_prefill_cohort_member_rows=512;
    requests[3].prefix=65535;
    assert(!adaptive_prefill_cohort_eligible(weights,requests.data(),4));
    assert(adaptive_prefill_cohort_eligible(weights,requests.data(),3));
    requests[3].prefix=131071;
    requests[1].slot=requests[0].slot;
    assert(!adaptive_prefill_cohort_eligible(weights,requests.data(),2));
    requests[1].slot=1;
    requests[1].request_hash=requests[0].request_hash;
    assert(!adaptive_prefill_cohort_eligible(weights,requests.data(),2));
    requests[1].request_hash=2;
    requests[0].prefix=131073;
    assert(!adaptive_prefill_cohort_eligible(weights,requests.data(),1));
    requests[0].prefix=131071;requests[0].checkpoint=64;
    assert(!adaptive_prefill_cohort_eligible(weights,requests.data(),1));
    requests[0].checkpoint=0;weights.admitted_prefill_cohort_members=0;
    assert(!adaptive_prefill_cohort_eligible(weights,requests.data(),4));
    puts("PASS one shared generation / four children / async cancellation / serial exclusion; 1..4-member admission / unused capacity / duplicate identity / unequal / context / checkpoint rejection");
}
