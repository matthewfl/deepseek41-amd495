#include "deepseek4/adaptive_prefill_policy.h"
#include <cassert>
#include <cstdio>
#include <random>
using namespace luce::common;
int main() {
    // 150K reproduction: the old bank is already 129MB over physical room.
    // Saturating that deficit to zero incorrectly admits unchanged profiles.
    constexpr uint64_t MiB=uint64_t(1)<<20;
    assert(!ds41_workspace_profile_fits(14000*MiB,14000*MiB,0,129*MiB,18*MiB));
    assert(!ds41_workspace_profile_fits(14050*MiB,14000*MiB,0,129*MiB,18*MiB));
    assert(ds41_workspace_profile_fits(11000*MiB,14000*MiB,0,129*MiB,18*MiB));
    assert(ds41_workspace_profile_fits(14050*MiB,14000*MiB,100*MiB,0,0));
    assert(!ds41_workspace_profile_fits(14050*MiB,14000*MiB,0,0,18*MiB));
    assert(!ds41_workspace_profile_fits(0,0,0,UINT64_MAX,0));
    // Exhausted profiles are distinct from a pending proof/retirement: the
    // scheduler can keep another committed-profile request runnable.
    assert(WorkspaceReadiness::profile_exhausted!=WorkspaceReadiness::memory_pressure);
    // Pi stalled here: geometric growth asks for 262144 although the
    // request needs only 133738. A valid smaller profile must be considered.
    auto candidates = ds41_workspace_history_candidates(133738, 131072, 460800);
    bool admitted = false;
    for (auto history : candidates) if (history <= 147456) admitted = true;
    assert(admitted);
    assert(candidates.front() == 262144);
    assert(candidates.back() >= 133738 && candidates.back() <= 141930);
    assert(ds41_workspace_retry_history(133738,262144,128,1999)==0);
    assert(ds41_workspace_retry_history(133738,262144,256,2000)==0);
    assert(ds41_workspace_retry_history(133738,262144,128,2000)==139264);
    assert(ds41_workspace_retry_history(133738,139264,128,2000)==0);
    assert(ds41_workspace_retry_history(262144,262144,128,2000)==0);
    // All calls into a shared workspace transition must carry the complete
    // live demand, not the current scheduler slice's shorter decoder alone.
    Ds41WorkspaceDemand demand;
    demand.include(132781, false);
    demand.include(42378, false);
    assert(demand.history == 132781);
    assert(ds41_workspace_retry_history(demand.history,139264,128,2000)==0);
    demand.include(141000, true);
    demand.include(1000, false);
    assert(demand.history==141000 && demand.images);
    // Rebuild each scheduler slice so cancellation drops obsolete demand.
    demand = {};
    demand.include(42378,false);
    assert(demand.history==42378 && !demand.images);
    std::mt19937 rng(20261113);
    for (int i=0;i<10000;++i) {
        uint32_t maximum=128+rng()%460673;
        uint32_t current=1+rng()%maximum, required=1+rng()%maximum;
        auto values=ds41_workspace_history_candidates(required,current,maximum);
        for(auto history:values) assert(history>=required && history<=maximum);
        assert(values.size()<=2);
        if(required>current) assert(values.back()<=std::min<uint64_t>(maximum,uint64_t(required)+8191));
        else assert(values.size()==1 && values.front()>=current);
        Ds41WorkspaceDemand forward, reverse;
        uint32_t live[4]; bool image[4];
        for (int slot=0;slot<4;++slot) {
            live[slot]=1+rng()%maximum;
            image[slot]=(rng()%8)==0;
            forward.include(live[slot],image[slot]);
        }
        for (int slot=3;slot>=0;--slot) reverse.include(live[slot],image[slot]);
        assert(forward.history==reverse.history && forward.images==reverse.images);
        for (auto history:live) assert(forward.history>=history);
        auto retry=ds41_workspace_retry_history(forward.history,maximum,128,2000);
        assert(!retry || retry>=forward.history);
    }
    bool rejected=false;
    try { ds41_workspace_history_candidates(460801,131072,460800); }
    catch(const std::out_of_range&) { rejected=true; }
    assert(rejected);
    std::puts("PASS workspace growth admits requested history without requiring geometric spare capacity");
}
