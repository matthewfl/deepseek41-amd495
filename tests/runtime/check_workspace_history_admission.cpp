#include "deepseek4/adaptive_prefill_policy.h"
#include "deepseek4/request_workspace_readiness.h"
#include <cassert>
#include <cstdio>
#include <random>
using namespace luce::common;
int main() {
    Ds41WorkspaceForecastOwner owner;
    assert(owner.select(2,10));
    assert(!owner.select(2,10)); // Repeated metadata polls retain one promise.
    assert(owner.matches(2,10));
    assert(owner.select(2,11)); // Same slot is a new request generation.
    assert(!owner.matches(2,10) && owner.matches(2,11));
    assert(owner.select(-1,0)); // No pending full prompt cancels the promise.
    assert(!owner.matches(-1,0) && !owner.matches(2,11));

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
    // A selected cohort uses its complete demand; waiting requests are
    // partitioned separately below and never raise this cohort's requirement.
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
    SeqEngine::StepPlan planned;
    planned.decode = {{0,7},{1,9}};
    planned.prefills = {{2,1},{3,1}};
    const uint32_t histories[] = {150000,69000,150000,32};
    auto demand_for = [&](int slot) { Ds41WorkspaceDemand d; d.include(histories[slot],false); return d; };
    auto select = [&](bool transition_active) {
        return ds41_select_workspace_rows(planned,
            [&](const auto &input) { return demand_for(input.slot); },
            [&](const auto &slice) { return demand_for(slice.slot); },
            [&](const auto &d) { return !transition_active && d.history<=131072; });
    };
    const auto ready=select(false);
    assert(ready.ready.decode.size()==1 && ready.ready.decode[0].slot==1);
    assert(ready.ready.prefills.size()==1 && ready.ready.prefills[0].slot==3);
    assert(ready.deferred.decode.size()==1 && ready.deferred.decode[0].slot==0);
    assert(ready.deferred.prefills.size()==1 && ready.deferred.prefills[0].slot==2);
    assert(ready.needs_growth && ready.growth.history==150000 && ready.growth_slot==0);
    assert(planned.decode[0].token==7 && planned.decode[1].token==9);
    const auto draining=select(true);
    assert(draining.ready.decode.empty() && draining.ready.prefills.empty());
    assert(draining.growth.history==128); // One smallest operation, never global demand.
    for(int poll=0;poll<100;++poll) {
        const auto again=select(false);
        assert(again.ready.decode[0].slot==1 && again.growth.history==150000);
    }
    // A fitting candidate may precede a blocked quantum in round-robin
    // order. Repeated fitting work must not hide the bounded control turn.
    for (int blocked_slot : {0,2}) {
        for (unsigned turn=0; turn<=8; ++turn) {
            Ds41BulkWorkspaceSelection bulk;
            for (int slot=0; slot<3; ++slot) {
                Ds41WorkspaceDemand d;
                d.include(slot==blocked_slot ? 2048 : 256,false);
                bulk.consider(slot,d,slot!=blocked_slot);
            }
            assert(bulk.ready_slot==(blocked_slot==0 ? 1 : 0));
            assert(bulk.growth_slot==blocked_slot && bulk.growth.history==2048);
            assert(bulk.service_growth(false,turn==8)==(turn==8));
            assert(bulk.service_growth(true,turn==8)==(turn==8));
        }
    }
    Ds41BulkWorkspaceSelection only_blocked;
    Ds41WorkspaceDemand blocked_demand; blocked_demand.include(2048,false);
    only_blocked.consider(2,blocked_demand,false);
    assert(only_blocked.service_growth(false,false));
    assert(!only_blocked.service_growth(true,false));
    // Gathered then bulk discovery of the same request must retain row
    // recovery intent even when neither the chosen slot nor history changes.
    only_blocked.consider(2,blocked_demand,false,true);
    assert(only_blocked.growth_bulk && only_blocked.growth_slot==2);
    only_blocked.consider(2,blocked_demand,false,false);
    assert(only_blocked.growth_bulk);
    Ds41WorkspaceDemand shorter;shorter.include(1024,false);
    only_blocked.consider(1,shorter,false,false);
    assert(only_blocked.growth_slot==1 && !only_blocked.growth_bulk);
    // Optional row discovery is separate from execution readiness. Missing
    // or unfunded proofs never defer a ready decoder/bulk producer.
    Ds41BulkWorkspaceSelection upgrade;
    upgrade.consider(0,shorter,true);
    upgrade.consider(1,blocked_demand,true,true);
    upgrade.consider_upgrade(1,blocked_demand,false);
    assert(upgrade.ready_slot==0 && upgrade.growth_slot<0);
    assert(!upgrade.service_upgrade(false,true));
    upgrade.consider_upgrade(1,blocked_demand,true);
    assert(upgrade.ready_slot==0 && upgrade.growth_slot<0);
    assert(upgrade.service_upgrade(false,false));
    assert(!upgrade.service_upgrade(true,false));
    assert(upgrade.service_upgrade(true,true));
    upgrade.consider(2,shorter,false);
    assert(upgrade.service_growth(true,true));
    assert(!upgrade.service_upgrade(false,true)); // Mandatory work wins.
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
