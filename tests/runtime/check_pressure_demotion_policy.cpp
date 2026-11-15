#include "deepseek4/pressure_demotion_policy.h"
#include <cassert>
#include <map>
#include <set>
#include <vector>
using namespace luce::deepseek4;
int main() {
    // A persistent PSI sample is one unpaid target, not a new batch each poll.
    uint64_t queued=0;unsigned victims=0;
    for(unsigned poll=0;poll<100;++poll) {
        auto gap=pressure_reclaim_gap(100,queued,0);
        while(gap) {queued+=25;++victims;gap=pressure_reclaim_gap(100,queued,0);}
    }
    assert(victims==4 && queued==100);
    assert(pressure_reclaim_gap(160,queued,0)==60);
    assert(pressure_reclaim_gap(40,queued,0)==0);
    assert(pressure_reclaim_gap(UINT64_MAX,UINT64_MAX-10,25)==0);
    // Publication does not retire old storage held by a graph/catalog proof.
    auto freed=std::make_shared<std::atomic<bool>>(false);
    std::vector<PendingPressureRetirement> retiring{{freed,100}};
    for(unsigned poll=0;poll<100;++poll)
        assert(pressure_reclaim_gap(100,0,pending_pressure_retirement_bytes(retiring))==0);
    assert(retiring.size()==1); // Failed/deferred physical free is still unpaid.
    freed->store(true,std::memory_order_release);
    assert(pending_pressure_retirement_bytes(retiring)==0 && retiring.empty());
    // Current physical samples already see the completed free. Never retain
    // it as future reclaim credit, or feed it to the physical bank ledger.
    assert(pressure_reclaim_gap(0,0,pending_pressure_retirement_bytes(retiring))==0);
    std::set<int> pending{1,2,3,4,5};
    std::map<int,uint64_t> pressure{{1,7},{2,9},{3,11},{4,13}};
    pressure.erase(3); // Explicit/manual intent takes ownership of the same key.
    std::set<int> running{1},ready{4},pair{2};
    unsigned cancelled=0;
    cancel_recovered_pressure_demotions(pressure,[&](int key){return pair.count(key);},[&](int key){
        pending.erase(key);running.erase(key);ready.erase(key);++cancelled;
    });
    assert(cancelled==2 && pressure.size()==1 && pressure.count(2));
    assert((pending==std::set<int>{2,3,5})); // pair, overlapping manual, unrelated victim
    assert(running.empty() && ready.empty());
    // Removing a running intent invalidates the captured expected version.
    assert(!pressure.count(1));
}
