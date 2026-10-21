#include "common/vmm_baseline_catalog.h"
#include <atomic>
#include <cassert>
#include <future>
#include <iostream>
using namespace luce::common;
template<class F> void await(F &&predicate) {
    const auto end = std::chrono::steady_clock::now()+std::chrono::seconds(5);
    while (!predicate()) {
        assert(std::chrono::steady_clock::now() < end);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
}
int main() {
    assert(hipSetDevice(0) == hipSuccess);
    auto pool = PinnedOwnerPool::create(4u<<20);
    auto arena = std::make_shared<VmmExpertArena>(0, 4, 1,
        std::array<size_t,3>{2u<<20,2u<<20,2u<<20}, true, pool);
    PinnedExpertBudget budget(arena->group_bytes()*4);
    std::atomic<bool> fail{false};
    auto load = [&](int, size_t group) {
        assert(hipSetDevice(0) == hipSuccess);
        if (fail.load()) throw std::runtime_error("fixture source failure");
        return arena->load(budget, group, [](size_t, void *data, size_t size) {
            assert(hipMemset(data, 7, size) == hipSuccess);
        });
    };
    auto catalog = VmmBaselineCatalog::create_pinned(pool, load);
    for (size_t i=0; i<4; ++i) catalog->adopt(0, i, load(0, i));
    catalog->start();
    // Evict without permitting broad recovery, exactly as sustained pressure
    // would. Demand must restore only the needed group despite recovery=false.
    catalog->request_severe_reclaim(arena->group_bytes()*3);
    catalog->grant_reclaim_after_drain();
    await([&]{return catalog->poll_status().missing_groups == 3;});
    auto leases = catalog->acquire_groups({{0,0},{0,0}});
    assert(leases.size()==2 && leases[0] == leases[1] && leases[0]->resident());
    assert(catalog->poll_status().missing_groups==2 && !catalog->ready());
    auto duplicate = catalog->acquire_groups({{0,0}});
    catalog->request_severe_reclaim(arena->group_bytes());
    catalog->grant_reclaim_after_drain();
    await([&]{return catalog->poll_status().missing_groups==3;});
    assert(catalog->group_lease(0,0)); // strong GPU lease protected this group
    bool cancelled=false;
    try { catalog->acquire_groups({{0,1}}, []{return true;}); }
    catch (const std::runtime_error &) {cancelled=true;}
    assert(cancelled);
    leases.clear(); duplicate.clear();
    fail=true;
    auto pending = std::async(std::launch::async, [&]{
        try { catalog->acquire_groups({{0,2}}); return false; }
        catch (const std::runtime_error &) {return true;}
    });
    assert(pending.wait_for(std::chrono::seconds(5))==std::future_status::ready);
    assert(pending.get());
    catalog->shutdown();
    std::cout << "PASS demanded-only restore, duplicate leases, cancellation and source failure wakeup\n";
}
