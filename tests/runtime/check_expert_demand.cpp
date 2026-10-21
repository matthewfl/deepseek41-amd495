#include "common/expert_demand_queue.h"
#include <array>
#include <cassert>
#include <iostream>
using namespace luce::common;
int main() {
    std::array<std::byte, 4096> storage;
    std::pmr::monotonic_buffer_resource resource(storage.data(), storage.size(),
                                               std::pmr::null_memory_resource());
    ExpertDemandQueue queue(&resource);
    queue.initialize(8);
    std::array<bool, 8> missing{};
    missing[2] = missing[4] = true;
    auto absent = [&](size_t i) { return missing[i]; };
    assert(queue.next(absent) == queue.size());
    queue.request(4);
    queue.request(2);
    queue.request(4); // overlapping requests share a load, retain two pins
    assert(queue.next(absent) == 4);
    queue.release(4); // cancellation does not cancel the second waiter
    assert(queue.requested(4) && queue.next(absent) == 4);
    missing[4] = false; // restored groups no longer schedule a duplicate load
    assert(queue.next(absent) == 2);
    queue.release(4);
    assert(!queue.requested(4));
    queue.release(2);
    assert(queue.next(absent) == queue.size());
    queue.request(2);
    queue.request(4);
    missing[4] = true;
    assert(queue.next(absent) == 2); // new demand preserves first-waiter order
    queue.release(2);
    assert(queue.next(absent) == 4);
    queue.release(4);
    bool bad = false;
    try { queue.request(8); } catch (const std::out_of_range &) { bad = true; }
    assert(bad);
    std::cout << "PASS bounded demand roster: FIFO, deduplication, cancellation and pins\n";
}
