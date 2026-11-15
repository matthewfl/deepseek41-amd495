#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
namespace luce::deepseek4 {
struct PendingPressureRetirement {
    std::shared_ptr<const std::atomic<bool>> physically_retired;
    uint64_t expected_bytes=0;
};
inline uint64_t pressure_reclaim_add(uint64_t a,uint64_t b) noexcept {
    return a+std::min(b,UINT64_MAX-a);
}
inline uint64_t pressure_reclaim_gap(uint64_t target,uint64_t queued,uint64_t retiring) noexcept {
    const auto expected=pressure_reclaim_add(queued,retiring);
    return target>expected?target-expected:0;
}
template<class Receipts> uint64_t pending_pressure_retirement_bytes(Receipts &receipts) {
    uint64_t bytes=0;
    for(auto it=receipts.begin();it!=receipts.end();) {
        if(it->physically_retired->load(std::memory_order_acquire))it=receipts.erase(it);
        else {bytes=pressure_reclaim_add(bytes,it->expected_bytes);++it;}
    }
    return bytes;
}
// Provenance is separate from the shared pending set. An independent intent
// removes pressure ownership before reaching this helper; pair work is kept.
template<class Pressure,class Preserve,class Cancel>
void cancel_recovered_pressure_demotions(Pressure &pressure,Preserve preserve,Cancel cancel) {
    for(auto it=pressure.begin();it!=pressure.end();) {
        if(preserve(it->first)){++it;continue;}
        cancel(it->first);it=pressure.erase(it);
    }
}
}
