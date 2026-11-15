#pragma once
#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <stdexcept>
namespace luce::common {
inline uint64_t cold_transition_add(uint64_t a,uint64_t b) {
    if(b>UINT64_MAX-a)throw std::overflow_error("cold transition admission overflow");
    return a+b;
}
// Two reusable output positions stay protected even after their storage has
// become resident. Anticipate a borrow before it can expose canonical credit.
inline uint64_t cold_output_refill_reserve(uint64_t output,size_t free,bool borrowing=false) {
    if(!output || output>UINT64_MAX/2)throw std::invalid_argument("invalid cold output extent");
    // The retire worker may trim surplus slots concurrently. Never base a
    // new loan on more than the two positions guaranteed to remain free.
    free=std::min<size_t>(2,free);
    if(borrowing) {
        if(!free)throw std::logic_error("cold output borrow without a free slot");
        --free;
    }
    return (2-std::min<size_t>(2,free))*output;
}
// One source and encoder scratch remain live while the second group member
// is prepared; the first independently owned cold output must survive too.
inline uint64_t cold_pair_transition_reserve(uint64_t source,uint64_t output,uint64_t scratch) {
    if(!source||!output||!scratch)throw std::invalid_argument("empty cold transition geometry");
    return cold_transition_add(cold_transition_add(source,output),cold_transition_add(output,scratch));
}
// A cold-only permission over an explicitly admitted startup overlap quota.
// Canonical bytes are an actual post-destructor ledger, never requested reclaim.
// Ordinary allocations cannot spend this quota; their physical admission keeps
// reserving it separately. This class does not change native receipt units.
class ColdTransitionAdmission {
    uint64_t quota_=0,episode_=0,total_ceiling_=0;
    bool configured_=false,frozen_=false,allowed_=false;
public:
    void configure(uint64_t quota) {
        if(configured_||!quota)throw std::logic_error("cold transition quota already bound or empty");
        quota_=quota;configured_=true;
    }
    // Freeze once per episode, only after source/scratch and superseded owners
    // have drained. During a transient retain the earlier bound; a temporary
    // allocation must never ratchet the next permission's footprint upward.
    void observe(uint64_t episode,bool permitted,bool quiescent,uint64_t canonical_physical,
                 uint64_t payload_physical,uint64_t cold_resident,uint64_t canonical_reclaimed) {
        allowed_=configured_&&permitted;
        if(!allowed_)return;
        if(!episode) {allowed_=false;return;}
        if((!frozen_||episode!=episode_)&&quiescent) {
            // A first sibling still coexisting with its original consumes part
            // of the startup overlap. Do not add that materialized quota again
            // if a quiet/paused episode changes before the pair completes.
            const auto overlap=cold_resident>canonical_reclaimed?cold_resident-canonical_reclaimed:0;
            const auto unused=quota_-std::min(quota_,overlap);
            total_ceiling_=cold_transition_add(cold_transition_add(canonical_physical,payload_physical),unused);
            episode_=episode;frozen_=true;
        }
        allowed_=allowed_&&frozen_;
    }
    bool allowed()const noexcept{return allowed_;}
    uint64_t quota()const noexcept{return quota_;}
    uint64_t total_ceiling()const noexcept{return total_ceiling_;}
    uint64_t payload_limit(uint64_t canonical_physical)const noexcept {
        return allowed_&&canonical_physical<total_ceiling_?total_ceiling_-canonical_physical:0;
    }
};
} // namespace luce::common
