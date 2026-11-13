#pragma once
#include "common/serving_profile.h"
#include <array>
#include <cstdint>
#include <cstddef>
namespace luce::common {
// A bounded sample of actual router IDs, separate from full-model evidence.
// Read runs only after the producing graph is fenced; Offer queues background
// preparation and must not load a payload. No activation or weight is copied.
template<class Read,class Offer>
size_t offer_fast_expert_sample(ServingProfile profile,int experts,int rows,int routes,
                               uint64_t sample,Read read,Offer offer) {
    if(profile!=ServingProfile::fast_1bit || experts<1 || rows<1 || routes<1 || routes>32)return 0;
    std::array<int32_t,32> ids{};
    read(size_t(sample%uint64_t(rows)),ids.data(),size_t(routes));
    size_t offered=0;
    for(int i=0;i<routes;++i)if(ids[i]>=0 && ids[i]<experts) {
        bool duplicate=false;
        for(int j=0;j<i;++j)duplicate |= ids[j]==ids[i];
        if(!duplicate){offer(ids[i]);++offered;}
    }
    return offered;
}
} // namespace luce::common
