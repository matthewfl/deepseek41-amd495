#include "deepseek4/fast_expert_demand.h"
#include <cassert>
#include <vector>
using namespace luce::common;
int main() {
    int reads=0;std::vector<int> offered;
    const auto read=[&](size_t row,int32_t *out,size_t count) {
        ++reads;assert(row==3 && count==6);
        const int32_t data[]{1,2,2,-1,384,383};
        for(size_t i=0;i<count;++i)out[i]=data[i];
    };
    const auto offer=[&](int expert){offered.push_back(expert);};
    for(auto profile:{ServingProfile::full,ServingProfile::fast_2bit})
        assert(offer_fast_expert_sample(profile,384,8,6,11,read,offer)==0);
    assert(reads==0 && offered.empty());
    assert(offer_fast_expert_sample(ServingProfile::fast_1bit,384,8,6,11,read,offer)==3);
    assert(reads==1 && offered==std::vector<int>({1,2,383}));
    for(int routes:{0,33})assert(!offer_fast_expert_sample(ServingProfile::fast_1bit,384,8,routes,11,read,offer));
    assert(reads==1);
}
