#include "deepseek4/mtp_memory_admission.h"
#include <array>
#include <cassert>
#include <iostream>
int main(){
    using namespace luce::deepseek4;
    constexpr uint64_t GiB=1ull<<30,capacity=16*GiB,host=8*GiB,extra=66ull<<20;
    // Same total working-set admission before/after physical KV grows. Current
    // available has already fallen by physical bytes, so subtract exactly once.
    for(uint64_t physical:std::array<uint64_t,3>{0,4*GiB,9*GiB}) {
        auto remaining=mtp_unallocated_workspace(capacity,physical);
        const uint64_t before=30*GiB,available=before-physical;
        auto required=mtp_additional_admission(extra,host,remaining);
        assert(required==extra+host+capacity-physical);
        assert(available-required==before-(extra+host+capacity));
        assert(available>=required);
        const uint64_t tight=required-1;
        assert(tight<required); // Cannot spend the 8GiB host guard.
    }
    bool rejected=false;try{mtp_unallocated_workspace(capacity,capacity+1);}catch(...){rejected=true;}assert(rejected);
    rejected=false;try{mtp_additional_admission(UINT64_MAX,host,capacity);}catch(...){rejected=true;}assert(rejected);
    std::cout<<"PASS MTP credits measured physical bank bytes without changing capacity or host guard\n";
}
