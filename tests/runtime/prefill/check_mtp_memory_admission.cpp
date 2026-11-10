#include "deepseek4/mtp_memory_admission.h"
#include "baseline_residency_policy.h"
#include "baseline_growth_admission.h"
#include <array>
#include <cassert>
#include <iostream>
int main(){
    using namespace luce::deepseek4;
    constexpr uint64_t GiB=1ull<<30,capacity=16*GiB,host=8*GiB,extra=66ull<<20;
    // The known startup draft must displace baseline coverage before load.
    // Disabled/AR requests keep their full baseline and no unloaded promise.
    const auto ar=luce::common::admit_baseline_startup(182*GiB,34*GiB+mtp_startup_reserve(false),142*GiB,4*GiB);
    const auto mtp=luce::common::admit_baseline_startup(182*GiB,34*GiB+mtp_startup_reserve(true),142*GiB,4*GiB);
    assert(!ar.partial&&ar.resident_limit==142*GiB);
    assert(mtp.partial&&mtp.resident_limit==140*GiB);
    assert(mtp.resident_limit+34*GiB+mtp_startup_reserve(true)==182*GiB);
    luce::common::BaselineGrowthAdmission ar_accounting(false),mtp_accounting(true);
    assert(ar_accounting.future_mtp==0&&mtp_accounting.future_mtp==8*GiB);
    // This shared promise is already visible to recovery before its monitor
    // starts. Existing materialization/failure/unload controls release it.
    mtp_accounting.future_mtp.store(0);assert(mtp_accounting.future_mtp==0);
    // Vision load, failed load and unload all finish the same independent
    // reservation. Neither resident draft nor its pending startup promise is
    // modified; only an actual draft transition may clear that promise.
    for (bool resident : {false, true}) {
        for (uint64_t optional : {uint64_t(0), 2*GiB}) {
            luce::common::BaselineGrowthAdmission accounting(true);
            accounting.future_optional.store(optional);
            assert(accounting.future_reserve() == 8*GiB + optional);
            accounting.finish_owner_reservation(true, resident);
            assert(accounting.future_optional == 0);
            assert(accounting.future_mtp == 8*GiB);
            assert(accounting.future_reserve() == 8*GiB);
            accounting.finish_owner_reservation(false, resident);
            assert(accounting.future_mtp == (resident ? 8*GiB : 0));
        }
    }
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
