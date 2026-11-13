#include "common/serving_profile.h"
#include <cassert>
#include <cstdio>
using namespace luce::common;
int main() {
    for (auto profile : {ServingProfile::full, ServingProfile::fast_1bit, ServingProfile::fast_2bit}) {
        assert(serving_profile_from_model(serving_profile_model(profile)) == profile);
        assert(serving_profiles_share_kv(profile,profile));
        assert(serving_profile_drives_promotions(profile)==(profile==ServingProfile::full));
        for (auto other : {ServingProfile::full, ServingProfile::fast_1bit, ServingProfile::fast_2bit})
            assert(serving_profiles_share_kv(profile,other)==(profile==other));
    }
    assert(serving_profile_desired_expert_bits(ServingProfile::fast_1bit)==1);
    assert(serving_profile_desired_expert_bits(ServingProfile::fast_2bit)==2);
    for (auto name : {"ds41-fast", "ds41-fast-4bit", "unknown", ""})
        assert(!serving_profile_from_model(name));
    bool rejected=false;
    try { serving_profile_desired_expert_bits(static_cast<ServingProfile>(255)); }
    catch (const std::invalid_argument &) { rejected=true; }
    assert(rejected);
    std::puts("PASS named serving profiles, precision preference, promotion exclusion and KV isolation");
}
