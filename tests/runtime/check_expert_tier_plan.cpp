#include "deepseek4/expert_tier_plan.h"
#include <cassert>
#include <cmath>
#include <limits>

using namespace luce::deepseek4;
int main() {
    std::vector<ExpertTierCost> experts(100, {10,40,1});
    auto uniform = plan_expert_tiers(experts,1750);
    assert(uniform.fits && uniform.resident_bytes == 1750);
    assert(std::abs(uniform.native_route_share - .25) < 1e-12);
    auto majority = plan_expert_tiers(experts,2530);
    assert(majority.native_route_share > .5 && majority.resident_bytes == 2530);
    // Native replaces low precision: it does NOT retain 10 extra bytes for
    // each of the 51 upgraded experts. Keeping those fallbacks would break it.
    assert(majority.resident_bytes == 51 * 40 + 49 * 10);
    for (size_t i=0;i<10;++i) experts[i].route_weight=90;
    auto skewed = plan_expert_tiers(experts,1300);
    assert(skewed.native_route_share > .90 && skewed.resident_bytes == 1300);
    for (size_t i=0;i<100;++i) assert(skewed.native[i] == (i<10));
    assert(!plan_expert_tiers(experts,999).fits);
    for (auto &expert : experts) expert.route_weight=0;
    assert(plan_expert_tiers(experts,1300).native_route_share == 0);
    experts[0].route_weight=std::numeric_limits<double>::quiet_NaN();
    bool rejected=false;
    try { (void)plan_expert_tiers(experts,1300); } catch (const std::invalid_argument &) { rejected=true; }
    assert(rejected);
}
