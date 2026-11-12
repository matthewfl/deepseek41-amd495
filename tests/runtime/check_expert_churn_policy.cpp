#include "deepseek4/expert_churn_test_policy.h"
#include <cassert>
#include <random>
using namespace luce::deepseek4;
int main() {
    ExpertChurnTestPolicy disabled;
    for(uint64_t n=0;n<10000;++n) assert(!disabled.due(n));
    ExpertChurnTestPolicy a("12345"), b("12345"), zero("0");
    assert(a.enabled && zero.enabled);
    for(uint64_t n=0;n<10000;++n) {
        assert(a.due(n)==b.due(n));
        const auto next=a.pick(40*384);
        assert(next==b.pick(40*384) && next<40*384);
        assert(!a.due(n)); // idle pumps cannot repeatedly inject at the same step
    }
    for(const char *bad : {"", "-1", "12x", "18446744073709551616"}) {
        bool rejected=false;
        try { ExpertChurnTestPolicy invalid(bad); }
        catch(const std::invalid_argument &) { rejected=true; }
        assert(rejected);
    }
    std::mt19937 rng(0xD541);
    for(int n=0;n<10000;++n) {
        int active=int(rng()%20), fallback=int(rng()%20);
        bool resident=bool(rng()%2);
        const bool yes=expert_churn_can_demote(active,fallback,resident);
        assert(yes==(active==4 && fallback==16 && resident));
        if(!resident) assert(!yes); // never unload the last usable representation
    }
    assert(expert_churn_can_demote(4,16,true));
    assert(!expert_churn_can_demote(16,16,true));
}
