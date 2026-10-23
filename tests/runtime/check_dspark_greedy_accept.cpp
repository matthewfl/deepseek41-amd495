#include "deepseek4/dspark_greedy_accept.h"
#include <cassert>
#include <limits>
#include <cstdio>
#include <initializer_list>
using luce::common::DSparkGreedyAcceptance;
int main() {
    DSparkGreedyAcceptance exact;
    assert(exact.accepts(7,7,0,0));
    assert(!exact.accepts(6,7,10,10)); // Equal logits still preserve greedy ID.
    DSparkGreedyAcceptance near(.95);
    assert(near.accepts(6,7,9.96f,10));
    assert(!near.accepts(6,7,9.94f,10));
    assert(near.accepts(6,7,-100.04f,-100)); // Offset invariant, not raw-logit ratio.
    assert(!near.accepts(6,7,std::numeric_limits<float>::quiet_NaN(),10));
    assert(!near.accepts(6,7,10,std::numeric_limits<float>::infinity()));
    for (double ratio : {0., -1., 1.1, std::numeric_limits<double>::quiet_NaN()}) {
        bool failed=false; try { DSparkGreedyAcceptance bad(ratio); } catch (...) { failed=true; }
        assert(failed);
    }
    // Prefix acceptance: a rejected middle candidate terminates the chain,
    // even if a later candidate agrees. Retain seed + first accepted draft.
    int accept=1;
    int draft[]={0,4,5,6}, top[]={3,9,6,2};
    float proposed[]={9.96f,8,10}, best[]={10,10,10};
    for (int i=0;i<3;++i) {
        if (!near.accepts(draft[i+1],top[i],proposed[i],best[i])) break;
        ++accept;
    }
    assert(accept==2 && top[accept-1]==9);
    puts("DSpark greedy / near-tie decision and prefix tests passed");
}
