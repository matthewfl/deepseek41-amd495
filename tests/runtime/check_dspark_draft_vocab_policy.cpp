#include "common/dspark_draft_vocab_policy.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
using namespace luce::common;
int main() {
    for (int mask=0; mask<64; ++mask) {
        DSparkDraftVocabPolicy policy{bool(mask&1),bool(mask&2),bool(mask&4),
            bool(mask&8),bool(mask&16),bool(mask&32)};
        for (const char *request : {"1024", "4096"})
            assert(dspark_draft_vocab_candidates(request,policy)==((mask&~8)?0:std::atoi(request)));
        for (const char *request : {static_cast<const char *>(nullptr),"0","1","1024x"," 1024","4096 ","-1"})
            assert(dspark_draft_vocab_candidates(request,policy)==0);
    }
    std::puts("PASS ID-only strict greedy draft-vocab policy, scalar confidence allowed, five output/acceptance exclusions and invalid requests");
}
