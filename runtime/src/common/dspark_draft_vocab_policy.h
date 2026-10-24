#pragma once
#include <cstring>
namespace luce::common {
struct DSparkDraftVocabPolicy {
    bool sampling = false;
    bool approximate_acceptance = false;
    bool acceptance_audit = false;
    bool confidence = false;
    bool logit_margin = false;
    bool full_logits = false;
};
// Approximate proposals are admitted only to strict greedy ID outputs.
// Scalar confidence uses hidden/previous-token features, not full logits.
inline int dspark_draft_vocab_candidates(const char *requested, DSparkDraftVocabPolicy policy) {
    if (!requested || policy.sampling || policy.approximate_acceptance ||
        policy.acceptance_audit || policy.logit_margin || policy.full_logits)
        return 0;
    return std::strcmp(requested, "1024") == 0 ? 1024 :
           std::strcmp(requested, "4096") == 0 ? 4096 : 0;
}
}
