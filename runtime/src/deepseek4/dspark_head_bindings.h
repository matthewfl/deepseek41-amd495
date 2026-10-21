#pragma once
#include "deepseek4_dspark.h"
#include "common/dspark_head.h"
namespace luce::common {
// The target-independent head consumes only these immutable draft bindings.
inline DraftWeights make_dspark_shim(const DSparkDrafter &d) {
    DraftWeights dw{};
    dw.n_embd = d.core.n_embd;
    dw.dspark.enabled = d.dspark_enabled;
    dw.dspark.markov_rank = d.markov_rank;
    dw.dspark.vocab_size = d.vocab_size;
    dw.dspark.confidence_dim = d.confidence_dim;
    dw.dspark.markov_w1 = d.markov_w1;
    dw.dspark.markov_w2 = d.markov_w2;
    dw.dspark.confidence_w = d.confidence_w;
    dw.dspark.confidence_b = d.confidence_b;
    return dw;
}
} // namespace luce::common
