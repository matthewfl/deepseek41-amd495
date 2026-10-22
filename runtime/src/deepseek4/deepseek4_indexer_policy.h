#pragma once
// The first binary indexer qualification covers decode/verification only.
// Wide prefill remains on the qualified exact scorer.
namespace luce::common {
inline bool deepseek4_binary_indexer_eligible(int rows, int queries, int candidates,
        int final_k, bool candidate_block_producer) {
    return queries>=1 && queries<=5 && candidates>=final_k && candidates<rows &&
           !candidate_block_producer;
}
}
