#pragma once
#include <cstdint>
#include <limits>
#include <stdexcept>
namespace luce::deepseek4 {
// Candidate proofs exist before a tier is selected or published. All row
// alternatives must imply the same initial canonical pool, or one fixed bank
// charge cannot qualify the later choice. Zero retains legacy full-cache paths.
template<class Tiers>
uint32_t startup_paged_workspace_history(const Tiers &tiers,uint32_t max_context) {
    if(tiers.empty() || !max_context)throw std::invalid_argument("missing startup KV history proof");
    const uint32_t history=tiers.front().history_ceiling;
    for(const auto &tier:tiers)
        if(!tier.complete || tier.history_ceiling!=history || history>max_context)
            throw std::invalid_argument("startup KV tier history mismatch");
    return history;
}
// Admission and execution must protect the same per-writer spare allowance.
// reserved_new includes a new prompt's private pages (including its tail); it
// does not include checkpoint/copy spares. Keep two spares for EVERY writer,
// including concurrent restores, rather than assuming one global spare.
inline uint64_t paged_writer_capacity(uint64_t used,uint64_t reserved_new,uint64_t writers) {
    constexpr auto limit=std::numeric_limits<uint64_t>::max();
    if(reserved_new>limit-used || writers>(limit-used-reserved_new)/2)
        throw std::overflow_error("canonical KV writer allowance");
    return used+reserved_new+2*writers;
}
// A contiguous migration temporarily duplicates the ENTIRE replacement owner.
// The old charge is removed only after the helper's fenced cleanup returns.
struct PagedWorkspaceMigration {
    uint64_t peak_capacity, steady_capacity, fixed_after;
};
inline PagedWorkspaceMigration plan_paged_workspace_migration(uint64_t capacity,
        uint64_t fixed,uint64_t old_bytes,uint64_t replacement_bytes) {
    if(!old_bytes || !replacement_bytes || old_bytes>fixed || fixed>capacity)
        throw std::invalid_argument("invalid canonical KV allowance");
    if(replacement_bytes>std::numeric_limits<uint64_t>::max()-capacity)
        throw std::overflow_error("canonical KV migration peak");
    return {capacity+replacement_bytes,capacity-old_bytes+replacement_bytes,
        fixed-old_bytes+replacement_bytes};
}
} // namespace luce::deepseek4
