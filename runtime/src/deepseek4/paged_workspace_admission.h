#pragma once
#include <cstdint>
#include <limits>
#include <stdexcept>
namespace luce::deepseek4 {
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
