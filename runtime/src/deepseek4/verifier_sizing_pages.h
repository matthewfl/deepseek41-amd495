#pragma once
#include <cstdint>
#include <limits>
#include <stdexcept>
namespace luce::common {
// GEOMETRY ONLY. Logical pages may alias; this is never an executable page map
// or proof that the corresponding sequences fit concurrently in the pool.
// Gathered-row preparation retains one entry per logical chronological row,
// without deduplicating page IDs. Thus aliasing changes values, not tensor
// shapes, indexer tile topology, raw-ring addressing, or compressed row counts.
// Keep actual physical capacity unchanged for all subsequent sizing bounds.
inline int32_t verifier_sizing_page_id(uint32_t logical, int32_t slot,
        uint32_t stride, uint32_t physical_blocks) {
    if (!stride || logical >= stride || slot < 0 || !physical_blocks ||
        physical_blocks > uint32_t(std::numeric_limits<int32_t>::max()))
        throw std::invalid_argument("invalid verifier sizing page geometry");
    return int32_t((uint64_t(uint32_t(slot)) * stride + logical) % physical_blocks);
}
} // namespace luce::common
