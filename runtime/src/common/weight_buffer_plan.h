#pragma once
#include <cstddef>
#include <limits>
#include <vector>
namespace luce::common {
struct WeightBufferPlacement { size_t buffer; size_t offset; };
struct WeightBufferPlan {
    std::vector<size_t> sizes;
    std::vector<WeightBufferPlacement> tensors;
    size_t total = 0;
};
// Whole tensors stay contiguous; only boundaries between constants may split.
inline bool plan_weight_buffers(const std::vector<size_t> & sizes, size_t alignment,
                                size_t limit, WeightBufferPlan & out) {
    out = {};
    if (!alignment || !limit) return false;
    for (size_t bytes : sizes) {
        if (!bytes || bytes > limit) { out = {}; return false; }
        if (out.sizes.empty()) out.sizes.push_back(0);
        size_t used = out.sizes.back();
        const size_t pad = (alignment - used % alignment) % alignment;
        if (pad > limit - used || bytes > limit - used - pad) {
            out.sizes.push_back(0);
            used = 0;
        } else used += pad;
        out.tensors.push_back({out.sizes.size() - 1, used});
        out.sizes.back() = used + bytes;
    }
    for (size_t bytes : out.sizes) {
        if (bytes > std::numeric_limits<size_t>::max() - out.total) { out = {}; return false; }
        out.total += bytes;
    }
    return true;
}
}
