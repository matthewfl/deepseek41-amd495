#pragma once
#include "adaptive_prefill_storage.h"
#include "deepseek4_internal.h"
#include <algorithm>
namespace luce::common {
// Bind once per chunk; the previous coefficients are then updated IN PLACE
// by each completed layer slice. Neither pointer can be rebound mid-compute.
inline void bind_adaptive_prefill_hc(DeepSeek4LayerMajorBand &band,
                                     const std::shared_ptr<AdaptivePrefillPinnedStorage> &owner,
                                     int rows, int channels, bool initialize) {
    if (!owner || rows < 1 || rows > 16384 || channels != 4)
        throw std::invalid_argument("unsupported pinned prefill HC geometry");
    const size_t pre_count = size_t(rows) * channels;
    const size_t split_count = size_t(rows) * channels * (channels + 2);
    if (owner->charged_bytes() < (pre_count + split_count) * sizeof(float))
        throw std::invalid_argument("pinned prefill HC payload too small");
    band.staggered_pre = nullptr;
    band.pinned_hc_owner = owner;
    band.pinned_staggered_pre = static_cast<float *>(owner->data());
    band.pinned_staggered_pre_count = pre_count;
    band.pinned_hc_split = band.pinned_staggered_pre + pre_count;
    band.pinned_hc_split_count = split_count;
    if (initialize) {
        std::fill_n(band.pinned_staggered_pre, pre_count, 0.f);
        for (int row = 0; row < rows; ++row)
            band.pinned_staggered_pre[size_t(row) * channels] = 1.f;
    }
}
} // namespace luce::common
