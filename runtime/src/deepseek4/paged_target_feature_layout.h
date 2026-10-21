#pragma once
#include <cstring>
#include "deepseek4_paged_target_features.h"
#include <algorithm>
#include <limits>
#include <optional>
#include <stdexcept>
namespace luce::common {
inline size_t paged_feature_product(size_t a, size_t b) {
    if (a && b > SIZE_MAX / a)
        throw std::overflow_error("paged target feature geometry overflow");
    return a * b;
}
inline std::optional<int64_t> paged_target_feature_end(const DeepSeek4PagedTargetFeatures &view) {
    if (view.first_position < 0)
        throw std::invalid_argument("negative target feature position");
    if (!view.rows && !view.columns && !view.data && !view.owner)
        return {};
    if (!view.rows || !view.columns || !view.data || !view.owner)
        throw std::invalid_argument("incomplete target feature owner/span");
    if (view.rows > uint64_t(INT64_MAX - view.first_position))
        throw std::overflow_error("target feature interval overflow");
    return view.first_position + int64_t(view.rows);
}
struct PagedTargetFeatureLayout {
    size_t columns = 0, window_bytes = 0, hc_scratch_bytes = 0;
};
inline PagedTargetFeatureLayout
paged_target_feature_layout(const DeepSeek4PagedTargetCapturePlan &p, int layers, int embedding,
                            int hc, int swa) {
    if (p.layer_ids.empty() || !p.window_rows || embedding <= 0 || hc <= 0 || swa <= 0 ||
        p.window_rows > size_t(swa))
        throw std::invalid_argument("target feature capture requires a bounded SWA tail");
    for (size_t i = 0; i < p.layer_ids.size(); ++i)
        if (p.layer_ids[i] < 0 || p.layer_ids[i] >= layers ||
            std::find(p.layer_ids.begin(), p.layer_ids.begin() + i, p.layer_ids[i]) !=
                p.layer_ids.begin() + i)
            throw std::invalid_argument("invalid or duplicate target capture layer");
    PagedTargetFeatureLayout out;
    out.columns = paged_feature_product(p.layer_ids.size(), size_t(embedding));
    out.window_bytes =
        paged_feature_product(paged_feature_product(p.window_rows, out.columns), sizeof(float));
    out.hc_scratch_bytes = paged_feature_product(
        paged_feature_product(paged_feature_product(p.window_rows, size_t(embedding)), size_t(hc)),
        sizeof(float));
    return out;
}
inline DeepSeek4PagedTargetFeatures
append_paged_target_feature(const DeepSeek4PagedTargetFeatureWindow &window,
                            const DeepSeek4PagedTargetFeatures &previous, int64_t position,
                            const float *row) {
    if (!window.owner || !window.data || !window.rows || !window.columns || !row || position < 0)
        throw std::invalid_argument("invalid mutable target feature window");
    const auto end = paged_target_feature_end(previous);
    if (end && previous.columns != window.columns)
        throw std::invalid_argument("target feature width changed");
    const size_t old_rows = end && *end == position ? previous.rows : 0;
    const size_t retained = std::min(old_rows, window.rows - 1);
    if (retained)
        std::memmove(
            window.data, previous.data + (old_rows - retained) * window.columns,
            paged_feature_product(paged_feature_product(retained, window.columns), sizeof(float)));
    std::memcpy(window.data + retained * window.columns, row,
                paged_feature_product(window.columns, sizeof(float)));
    return {position - int64_t(retained), retained + 1, window.columns, window.data, window.owner};
}
// Shift the complete old checkpoint tail into the next endpoint's window.
// The returned prefix row count is already valid for every captured layer.
inline size_t retain_paged_feature_overlap(float *data, size_t columns, int64_t old_first,
                                           size_t old_rows, int64_t next_first) {
    if (!data || !columns || old_first < 0 || next_first < old_first ||
        old_rows > size_t(INT64_MAX - old_first))
        throw std::invalid_argument("invalid feature tail overlap");
    const int64_t old_end = old_first + int64_t(old_rows);
    if (next_first >= old_end)
        return 0;
    const size_t retained = size_t(old_end - next_first);
    std::memmove(data, data + size_t(next_first - old_first) * columns,
                 paged_feature_product(paged_feature_product(retained, columns), sizeof(float)));
    return retained;
}
// Matches the target's existing serial capture: F32 HC sum in ascending
// channel order, followed by division. Destination is token-major/layer-major.
inline void write_paged_hc_features(float *destination, size_t columns, size_t layer_column,
                                    const float *hc_rows, size_t rows, size_t embedding,
                                    size_t hc) {
    if (!destination || !hc_rows || !hc || embedding > columns ||
        layer_column > columns - embedding)
        throw std::invalid_argument("invalid HC feature destination");
    for (size_t t = 0; t < rows; ++t)
        for (size_t d = 0; d < embedding; ++d) {
            float sum = 0;
            for (size_t h = 0; h < hc; ++h)
                sum += hc_rows[(t * hc + h) * embedding + d];
            destination[t * columns + layer_column + d] = sum / float(hc);
        }
}
} // namespace luce::common
