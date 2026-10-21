#pragma once

#include "common/numeric_upload_layout.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace luce::common {
// GET_ROWS consumes the complete reserved span, including the raw/current
// placeholder that SET_ROWS overwrites later and empty-history dummy rows.
// Retained pinned storage is not zero-initialized between graph invocations.
inline bool fill_paged_gather_indices(NumericUploadSpan<int32_t> destination,
                                      const std::vector<int64_t> & history) {
    if ((destination.size() && !destination.data()) || history.size() > destination.size()) return false;
    for (size_t i = 0; i < history.size(); ++i) {
        const int64_t row = history[i];
        if (row < 0 || row > std::numeric_limits<int32_t>::max()) return false;
        destination[i] = static_cast<int32_t>(row);
    }
    // Normally one raw placeholder or one empty-history dummy; never clear
    // the potentially context-sized history prefix a second time.
    if (history.size() < destination.size())
        std::fill(destination.begin() + history.size(), destination.end(), int32_t(0));
    return true;
}
} // namespace luce::common
