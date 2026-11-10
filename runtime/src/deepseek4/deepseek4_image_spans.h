// DS4V limits for the shared image span helpers.
#pragma once

#include "../common/image_prompt.h"
#include "../common/vision/image_spans.h"

namespace luce::vision {

inline constexpr size_t DS4V_MAX_IMAGES = common::MAX_REQUEST_IMAGES;
inline constexpr uint64_t DS4V_MAX_IMAGE_BLOCK_TOKENS = 1024;

inline bool valid_image_spans(ImageSpanView spans, uint64_t prompt_size) {
    return valid_image_spans(spans, prompt_size, DS4V_MAX_IMAGES, DS4V_MAX_IMAGE_BLOCK_TOKENS);
}

// Rows the next staged prefill chunk takes at `position`, with `remaining`
// rows left in the prefix: about `budget` rows, whole image blocks only (a
// block, with any short text before it, may exceed the budget), and never a
// chunk or a leftover tail shorter than `min_rows`. 0 when no chunk exists.
inline int staged_prefill_chunk(ImageSpanView spans, uint64_t position, int remaining,
                                int budget, int min_rows,
                                int capacity = std::numeric_limits<int>::max()) {
    if (budget <= 0 || min_rows <= 0 || remaining < min_rows || capacity < min_rows) return 0;
    const int limit = std::min(remaining, capacity);
    const auto valid = [&](int n) {
        return n >= min_rows && (n == remaining || remaining - n >= min_rows);
    };
    const auto cut = [&](int proposed) {
        return atomic_image_chunk(spans, position, proposed, uint64_t(remaining), limit);
    };
    const int proposed = std::min(limit, std::max(budget, min_rows));
    // Prefer a smaller legal cut to growing past physical admission. In
    // particular, text + a whole image may fill the ceiling while leaving
    // a 1..5-row tail: cut before that image, then include its tail next time.
    for (int size = proposed; size >= min_rows; --size) {
        const int n = cut(size);
        if (valid(n)) return n;
    }
    for (int size = proposed + 1; size <= limit; ++size) {
        const int n = cut(size);
        if (valid(n)) return n;
    }
    return 0;
}

} // namespace luce::vision
