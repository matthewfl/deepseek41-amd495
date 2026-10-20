#pragma once
#include <algorithm>
#include <vector>
namespace luce::common {
struct Ds4PrefillSlice { int first; int count; };
// Intersect an original numerical band with the exact retained suffix.
inline Ds4PrefillSlice ds4_prefill_suffix_slice(int band_first, int count, int suffix_first) {
    const int end = band_first + count;
    const int first = std::min(end, std::max(band_first, suffix_first));
    return {first, end - first};
}
inline std::vector<int> ds4_plan_prompt_bands(int total, int chunk, int minimum, int maximum, int merge_tail_below = 0) {
    if (total < minimum || chunk < minimum || chunk > maximum) return {};
    std::vector<int> bands;
    while (total > 0) {
        const int count = std::min(total, chunk);
        bands.push_back(count); total -= count;
    }
    // Merge only an explicitly requested small final band when it fits.
    // Earlier starts stay fixed, preserving their numerical tile coordinates.
    if(bands.size()>1 && bands.back()<merge_tail_below &&
       bands[bands.size()-2]+bands.back()<=maximum) {
        const int tail=bands.back();bands.pop_back();bands.back()+=tail;
    }
    if (bands.back() < minimum && bands.size() > 1) {
        const int tail = bands.back(); bands.pop_back();
        if (bands.back() + tail <= maximum) bands.back() += tail;
        else {
            // Keep all starts on the existing 64-row numerical tile grid.
            const int shift = ((minimum - tail + 63) / 64) * 64;
            bands.back() -= shift; bands.push_back(tail + shift);
        }
    }
    for (int n : bands) if (n < minimum || n > maximum) return {};
    return bands;
}
}
