#pragma once
#include <algorithm>
#include <vector>
#include <cstdint>
namespace luce::common {
struct Ds4PrefillSlice { int first; int count; };
// Exact serial dependency cone. Coordinates remain on the original 64-row
// numerical tile grid; callers must not renumber surviving rows.
struct Ds4PrefillLayerRows {
    int first;
    int count;
    int cutoff_suffix_first;
};
inline Ds4PrefillLayerRows ds4_prefill_layer_rows(
        int tokens, int layers, int layer, int kv_source_cutoff, int swa,
        bool causal_tail) {
    const int64_t needed = std::min<int64_t>(tokens,
        int64_t(swa) + int64_t(layers - layer) * (swa - 1));
    const int cutoff_suffix_first = int((tokens - needed) / 64) * 64;
    const int first = causal_tail && layer > kv_source_cutoff ? cutoff_suffix_first : 0;
    return {first, tokens - first, cutoff_suffix_first};
}
inline bool ds4_prefill_kv_only_band(int layer, int kv_source_cutoff,
                                    int band_first, int band_count,
                                    const Ds4PrefillLayerRows &rows) {
    return layer == kv_source_cutoff && band_first + band_count <= rows.cutoff_suffix_first;
}

// Intersect an original numerical band with the exact retained suffix.
inline Ds4PrefillSlice ds4_prefill_suffix_slice(int band_first, int count, int suffix_first) {
    const int end = band_first + count;
    const int first = std::min(end, std::max(band_first, suffix_first));
    return {first, end - first};
}
// The adaptive grouped capture operator requires six rows. A restored prefix
// can shift a chunk off the global 64-row cone grid, leaving a 1..5-row
// intersection. Retain up to five additional HC rows from the same chunk;
// keep original absolute coordinates and all logically required rows.
inline Ds4PrefillSlice ds4_prefill_bulk_suffix_slice(int band_first,int count,int suffix_first) {
    auto slice=ds4_prefill_suffix_slice(band_first,count,suffix_first);
    if (slice.count>0 && slice.count<6 && count>=6)
        return {band_first+count-6,6};
    return slice;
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
