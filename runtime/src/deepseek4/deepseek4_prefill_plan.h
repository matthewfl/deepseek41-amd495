#pragma once
#include <algorithm>
#include <vector>
#include <cstdint>
#include <cstddef>
#include <stdexcept>
namespace luce::common {
// Scheduling stops do not imply reusable model checkpoints. A reusable
// boundary must execute its own dependency cone; an internal yield retains
// the full request cone and may carry an incomplete final feature window.
struct AdaptivePrefillRequestEndpoint { int tokens = 0; };
enum class AdaptivePrefillCompletionScope { ReusablePrefix, InternalContinuation };
// The next promised public checkpoint can lie beyond this scheduling stop.
// Preserve its feature-window prefix now, before yielding, so a later short
// segment can complete it without recomputing historical late-layer state.
inline AdaptivePrefillRequestEndpoint ds4_prefill_next_required_endpoint(
        int interval_end,int request_end,int checkpoint,int restored_tokens) {
    if(interval_end<=restored_tokens || request_end<interval_end)
        throw std::invalid_argument("invalid prefill scheduling interval");
    if(checkpoint>restored_tokens && checkpoint>=interval_end && checkpoint<=request_end)
        return {checkpoint};
    return {request_end};
}
// Never strand a promised checkpoint1..5 rows from a fairness stop. Move
// backwards only: either stop at the checkpoint or leave a six-row segment
// for the next owner. The hard scheduling quantum ceiling is unchanged.
inline int ds4_prefill_checkpoint_scheduling_stop(int position,int request_end,
                                                int nominal_stop,int checkpoint) {
    if(position<0 || nominal_stop<=position || nominal_stop>request_end)
        throw std::invalid_argument("invalid prefill scheduling stop");
    if(checkpoint-position<6 || request_end-checkpoint<6)return nominal_stop;
    if(checkpoint<=nominal_stop && nominal_stop-checkpoint<6)return checkpoint;
    if(checkpoint>nominal_stop && checkpoint-nominal_stop<6 && checkpoint-6-position>=6)
        return checkpoint-6;
    return nominal_stop;
}
inline int ds4_prefill_dependency_endpoint(int interval_end, int request_end,
                                         int checkpoint, int position) {
    if (interval_end <= 0 || request_end < interval_end)
        throw std::invalid_argument("invalid prefill request endpoint");
    return checkpoint > position ? checkpoint : request_end;
}
inline AdaptivePrefillCompletionScope ds4_prefill_completion_scope(int interval_end,int request_end) {
    return interval_end < request_end ? AdaptivePrefillCompletionScope::InternalContinuation
                                     : AdaptivePrefillCompletionScope::ReusablePrefix;
}
inline size_t ds4_prefill_continuation_feature_rows(const std::vector<size_t>&counts,size_t capacity) {
    if(counts.empty())return 0;
    const size_t rows=counts.front();
    if(rows>capacity || !std::all_of(counts.begin(),counts.end(),[&](size_t n){return n==rows;}))return 0;
    return rows;
}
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
