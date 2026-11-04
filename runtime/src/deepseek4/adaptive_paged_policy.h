#pragma once
#include "common/concurrency/seq_engine.h"
#include "common/prefill_attention_mode.h"
#include <stdexcept>
namespace luce::common {
// Bound graph-control metadata consistently for bulk staging and gathered
// decode. Payload storage is still admitted from actual context/slot geometry.
inline constexpr int DS41_ADAPTIVE_MAX_CONTEXT = 524288;
inline bool ds41_adaptive_context_supported(int context) {
    return context > 0 && context <= DS41_ADAPTIVE_MAX_CONTEXT;
}
// Dense bulk staging is implemented for the adaptive local executor; legacy
// paged owners retain their existing exact/sparse capability restriction.
inline bool ds41_paged_prefill_allowed(PrefillAttentionMode mode,bool adaptive) {
    return mode==PrefillAttentionMode::Exact||mode==PrefillAttentionMode::Sparse||
        (adaptive&&mode==PrefillAttentionMode::Dense);
}
inline StepPlanLimits ds41_adaptive_paged_limits(int slots, int decode_rows) {
    if (slots < 1 || slots > 4 || decode_rows < 0 || decode_rows > slots)
        throw std::invalid_argument("invalid adaptive paged cohort");
    const int rows = 5 - decode_rows;
    return {std::min(rows, slots - decode_rows), 1, rows, 1};
}
inline uint64_t ds41_adaptive_request_hash(uint64_t request, uint64_t generation, unsigned slot,
                                           const std::vector<int32_t> &prompt) {
    if (!generation)
        throw std::invalid_argument("zero slot generation");
    uint64_t hash = UINT64_C(1469598103934665603);
    auto mix = [&](uint64_t value) {
        for (int i = 0; i < 8; ++i) {
            hash ^= value & 255;
            hash *= UINT64_C(1099511628211);
            value >>= 8;
        }
    };
    mix(request);
    mix(generation);
    mix(slot);
    for (int32_t token : prompt)
        mix(uint32_t(token));
    return hash ? hash : 1;
}
} // namespace luce::common
