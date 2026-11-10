#pragma once
#include <cstdint>
#include <array>
namespace luce::deepseek4 {
// Capacity profiles whose complete <=5-row verifier and prefill owner envelopes
// are derived below. This does not authorize a wider batched MTP verifier.
inline bool typed_startup_execution_profile(uint32_t slots, uint32_t context) {
    return (slots == 2 && context >= 4096 && context <= 73728) ||
           (slots == 4 && context == 401408);
}
// Keep the existing four-stream and text tiers intact. A two-slot image
// model retains the full context but can select a smaller proven execution
// floor before displacing baseline payload under host-memory pressure.
inline std::array<int,3> startup_execution_tier_rows(uint32_t slots, bool images) {
    return {4096, 3072, slots == 2 && images ? 1280 : 2048};
}
} // namespace luce::deepseek4
