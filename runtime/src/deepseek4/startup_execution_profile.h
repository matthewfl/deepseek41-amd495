#pragma once
#include <cstdint>
namespace luce::deepseek4 {
// Capacity profiles whose complete <=5-row verifier and prefill owner envelopes
// are derived below. This does not authorize a wider batched MTP verifier.
inline bool typed_startup_execution_profile(uint32_t slots, uint32_t context) {
    return (slots == 2 && context >= 4096 && context <= 73728) ||
           (slots == 4 && context == 401408);
}
} // namespace luce::deepseek4
