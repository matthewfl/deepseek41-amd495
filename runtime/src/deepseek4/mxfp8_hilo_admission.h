#pragma once
#include <cstddef>
#include <cstdint>

namespace luce::deepseek4 {
// CPU payload gate only. The caller must bind its immutable admission receipt
// to the exact tensor/owner/device pointer/bytes/shape copied from this payload.
// A backend structural marker alone is not evidence that this scan occurred.
inline bool mxfp8_hilo_payload_admissible(const void *payload, std::size_t bytes) {
    constexpr std::size_t block_bytes = 264;
    if (!payload || !bytes || bytes % block_bytes) return false;
    const auto *p = static_cast<const std::uint8_t *>(payload);
    for (std::size_t offset = 0; offset < bytes; offset += block_bytes) {
        for (unsigned j = 0; j < 256; ++j) {
            const unsigned scale = p[offset + j / 32];
            const unsigned magnitude = p[offset + 8 + j] & 127;
            // The native decoder's E8M0 multiply must itself remain finite.
            if (scale > 246 || magnitude == 127) return false;
            if (!magnitude) continue;
            const unsigned exponent = magnitude >> 3, mantissa = magnitude & 7;
            const int log_mantissa = mantissa >= 4 ? 2 : mantissa >= 2 ? 1 : 0;
            // E4M3 has <=4 significant bits, so a normal decoded BF16 value
            // is exact. Reject BF16 subnormals and overflow rather than round.
            const int bf16_exponent = int(scale) + (exponent ? int(exponent) - 7 : log_mantissa - 9);
            if (bf16_exponent < 1 || bf16_exponent > 254) return false;
        }
    }
    return true;
}
} // namespace luce::deepseek4
