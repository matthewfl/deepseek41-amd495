#pragma once
#include <cstdint>
namespace luce::common {
// Fixed V4.1 BF16 artifact: <1 GiB of retained weights. The encoder enforces
// arena plus retained Lt workspace <=2 GiB before allocation. This additive
// bank allowance takes no encoder/model phase-exclusivity credit. Bounded CPU
// image bytes and host rows remain ordinary host allocations under the host guard.
inline constexpr uint64_t DS41_VISION_WEIGHT_LIMIT_BYTES = uint64_t(1) << 30;
inline constexpr uint64_t DS41_VISION_SCRATCH_LIMIT_BYTES = uint64_t(2) << 30;
inline constexpr uint64_t DS41_VISION_WORKSPACE_BYTES =
    DS41_VISION_WEIGHT_LIMIT_BYTES + DS41_VISION_SCRATCH_LIMIT_BYTES;
}
