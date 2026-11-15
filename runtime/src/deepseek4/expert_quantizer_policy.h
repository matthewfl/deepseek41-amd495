#pragma once
#include <cstddef>

namespace luce::deepseek4::quantization {
// At most sixteen background row workers share one process-wide pool. The
// caller can reserve their private decoded rows inside its physical scratch.
inline constexpr unsigned MaxIq1RowWorkers=16;
inline size_t iq1_row_scratch_bytes(size_t cols) {
    return MaxIq1RowWorkers*cols*sizeof(float)+alignof(float)-1;
}
} // namespace luce::deepseek4::quantization
