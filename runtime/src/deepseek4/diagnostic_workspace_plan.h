#pragma once
#include <cstdint>
#include <stdexcept>
namespace luce::deepseek4 {
// Experimental short-context diagnostics, never a 64K performance profile.
// Keep host8GiB and futureMTP8GiB separate. The lower workspace plan is subject
// to measured live memory qualification, not a claim of a hard allocator cap.
inline uint64_t diagnostic_workspace_bytes(int max_context) {
    if (max_context == 0) return 16ull << 30;
    if (max_context < 1 || max_context > 512)
        throw std::invalid_argument("short diagnostic workspace requires context1..512");
    return 8ull << 30;
}
inline bool diagnostic_cache_context_allowed(int admitted, int requested) {
    return admitted == 0 || (requested > 0 && requested <= admitted);
}
}
