#pragma once
#include <string_view>

namespace luce::common {
// Preserve an explicit stop/EOS, including EOS exactly at the cap. This also
// serves serializers whose emitter was fed tokens before the cap was known.
inline bool completion_is_truncated(std::string_view finish_reason, int tokens,
        int generation_cap, bool ended_on_eos, bool stop_hit,
        bool degenerate_close = false) noexcept {
    return degenerate_close || finish_reason == "length" ||
        ((finish_reason == "stop" || finish_reason == "tool_calls") && !stop_hit && !ended_on_eos &&
         generation_cap >= 0 && tokens >= generation_cap);
}
}
