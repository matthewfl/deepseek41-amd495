#pragma once

#include "http_server.h"

namespace luce::common {

// Message normalization is implemented with API parsing; compression reuses
// that contract when it renders a shortened prompt.
std::vector<ChatMessage> normalize_chat_messages(
    const json & messages, ApiFormat format, ToolMemory & tool_memory,
    bool replay_tool_memory);

// Pure prompt-policy helpers shared with request validation and diagnostics.
inline std::string context_overflow_message(int max_ctx, int prompt_tokens, int max_output) {
    const int requested_tokens = prompt_tokens + max_output;
    return "This model's maximum context length is " + std::to_string(max_ctx) +
           " tokens. However, you requested " + std::to_string(requested_tokens) +
           " tokens (" + std::to_string(prompt_tokens) + " in the messages, " +
           std::to_string(max_output) +
           " in the completion). Please reduce the length of the messages or completion.";
}

inline float pflash_keep_ratio(const ServerConfig & cfg, int n_tokens) {
    if (cfg.pflash_curve.empty()) return cfg.pflash_keep_ratio;
    const auto & curve = cfg.pflash_curve;
    if (n_tokens <= curve.front().first) return curve.front().second;
    if (n_tokens >= curve.back().first)  return curve.back().second;
    for (size_t i = 0; i + 1 < curve.size(); ++i) {
        if (n_tokens <= curve[i + 1].first) {
            float t = (float)(n_tokens - curve[i].first) /
                      (float)(curve[i + 1].first - curve[i].first);
            return curve[i].second + t * (curve[i + 1].second - curve[i].second);
        }
    }
    return curve.back().second;
}

} // namespace luce::common
