#pragma once

#include <algorithm>
#include <charconv>
#include <cctype>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>

namespace luce::common {

// Snapshot live serving knobs once, before loading a model. Unlike legacy
// PFlash experiment flags these affect the supported DS41 request path.
// An injected lookup keeps validation testable without mutating process env.
template<class Config, class Lookup>
bool resolve_serving_environment(Config &config, Lookup lookup, std::string &error) {
    error.clear();
    auto boolean = [&](const char *name, bool &out) {
        const char *raw = lookup(name);
        if (!raw) return true;
        std::string value(raw);
        std::transform(value.begin(), value.end(), value.begin(),
            [](unsigned char c) { return char(std::tolower(c)); });
        if (value == "1" || value == "true" || value == "yes" || value == "on") out = true;
        else if (value == "0" || value == "false" || value == "no" || value == "off") out = false;
        else { error = std::string(name) + " must be a boolean (0/1, false/true, no/yes, off/on)"; return false; }
        return true;
    };
    auto positive = [&](const char *name, int &out) {
        const char *raw = lookup(name);
        if (!raw) return true;
        const std::string_view text(raw);
        int value = 0;
        const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
        if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || value <= 0) {
            error = std::string(name) + " must be a positive integer";
            return false;
        }
        out = value;
        return true;
    };
    if (!boolean("LUCE_PPP", config.ppp_enabled) ||
        !boolean("LUCE_PPP_REARRANGE", config.ppp_rearrange) ||
        !positive("LUCE_PPP_LCP_WINDOW", config.ppp_lcp_window) ||
        !positive("LUCE_PPP_MIN_PIN_TOKENS", config.ppp_min_pin_tokens) ||
        !positive("LUCE_PPP_MAX_EPHEMERAL", config.ppp_max_ephemeral_tokens) ||
        !boolean("LUCE_STALL_TOOL_PREFIX", config.stall_tool_prefix) ||
        !boolean("DS41_TRACE_REQUESTS", config.trace_requests)) return false;
    config.serving_environment_resolved = true;
    return true;
}

template<class Config>
bool resolve_serving_environment(Config &config, std::string &error) {
    return resolve_serving_environment(config, [](const char *name) { return std::getenv(name); }, error);
}
} // namespace luce::common
