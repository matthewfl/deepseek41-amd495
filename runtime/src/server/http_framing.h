#pragma once

#include <cstddef>
#include <string_view>

namespace luce::common::http_detail {

// This server handles one request per connection. Transfer codings are not
// implemented: reject them explicitly rather than accidentally treating a
// chunked body as a bodyless request. Ambiguous lengths are rejected as well.
inline bool request_content_length(std::string_view headers, size_t & length) {
    constexpr size_t max_body = 64 * 1024 * 1024;
    length = 0;
    bool seen_length = false;
    const auto first_line = headers.find('\n');
    if (first_line == std::string_view::npos) return false;
    headers.remove_prefix(first_line + 1);
    while (!headers.empty()) {
        const auto end = headers.find('\n');
        if (end == std::string_view::npos) return false;
        auto line = headers.substr(0, end);
        headers.remove_prefix(end + 1);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        if (line.empty()) return headers.empty();
        const auto colon = line.find(':');
        if (colon == 0 || colon == std::string_view::npos) return false;
        auto name = line.substr(0, colon);
        for (unsigned char c : name) {
            const bool token = (c >= 'a' && c <= 'z') ||
                (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                std::string_view("!#$%&'*+-.^_`|~").find(c) != std::string_view::npos;
            if (!token) return false;
        }
        auto equals = [&](std::string_view expected) {
            if (name.size() != expected.size()) return false;
            for (size_t i = 0; i < name.size(); ++i) {
                const char c = name[i] >= 'A' && name[i] <= 'Z'
                    ? name[i] + ('a' - 'A') : name[i];
                if (c != expected[i]) return false;
            }
            return true;
        };
        auto value = line.substr(colon + 1);
        for (unsigned char c : value) {
            if ((c < 32 && c != '\t') || c == 127) return false;
        }
        if (equals("transfer-encoding")) return false;
        if (!equals("content-length")) continue;
        if (seen_length) return false;
        seen_length = true;
        while (!value.empty() && (value.front() == ' ' || value.front() == '\t')) value.remove_prefix(1);
        while (!value.empty() && (value.back() == ' ' || value.back() == '\t')) value.remove_suffix(1);
        if (value.empty()) return false;
        for (char c : value) {
            if (c < '0' || c > '9') return false;
            const size_t digit = static_cast<size_t>(c - '0');
            if (length > (max_body - digit) / 10) return false;
            length = length * 10 + digit;
        }
    }
    return false;
}

} // namespace luce::common::http_detail
