#include "completion_status.h"
// HTTP server implementation.
//
// Core infrastructure: socket listen/accept, client threads, HTTP parsing,
// job queue, worker thread with SSE streaming and disconnect detection.

// On Windows, winsock2.h must be included BEFORE windows.h (which comes
// transitively via internal.h → http_server.h). Classic MSVC ordering.
#if defined(_WIN32)
#if !defined(NOMINMAX)
#define NOMINMAX
#endif
#if !defined(WIN32_LEAN_AND_MEAN)
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#endif

#include "http_server.h"
#include "prompt_preparer.h"
#include "compiled_grammar_cache.h"
#include "image_input.h"
#include "engine/luce_engine.h"
#include "admission.h"
#include "luce.h"
#include "common/concurrency/seq_engine.h"
#include "common/model_capabilities.h"
#include "response_error.h"
#include "response_writer.h"
#include "serving_environment.h"
#include "worker_boundary.h"
#include "http_framing.h"
#include "sse_emitter.h"
#include "prompt_normalize.h"
#include "tool_hint.h"
#include "tool_parser.h"
#include "json_schema_grammar.h"
#include "pin_friendly_prompt.h"
#include "common/kv_rotation.h"
#include "common/sha1.h"
#include "pflash/pflash_selection.h"

#ifdef LUCE_HAS_CURL
#include <curl/curl.h>
#endif

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>

using luce::common::SocketHandle;

#if defined(_WIN32)
#include <io.h>
#include <sys/stat.h>
typedef long ssize_t;
#define MSG_NOSIGNAL   0
#define MSG_DONTWAIT   0
#define SHUT_RDWR      SD_BOTH
#define socklen_t      int
#define poll(fds,nfds,timeout)  WSAPoll(fds,nfds,timeout)
// Replace fcntl(F_GETFL) / fcntl(F_SETFL, O_NONBLOCK) with ioctlsocket
static inline bool sock_set_nonblock(SocketHandle fd) { u_long m = 1; return ioctlsocket(fd, FIONBIO, &m) == 0; }
static inline void socket_close(SocketHandle fd) { closesocket(fd); }
#define SETSOCKOPT_CAST (const char *)
static inline const char* sock_strerror() {
    static thread_local char buf[64];
    // On Windows, use FormatMessage for WSA errors
    snprintf(buf, sizeof(buf), "WSA error %d", WSAGetLastError());
    return buf;
}
static inline int  sock_errno()          { return WSAGetLastError(); }
static inline bool sock_is_eintr (int e) { return e == WSAEINTR; }
static inline bool sock_is_eagain(int e) { return e == WSAEWOULDBLOCK; }
#else
#include <fcntl.h>
#include <sys/stat.h>
static inline bool sock_set_nonblock(SocketHandle fd) { int f = fcntl(fd, F_GETFL, 0); return f >= 0 && fcntl(fd, F_SETFL, f | O_NONBLOCK) == 0; }
static inline void socket_close(SocketHandle fd) { ::close(fd); }
#define SETSOCKOPT_CAST  /* empty on POSIX */
#include <unistd.h>
static inline const char* sock_strerror() { return strerror(errno); }
static inline int  sock_errno()          { return errno; }
static inline bool sock_is_eintr (int e) { return e == EINTR; }
static inline bool sock_is_eagain(int e) { return e == EAGAIN || e == EWOULDBLOCK; }
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace luce::common {

using response_writer::TokenDelivery;
using response_writer::classify_generated_token;
using response_writer::build_non_streaming_response;

namespace {
constexpr auto kClientMonitorInterval = std::chrono::milliseconds(250);
constexpr auto kSseHeartbeatInterval = std::chrono::seconds(15);
constexpr auto kReadClosedProbeInterval = std::chrono::seconds(1);
constexpr char kSseHeartbeat[] = ": keep-alive\n\n";
}

namespace http_detail {

bool validate_pflash_environment(std::string & error) {
    luce::pflash::PFlashSelectionConfig selection;
    if (!luce::pflash::resolve_pflash_selection(1 << 16, 32, selection, error)) {
        return false;
    }
    for (const char * name : {
            "PFLASH_CHAT_VIEW", "PFLASH_CHAT_RECALL", "PFLASH_SELECT_PARAGRAPH_JOIN",
            "PFLASH_AGENT_PASTE", "PFLASH_ARRIVE", "PFLASH_FAIL_CLOSED",
            "PFLASH_DRAFTER_TRIM_POOL", "PFLASH_SESSION_OFFLOAD_PINNED",
            "PFLASH_QWEN35_LEGACY_SCORER", "PFLASH_SELECT_QUERY_PROBE_STUB"}) {
        const char * raw = std::getenv(name);
        if (raw && *raw && std::strcmp(raw, "0") != 0 && std::strcmp(raw, "1") != 0) {
            error = std::string(name) + " must be 0 or 1";
            return false;
        }
    }
    if (const char * raw = std::getenv("PFLASH_ADMISSION"); raw && *raw &&
            std::strcmp(raw, "length") != 0 && std::strcmp(raw, "cache") != 0) {
        error = "PFLASH_ADMISSION must be length or cache";
        return false;
    }
    const struct { const char * name; long minimum; } integers[] = {
        {"PFLASH_CHAT_SKELETON_TOKENS", 0},
        {"PFLASH_CHAT_COMPRESS_NEW_TOKENS", 1},
        {"PFLASH_CHAT_HISTORY_QUERIES", 0},
        {"PFLASH_CHAT_REBUILD_MIN_TOKENS", 0},
        {"PFLASH_DRAFTER_SESSIONS", 0},
    };
    for (const auto & flag : integers) {
        const char * raw = std::getenv(flag.name);
        if (!raw || !*raw) continue;
        errno = 0;
        char * end = nullptr;
        const long value = std::strtol(raw, &end, 10);
        if (errno == ERANGE || end == raw || *end != '\0' || value < flag.minimum) {
            error = std::string(flag.name) + " must be an integer >= " +
                std::to_string(flag.minimum);
            return false;
        }
    }
    if (const char * raw = std::getenv("PFLASH_CHAT_REBUILD_RATIO"); raw && *raw) {
        errno = 0;
        char * end = nullptr;
        const double value = std::strtod(raw, &end);
        if (errno == ERANGE || end == raw || *end != '\0' ||
            !std::isfinite(value) || value < 0.0) {
            error = "PFLASH_CHAT_REBUILD_RATIO must be a finite number >= 0";
            return false;
        }
    }
    const auto set = [](const char * name) {
        const char * raw = std::getenv(name);
        return raw && *raw;
    };
    const bool grid = set("PFLASH_QUERY_GRID");
    if (grid && (!selection.query_probe || !set("PFLASH_QUERY_GRID_OUT"))) {
        error = "PFLASH_QUERY_GRID needs PFLASH_SELECT_QUERY_PROBE=1 and PFLASH_QUERY_GRID_OUT";
        return false;
    }
    if ((selection.query.any() || grid) && !set("PFLASH_SEGMENT_PROBE_GGUF")) {
        error = "PFLASH_QUERY_CANDIDATES / PFLASH_QUERY_PIN / PFLASH_QUERY_GRID need PFLASH_SEGMENT_PROBE_GGUF";
        return false;
    }
    if ((selection.query.any() || grid) && set("PFLASH_REQUEST_STAGE2_GGUF")) {
        error = "PFLASH_QUERY_CANDIDATES / PFLASH_QUERY_PIN / PFLASH_QUERY_GRID do not combine with PFLASH_REQUEST_STAGE2_GGUF";
        return false;
    }
    return true;
}

PeerSocketState inspect_peer_socket(SocketHandle fd) {
    struct pollfd pfd = {fd, POLLIN, 0};
#if defined(POLLRDHUP)
    pfd.events |= POLLRDHUP;
#endif

    int ret;
    do {
        ret = poll(&pfd, 1, 0);
    } while (ret < 0 && sock_is_eintr(sock_errno()));
    if (ret == 0) return PeerSocketState::Connected;
    if (ret < 0 || (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) {
        return PeerSocketState::Disconnected;
    }
    bool read_closed = false;
#if defined(POLLRDHUP)
    read_closed = (pfd.revents & POLLRDHUP) != 0;
#endif
    if (!(pfd.revents & POLLIN)) {
        return read_closed ? PeerSocketState::ReadClosed
                           : PeerSocketState::Connected;
    }

    char byte = 0;
    const ssize_t n = recv(fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) return PeerSocketState::ReadClosed;
    if (n > 0) return PeerSocketState::Connected;
    const int error = sock_errno();
    return (sock_is_eintr(error) || sock_is_eagain(error))
        ? PeerSocketState::Connected
        : PeerSocketState::Disconnected;
}

bool sse_chunk_has_done(
        std::string & partial_line, const char * data, size_t size) {
    static constexpr char kDoneLine[] = "data: [DONE]";
    static constexpr size_t kDoneLineSize = sizeof(kDoneLine) - 1;

    bool found = false;
    for (size_t i = 0; i < size; ++i) {
        const char ch = data[i];
        if (ch == '\r' || ch == '\n') {
            found = found || partial_line == kDoneLine;
            partial_line.clear();
        } else if (partial_line.size() <= kDoneLineSize) {
            // One byte beyond the marker length is an overflow sentinel. It
            // prevents a non-terminal SSE line from growing without bound.
            partial_line.push_back(ch);
        }
    }
    return found;
}

HeartbeatSendResult try_send_sse_heartbeat(
        SocketHandle fd, size_t & offset) {
    constexpr size_t heartbeat_size = sizeof(kSseHeartbeat) - 1;
    if (offset > heartbeat_size) {
        offset = 0;
        return HeartbeatSendResult::Disconnected;
    }
    while (offset < heartbeat_size) {
        const ssize_t n = send(
            fd, kSseHeartbeat + offset, heartbeat_size - offset,
            MSG_NOSIGNAL | MSG_DONTWAIT);
        if (n > 0) {
            offset += (size_t)n;
            continue;
        }
        if (n < 0) {
            const int error = sock_errno();
            if (sock_is_eintr(error)) continue;
            if (sock_is_eagain(error)) return HeartbeatSendResult::Retry;
        }
        offset = 0;
        return HeartbeatSendResult::Disconnected;
    }
    offset = 0;
    return HeartbeatSendResult::Complete;
}

}  // namespace http_detail

static bool prompt_ends_in_open_think(const std::string & prompt) {
    static constexpr const char * kThinkOpen = "<think>";
    static constexpr size_t kThinkOpenLen = 7;
    size_t end = prompt.size();
    while (end > 0) {
        char c = prompt[end - 1];
        if (c != ' ' && c != '\n' && c != '\r' && c != '\t') break;
        --end;
    }
    return end >= kThinkOpenLen &&
           prompt.compare(end - kThinkOpenLen, kThinkOpenLen, kThinkOpen) == 0;
}

namespace http_detail {

int flowkv_activation_threshold(const ServerConfig & config) {
    return config.pflash_mode == ServerConfig::PflashMode::ALWAYS
        ? kFlowKvInertMinTokens
        : std::max(kFlowKvInertMinTokens, config.pflash_threshold);
}

bool flowkv_should_activate(const ServerConfig & config,
                            int aged_token_estimate) {
    return aged_token_estimate >= flowkv_activation_threshold(config);
}

float resolve_pflash_keep_ratio(float configured_ratio,
                                const std::string & session_id,
                                const HttpServerSessions & sessions) {
    // A session adapts from the configured (curve) ratio: until its first
    // acceptance feedback it keeps that ratio, afterwards the controller's.
    return session_id.empty()
        ? configured_ratio
        : sessions.get_keep_ratio(session_id, configured_ratio);
}

bool should_clamp_flowkv_disk_cache(
        bool flowkv, const DiskPrefixCachePolicy & policy) {
    return flowkv && policy.compress;
}

bool ends_with_tool_result(const std::vector<ChatMessage> & messages) {
    for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
        if (it->role == "system") continue;
        return it->role == "tool" || it->role == "function";
    }
    return false;
}

bool canonical_turn_matches_checkpoint(
        const std::vector<int32_t> & prompt,
        const std::vector<int32_t> & completed_turn,
        int checkpoint) {
    return checkpoint > 0 && checkpoint <= (int) prompt.size() &&
           checkpoint < (int) completed_turn.size() &&
           std::equal(prompt.begin(), prompt.begin() + checkpoint,
                      completed_turn.begin());
}

bool canonical_assistant_content(
        const std::string & generation_prompt,
        const std::string & sentinel_rendered,
        const std::string & sentinel,
        const std::string & generated_text,
        std::string & content) {
    const size_t pos = sentinel_rendered.find(sentinel);
    if (pos == std::string::npos ||
        sentinel_rendered.find(sentinel, pos + 1) != std::string::npos) {
        return false;
    }
    const std::string assistant_head = sentinel_rendered.substr(0, pos);
    if (generation_prompt.compare(0, assistant_head.size(), assistant_head) != 0) {
        return false;
    }
    content = generation_prompt.substr(assistant_head.size()) + generated_text;
    return true;
}

}  // namespace http_detail

// ─── curl helpers for upstream proxy ─────────────────────────────────────
#ifdef LUCE_HAS_CURL

struct CurlWriteCtx {
    bool streaming;
    bool first_chunk;
    bool chat_rewrite;   // rewrite completions → chat format
    std::string buffer;  // accumulates non-streaming response
    std::string sse_partial_line;
    std::string response_id;
    std::string model;
    std::function<bool(const void *, size_t)> send_bytes;
    std::function<void()> stop_stream;
    std::function<bool()> cancelled;
};

static size_t curl_write_passthrough(char * ptr, size_t size, size_t nmemb, void * userdata) {
    size_t total = size * nmemb;
    auto * ctx = static_cast<CurlWriteCtx *>(userdata);
    if (ctx->streaming) {
        if (http_detail::sse_chunk_has_done(
                ctx->sse_partial_line, ptr, total)) {
            ctx->stop_stream();
        }
        if (!ctx->send_bytes(ptr, total)) return 0;
    } else {
        ctx->buffer.append(ptr, total);
    }
    return total;
}

static size_t curl_write_rewrite(char * ptr, size_t size, size_t nmemb, void * userdata) {
    size_t total = size * nmemb;
    auto * ctx = static_cast<CurlWriteCtx *>(userdata);

    if (!ctx->streaming) {
        ctx->buffer.append(ptr, total);
        return total;
    }

    // Streaming: rewrite completions SSE chunks → chat completions format.
    ctx->buffer.append(ptr, total);
    std::string & buf = ctx->buffer;
    size_t pos = 0;
    while (true) {
        size_t nl = buf.find('\n', pos);
        if (nl == std::string::npos) break;
        std::string line = buf.substr(pos, nl - pos);
        pos = nl + 1;
        if (line.empty() || line == "\r") {
            std::string out = "\n";
            if (!ctx->send_bytes(out.data(), out.size())) return 0;
            continue;
        }
        if (line.size() > 0 && line.back() == '\r') line.pop_back();
        if (line.rfind("data: ", 0) != 0) {
            line += "\n";
            if (!ctx->send_bytes(line.data(), line.size())) return 0;
            continue;
        }
        std::string payload = line.substr(6);
        if (payload == "[DONE]") {
            std::string out = "data: [DONE]\n\n";
            ctx->stop_stream();
            if (!ctx->send_bytes(out.data(), out.size())) return 0;
            continue;
        }
        try {
            auto j = json::parse(payload);
            j["object"] = "chat.completion.chunk";
            if (j.contains("choices") && j["choices"].is_array()) {
                for (auto & c : j["choices"]) {
                    json delta;
                    if (ctx->first_chunk) {
                        delta["role"] = "assistant";
                        ctx->first_chunk = false;
                    }
                    if (c.contains("text")) {
                        delta["content"] = c["text"];
                        c.erase("text");
                    }
                    c["delta"] = delta;
                    c.erase("index"); // re-add below
                    if (!c.contains("index")) c["index"] = 0;
                }
            }
            std::string out = "data: " + j.dump() + "\n\n";
            if (!ctx->send_bytes(out.data(), out.size())) return 0;
        } catch (...) {
            std::string out = line + "\n";
            if (!ctx->send_bytes(out.data(), out.size())) return 0;
        }
    }
    buf.erase(0, pos);
    return total;
}

static json rewrite_completions_to_chat(const json & comp_resp) {
    json chat_resp;
    chat_resp["id"] = comp_resp.value("id", "");
    chat_resp["object"] = "chat.completion";
    chat_resp["created"] = comp_resp.value("created", 0);
    chat_resp["model"] = comp_resp.value("model", "");
    if (comp_resp.contains("usage")) chat_resp["usage"] = comp_resp["usage"];
    json choices = json::array();
    if (comp_resp.contains("choices") && comp_resp["choices"].is_array()) {
        for (const auto & c : comp_resp["choices"]) {
            json choice;
            choice["index"] = c.value("index", 0);
            choice["finish_reason"] = c.value("finish_reason", "stop");
            json msg = {{"role", "assistant"}, {"content", c.value("text", "")}};
            choice["message"] = msg;
            choices.push_back(choice);
        }
    }
    chat_resp["choices"] = choices;
    return chat_resp;
}

static int curl_progress_cancelled(
        void * userdata, curl_off_t, curl_off_t, curl_off_t, curl_off_t) {
    auto * ctx = static_cast<CurlWriteCtx *>(userdata);
    return ctx->cancelled && ctx->cancelled() ? 1 : 0;
}

static bool curl_forward(const std::string & url,
                         const std::string & api_key, const json & body,
                         bool streaming, bool rewrite_to_chat,
                         const std::string & response_id,
                         const std::string & model,
                         std::function<bool(const void *, size_t)> send_bytes,
                         std::function<void()> stop_stream,
                         std::function<bool()> cancelled) {
    CURL * curl = curl_easy_init();
    if (!curl) return false;

    std::string body_str = body.dump();

    struct curl_slist * headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");
    if (!api_key.empty()) {
        std::string auth = "Authorization: Bearer " + api_key;
        headers = curl_slist_append(headers, auth.c_str());
    }

    CurlWriteCtx ctx;
    ctx.streaming = streaming;
    ctx.first_chunk = true;
    ctx.chat_rewrite = rewrite_to_chat;
    ctx.response_id = response_id;
    ctx.model = model;
    ctx.send_bytes = std::move(send_bytes);
    ctx.stop_stream = std::move(stop_stream);
    ctx.cancelled = std::move(cancelled);

    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body_str.c_str());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, (long)body_str.size());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 30L);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 3600L);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &ctx);
    curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
    curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, curl_progress_cancelled);
    curl_easy_setopt(curl, CURLOPT_XFERINFODATA, &ctx);

    if (rewrite_to_chat) {
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, curl_write_rewrite);
    } else {
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, curl_write_passthrough);
    }

    CURLcode res = curl_easy_perform(curl);
    if (streaming) ctx.stop_stream();

    bool response_sent = true;
    if (!streaming && res == CURLE_OK) {
        // Non-streaming: send accumulated response.
        if (rewrite_to_chat) {
            try {
                json resp = json::parse(ctx.buffer);
                json chat_resp = rewrite_completions_to_chat(resp);
                std::string out = chat_resp.dump();
                std::string http =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: application/json\r\n"
                    "Content-Length: " + std::to_string(out.size()) + "\r\n"
                    "\r\n" + out;
                response_sent = ctx.send_bytes(http.data(), http.size());
            } catch (...) {
                std::string http =
                    "HTTP/1.1 502 Bad Gateway\r\n"
                    "Content-Type: application/json\r\n"
                    "\r\n{\"error\":\"upstream response parse failed\"}";
                response_sent = ctx.send_bytes(http.data(), http.size());
            }
        } else {
            std::string http =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: application/json\r\n"
                "Content-Length: " + std::to_string(ctx.buffer.size()) + "\r\n"
                "\r\n" + ctx.buffer;
            response_sent = ctx.send_bytes(http.data(), http.size());
        }
    }

    curl_slist_free_all(headers);
    curl_easy_cleanup(curl);
    return res == CURLE_OK && response_sent;
}
#endif // LUCE_HAS_CURL

// ─── /props constants ───────────────────────────────────────────────────
//
// SERVER_NAME / SERVER_VERSION mirror the Python server's identity strings
// so cross-server consumers (autotune, dashboards) see a stable
// `build_info` shape. Bump PROPS_SCHEMA on breaking changes only:
//   - field renamed
//   - field removed
//   - existing field's semantics change (units, nullability, type)
// Do NOT bump for additive changes (new fields, new sections).
static constexpr int  kPropsSchema  = 2;
static constexpr char kServerName[] = "luce-dflash";
#ifndef LUCE_SERVER_VERSION
#define LUCE_SERVER_VERSION "0.0.0+cpp"
#endif

// API endpoint registry served by /props. Keep in sync with the route
// handlers in handle_client() and route_request().
static const std::vector<std::string> kApiEndpoints = {
    "GET /health",
    "POST /admin/experts/rollback",
    "GET /admin/experts/rollback/{operation}",
    "GET /admin/experts/{layer}/{expert}",
    "GET /props",
    "GET /status",
    "GET /status/events",
    "GET /status/json",
    "GET /v1/models",
    "POST /v1/chat/completions",
    "POST /v1/messages",
    "POST /v1/messages/count_tokens",
    "POST /v1/responses",
};

// ─── Utilities ──────────────────────────────────────────────────────────

static std::string generate_id(const char * prefix) {
    static std::atomic<uint64_t> counter{0};
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s_%016llx",
                  prefix, (unsigned long long)counter.fetch_add(1));
    return buf;
}

static size_t json_array_size(const json & value) {
    return value.is_array() ? value.size() : 0;
}

int resolve_max_output_tokens(const json & body, int default_max_tokens) {
    // OpenAI-compatible clients (e.g. PocketPal's "Unlimited") send
    // max_completion_tokens: -1 to mean "no explicit limit"; 0 is also
    // invalid as a budget. Treat non-positive values as unset so they
    // fall back to the server default instead of yielding zero tokens.
    auto field_or_default = [&](const char * key) {
        const int value = body.at(key).get<int>();
        return value > 0 ? value : default_max_tokens;
    };
    if (body.contains("max_tokens")) {
        return field_or_default("max_tokens");
    }
    if (body.contains("max_output_tokens")) {
        return field_or_default("max_output_tokens");
    }
    if (body.contains("max_completion_tokens")) {
        return field_or_default("max_completion_tokens");
    }
    return default_max_tokens;
}

bool ppp_prefers_tools_boundary(bool ppp_enabled, bool has_tools) {
    return ppp_enabled && has_tools;
}

const std::vector<int32_t> & ppp_tool_prefix_source(
        bool compressed, const std::vector<int32_t> & request_tokens,
        const std::vector<int32_t> & served_tokens) {
    return compressed ? request_tokens : served_tokens;
}

// Sampler parameters. When the request omits a value, fall back to the
// model card's sampling defaults (spec §3.3); when the card doesn't
// supply one either, use the hard-coded default.
SamplerCfg parse_request_sampler(const json & body,
                                 const SamplingDefaults & defaults) {
    SamplerCfg sampler;
    sampler.temp = body.value(
        "temperature", defaults.has_temperature ? defaults.temperature : 0.0f);
    sampler.top_p = body.value(
        "top_p", defaults.has_top_p ? defaults.top_p : 1.0f);
    sampler.top_k = body.value(
        "top_k", defaults.has_top_k ? defaults.top_k : 0);
    if (body.contains("seed")) {
        sampler.seed = body["seed"].get<uint64_t>();
    }

    // OpenAI-style additive penalties.
    sampler.freq_pen = body.value("frequency_penalty", 0.0f);
    sampler.pres_pen = body.value(
        "presence_penalty",
        defaults.has_presence_penalty ? defaults.presence_penalty : 0.0f);
    // HuggingFace-style multiplicative repetition penalty (also used by
    // vLLM, llama.cpp, etc.). Accepts both "repetition_penalty" and the
    // shorter "rep_pen" for daemon compatibility.
    sampler.rep_pen = body.value(
        "repetition_penalty",
        body.value("rep_pen",
                   defaults.has_repetition_penalty
                       ? defaults.repetition_penalty
                       : 1.0f));
    if (body.contains("rep_window")) {
        sampler.rep_window = body["rep_window"].get<int>();
    }
    return sampler;
}

void apply_no_thinking_sampler_defaults(const json & body,
                                        const SamplingDefaults & no_thinking,
                                        SamplerCfg & sampler) {
    // Mirrors the body-key checks in parse_request_sampler: only backfill a
    // field the request left unset, and only when the card actually
    // supplied a no-thinking value for it.
    if (no_thinking.has_temperature && !body.contains("temperature")) {
        sampler.temp = no_thinking.temperature;
    }
    if (no_thinking.has_top_p && !body.contains("top_p")) {
        sampler.top_p = no_thinking.top_p;
    }
    if (no_thinking.has_top_k && !body.contains("top_k")) {
        sampler.top_k = no_thinking.top_k;
    }
    if (no_thinking.has_presence_penalty && !body.contains("presence_penalty")) {
        sampler.pres_pen = no_thinking.presence_penalty;
    }
    if (no_thinking.has_repetition_penalty &&
        !body.contains("repetition_penalty") && !body.contains("rep_pen")) {
        sampler.rep_pen = no_thinking.repetition_penalty;
    }
}

json require_messages_array(const json & body) {
    if (!body.contains("messages") || !body["messages"].is_array() ||
        body["messages"].empty()) {
        throw std::invalid_argument("messages must be a non-empty array");
    }
    return body["messages"];
}

static const json * find_tool_function(const json & tools,
                                       const std::string & name) {
    if (!tools.is_array() || name.empty()) return nullptr;
    for (const auto & tool : tools) {
        if (!tool.contains("function") || !tool["function"].is_object()) {
            continue;
        }
        const json & fn = tool["function"];
        if (fn.value("name", "") == name) return &fn;
    }
    return nullptr;
}

static std::string first_tool_parameter_name(const json & function_def) {
    const auto & params = function_def.value("parameters", json::object());
    if (params.contains("required") && params["required"].is_array()) {
        for (const auto & name : params["required"]) {
            if (name.is_string()) return name.get<std::string>();
        }
    }
    if (params.contains("properties") && params["properties"].is_object()) {
        for (const auto & item : params["properties"].items()) {
            return item.key();
        }
    }
    return "";
}

static const json * select_stall_recovery_function(const json & tools,
                                                   const json & tool_choice) {
    if (!tools.is_array() || tools.empty()) return nullptr;

    if (tool_choice.is_object() && tool_choice.contains("function") &&
        tool_choice["function"].is_object()) {
        const std::string forced_name =
            tool_choice["function"].value("name", "");
        // If the request forced a concrete function, recovery must honor it;
        // falling back to terminal here would synthesize invalid tool XML.
        return find_tool_function(tools, forced_name);
    }

    if (tool_choice.is_string() && tool_choice.get<std::string>() == "required" &&
        tools.size() == 1 && tools[0].contains("function") &&
        tools[0]["function"].is_object()) {
        return &tools[0]["function"];
    }

    if (const json * terminal = find_tool_function(tools, "terminal")) {
        return terminal;
    }
    if (tools.size() == 1 && tools[0].contains("function") &&
        tools[0]["function"].is_object()) {
        return &tools[0]["function"];
    }
    return nullptr;
}

static std::string build_stall_tool_prefix(const json & tools,
                                           const json & tool_choice) {
    const json * function_def =
        select_stall_recovery_function(tools, tool_choice);
    if (!function_def) return "\n<function=";

    const std::string name = function_def->value("name", "");
    if (name.empty()) return "\n<function=";

    std::string prefix = "\n<function=" + name + ">\n";
    std::string param = first_tool_parameter_name(*function_def);
    if (!param.empty()) {
        prefix += "<parameter=" + param + ">\n";
    }
    return prefix;
}

// Build the /props response body.
//
// Non-static so unit tests can call it directly (declared in http_server.h).
json build_props_body(const ServerConfig & config,
                      const PrefixCache & prefix_cache,
                      const ToolMemory & tool_memory) {
    // arch-gated capabilities (mirrors Python _capabilities()).
    const bool is_qwen = (config.arch.rfind("qwen", 0) == 0);
    const bool is_deepseek4 = (arch_is_deepseek4_family(config.arch));
    const bool reasoning_supported = is_qwen || is_deepseek4;
    const bool speculative_supported = is_qwen || is_deepseek4;
    const bool tools_supported = is_qwen || arch_is_deepseek4_family(config.arch);

    auto pcs  = prefix_cache.stats();
    auto pcfs = prefix_cache.full_stats();
    auto tms  = tool_memory.stats();

    const bool pflash_enabled =
        (config.pflash_mode != ServerConfig::PflashMode::OFF);
    // speculative_mode reports the *active* path, not arch capability. A
    // Qwen-family model started without --ddtree has the capability but no
    // active speculative decode, so it must report "off" — otherwise clients
    // see `speculative_mode == "dflash"` paired with `speculative.enabled ==
    // false` and the two contradict (codex review feedback on 8d6ff04).
    std::string speculative_mode;
    if (pflash_enabled)                    speculative_mode = "pflash";
    else if (config.speculative_enabled)   speculative_mode = is_deepseek4 ? "mtp" : "dflash";
    else                                   speculative_mode = "off";

    // Spec §4.2: the five-tier vocabulary (low | medium | high | x-high | max)
    // all activate the phase-1 envelope. Advertise the full set when the
    // arch supports reasoning so clients can negotiate the higher tiers.
    json reasoning_efforts = json::array();
    if (is_qwen) {
        reasoning_efforts.push_back("low");
        reasoning_efforts.push_back("medium");
        reasoning_efforts.push_back("high");
        reasoning_efforts.push_back("x-high");
        reasoning_efforts.push_back("max");
    } else if (is_deepseek4) {
        reasoning_efforts.push_back("low");
        reasoning_efforts.push_back("high");
        reasoning_efforts.push_back("max");
    }

    json server = {
        {"name",         kServerName},
        {"version",      LUCE_SERVER_VERSION},
        {"props_schema", kPropsSchema},
    };

    json pflash;
    if (!pflash_enabled) {
        pflash = {
            {"enabled",      false},
            {"mode",         "off"},
            {"threshold",    nullptr},
            {"keep_ratio",   nullptr},
            {"drafter_gguf", nullptr},
            {"skip_park",    nullptr},
            {"bsa_enabled",  nullptr},
            {"bsa_alpha",    nullptr},
            {"lm_head_fix",  nullptr},
            {"draft_residency", draft_residency_policy_name(config.draft_residency)},
        };
    } else {
        const char * bsa_env = std::getenv("LUCE_FP_USE_BSA");
        const char * alpha_env = std::getenv("LUCE_FP_ALPHA");
        const char * lmfix_env = std::getenv("LUCE_LM_HEAD_FIX");
        json bsa_alpha = nullptr;
        if (alpha_env && *alpha_env) {
            try { bsa_alpha = std::stod(alpha_env); }
            catch (const std::exception &) { bsa_alpha = nullptr; }
        }
        std::string mode_str =
            (config.pflash_mode == ServerConfig::PflashMode::AUTO)   ? "auto"   :
            (config.pflash_mode == ServerConfig::PflashMode::ALWAYS) ? "always" : "off";
        pflash = {
            {"enabled",      true},
            {"mode",         mode_str},
            {"threshold",    config.pflash_threshold},
            {"keep_ratio",   config.pflash_keep_ratio},
            {"drafter_gguf", config.pflash_drafter_path.empty()
                              ? json(nullptr)
                              : json(config.pflash_drafter_path)},
            {"skip_park",    config.pflash_skip_park},
            {"bsa_enabled",  (bsa_env != nullptr && *bsa_env && std::strcmp(bsa_env, "0") != 0)},
            {"bsa_alpha",    bsa_alpha},
            {"lm_head_fix",  (lmfix_env != nullptr && *lmfix_env && std::strcmp(lmfix_env, "0") != 0)},
            {"draft_residency", draft_residency_policy_name(config.draft_residency)},
        };
    }

    // Reflect actual sampler defaults the server applies when a request
    // omits the field — these come from the loaded model card's sampling
    // section (spec §3.3), not from a hard-coded greedy fallback. Clients
    // that read /props to pick their sampling shape were getting greedy
    // here regardless of what the model card said, which caused gemma4
    // benchmarks to silently run at temp=0 (degenerate-decode collapse)
    // when the model card specifies temp=1.0/top_p=0.95/top_k=64.
    const auto & smp = config.sampler_defaults;
    json body = {
        {"default_generation_settings", {
            {"n_ctx",          config.max_ctx},
            {"temperature",    smp.has_temperature        ? smp.temperature        : 0.0f},
            {"top_p",          smp.has_top_p              ? smp.top_p              : 1.0f},
            {"top_k",          smp.has_top_k              ? smp.top_k              : 0},
            {"min_p",          smp.has_min_p              ? smp.min_p              : 0.0f},
            {"repeat_penalty", smp.has_repetition_penalty ? smp.repetition_penalty : 1.0f},
        }},
        {"model_alias", config.model_name},
        {"model_path",  config.model_path},
        {"build_info",  std::string(kServerName) + " v" LUCE_SERVER_VERSION
                        " props_schema=" + std::to_string(kPropsSchema)},
        {"speculative_mode", speculative_mode},
        {"server", server},
        {"model", {
            {"arch",         config.arch},
            {"draft_path",   config.draft_path.empty() ? json(nullptr) : json(config.draft_path)},
            {"tokenizer_id", config.tokenizer_id.empty() ? json(nullptr) : json(config.tokenizer_id)},
        }},
        {"runtime", {
            {"backend",         config.runtime_backend.empty() ? "cuda" : config.runtime_backend},
            {"fa_window",       config.fa_window},
            {"kv_cache_k",      config.kv_cache_k},
            {"kv_cache_v",      config.kv_cache_v},
            {"lazy_draft",      config.lazy_draft},
            {"draft_residency", draft_residency_policy_name(config.draft_residency)},
            {"target_sharding", config.target_sharding},
            // Prefill chunk size (bargs.chunk). Surfaced so snapshot
            // tooling captures the full config — bench consumers
            // (server/scripts/bench_http_capability.py) read
            // /props.runtime wholesale into result.json.server_info.
            {"chunk",           config.chunk},
            {"continuous_batching", {
                {"admission_coalesce_ms", config.admission_coalesce_ms},
                {"decode_kv_offload_bytes", config.decode_kv_offload_bytes},
            }},
            // Device placement strings (e.g. "auto:0", "cuda:0"). Empty
            // string when no draft model is loaded.
            {"target_device",   config.target_device},
            {"draft_device",    config.draft_device.empty() ? json(nullptr) : json(config.draft_device)},
        }},
        {"reasoning", {
            {"supported",         reasoning_supported},
            {"default",           nullptr},
            {"supported_efforts", reasoning_efforts},
            {"native_effort_range", config.arch=="deepseek41"
                ? json{{"min",1},{"max",100},{"encoding","string"}} : json(nullptr)},
            {"effort_aliases", config.arch=="deepseek41"
                ? json{{"minimal","low"},{"medium","high"},{"xhigh","high"},{"x-high","max"}}
                : json(nullptr)},
        }},
        // `model_card`: 1:1 with the on-disk sidecar JSON when one was
        // loaded; null when family fallback or hard fallback was used.
        // Validates against share/model_cards/_schema.json. The `source`
        // field here is the upstream model-card URL (authored in the
        // sidecar) — NOT a filepath. See spec §4.9.
        {"model_card", config.model_card_json.is_null()
                           ? json(nullptr)
                           : config.model_card_json},
        // `budget_envelope`: runtime-resolved values driving the
        // thinking-budget envelope. May differ from the authored card
        // values because of CLI overrides and max_ctx-based tier clamping
        // (spec §3.5). Always emitted regardless of model_card source.
        // See spec §4.2.
        {"budget_envelope", {
            {"model_card_source",       config.model_card_source_label},
            {"default_max_tokens",      config.default_max_tokens},
            {"hard_limit_reply_budget", config.hard_limit_reply_budget},
            {"think_max_tokens",        config.think_max_tokens},
            {"effort_tiers", {
                {"low",    config.effort_tiers.low},
                {"medium", config.effort_tiers.medium},
                {"high",   config.effort_tiers.high},
                {"x-high", config.effort_tiers.x_high},
                {"max",    config.effort_tiers.max},
            }},
        }},
        {"speculative", {
            {"enabled",       config.speculative_enabled},
            {"ddtree_budget", config.speculative_enabled && !is_deepseek4
                                ? json(config.ddtree_budget) : json(nullptr)},
        }},
        {"sampling", {
            {"capabilities", {
                {"supports_temperature",        true},
                {"supports_top_p",              true},
                {"supports_top_k",              true},
                {"supports_frequency_penalty",  true},
                {"supports_seed",               true},
            }},
        }},
        {"pflash", pflash},
        {"prefix_cache", {
            {"capacity",           pcs.capacity},
            {"in_use",             pcs.in_use},
            {"lifetime_hits",      pcs.lifetime_hits},
            {"agent_turn_enabled", config.agent_turn_cache},
            {"ttl_hours",          config.disk_cache_ttl_hours},
            {"max_resident_bytes", pcs.max_resident_bytes},
            {"resident_bytes",     pcs.resident_bytes},
            {"budget_skips",        pcs.budget_skips},
            {"capture_attempts",    pcs.capture_attempts},
            {"capture_failures",    pcs.capture_failures},
            {"capture_stall_ms_total",
                (double)pcs.capture_stall_us_total / 1000.0},
            {"capture_stall_ms_max",
                (double)pcs.capture_stall_us_max / 1000.0},
            {"restore_attempts",    pcs.restore_attempts},
            {"restore_invalidations", pcs.restore_invalidations},
            {"restore_stall_ms_total",
                (double)pcs.restore_stall_us_total / 1000.0},
            {"restore_stall_ms_max",
                (double)pcs.restore_stall_us_max / 1000.0},
        }},
        {"full_cache", {
            {"enabled",       pcfs.enabled},
            {"capacity",      pcfs.capacity},
            {"in_use",        pcfs.in_use},
            {"disk_bytes",    pcfs.disk_bytes},
            {"lifetime_hits", pcfs.lifetime_hits},
            {"disk_policy",   disk_prefix_cache_policy_name(config.disk_cache_policy)},
            {"disk_enabled",  !config.disk_cache_dir.empty()},
            {"disk_budget_mb", config.disk_cache_budget_mb},
            {"disk_ttl_hours", config.disk_cache_ttl_hours},
        }},
        {"tool_replay", {
            {"max_entries",     tms.max_entries},
            {"max_bytes",       tms.max_bytes},
            {"current_entries", tms.current_entries},
            {"current_bytes",   tms.current_bytes},
        }},
        // The C++ daemon is linked in-process; if /props is responding,
        // the daemon is alive by construction.
        {"daemon", {{"alive", true}}},
        {"api", {{"endpoints", kApiEndpoints}}},
        // Capability flags surfaced for clients that don't want to crack
        // open `reasoning` / `speculative` / etc. — matches the Python
        // server's _capabilities() helper.
        {"capabilities", {
            {"reasoning_supported",   reasoning_supported},
            {"speculative_supported", speculative_supported},
            {"tools_supported",       tools_supported},
            {"image_input_supported", config.image_input_enabled},
        }},
    };
    return body;
}

// Normalize Anthropic's `system` field (top-level on /v1/messages and
// /v1/messages/count_tokens) into a leading `{role:"system", content:...}`
// entry on `messages`. Accepts either a flat string or an array of typed
// blocks (`[{type:"text", text:"..."}]`), and strips any
// `x-anthropic-billing-header:`-prefixed block injected by Claude Code so
// it never reaches the model or the token counter.
//
// Side-effect: prepends a system message to `messages` when the body has
// a non-empty `system` field after billing-header filtering. No-op
// otherwise. Both endpoints call this with identical semantics — having
// one helper guarantees token counting and generation can't drift.
static void normalize_anthropic_system(const json & body, json & messages) {
    if (!body.contains("system")) return;
    // Delegate strip to the pure fn; insert as system message.
    std::string text = luce::common::normalize_system_for_cache(body["system"]);
    if (!text.empty()) {
        json sys_msg = {{"role", "system"}, {"content", text}};
        messages.insert(messages.begin(), sys_msg);
    }
}

static json normalize_tool_arguments(const json * arguments) {
    if (!arguments) return json::object();
    if (arguments->is_object()) return *arguments;
    if (arguments->is_string()) {
        const auto & text = arguments->get_ref<const std::string &>();
        if (text.empty()) return json::object();
        auto parsed = json::parse(text, nullptr, false);
        if (parsed.is_object()) return parsed;
    }
    // Retain malformed/non-object arguments rather than silently losing them.
    return json{{"arguments", *arguments}};
}

// Text of an Anthropic tool_result block: a string, or the text blocks of an
// array (images and documents have no text form here).
static std::string anthropic_tool_result_text(const json & block) {
    if (!block.contains("content")) return {};
    const auto & content = block["content"];
    if (content.is_string()) return content.get<std::string>();
    std::string text;
    if (content.is_array()) {
        for (const auto & part : content) {
            if (!part.is_object() || part.value("type", "") != "text") continue;
            if (!text.empty()) text += "\n";
            text += part.value("text", "");
        }
    }
    return text;
}

std::vector<ChatMessage> normalize_chat_messages(
    const json & messages,
    ApiFormat format,
    ToolMemory & tool_memory,
    bool replay_tool_memory) {
    std::vector<ChatMessage> chat_msgs;
    std::vector<std::string> system_parts;
    ChatMessage response_turn;
    std::vector<const json *> response_arguments;

    auto append_call = [](ChatMessage & message, std::vector<const json *> & arguments,
                          const json & function, std::string id, const char * argument_key) {
        message.tool_calls.push_back({std::move(id), function.value("name", ""), {}});
        const auto supplied = function.find(argument_key);
        arguments.push_back(supplied == function.end() ? nullptr : &*supplied);
    };
    auto finish_calls = [&](ChatMessage & message, const std::vector<const json *> & arguments) {
        if (message.tool_calls.empty()) return;
        std::string raw;
        if (replay_tool_memory && !tool_memory.disabled()) {
            std::vector<std::string> ids;
            ids.reserve(message.tool_calls.size());
            for (const auto & call : message.tool_calls) ids.push_back(call.id);
            // Empty IDs remain in the lookup: partial/id-less turns cannot replay.
            raw = tool_memory.lookup(ids);
        }
        if (!raw.empty()) {
            message.content = std::move(raw);
            message.tool_calls_replayed = true;
        } else {
            for (size_t i = 0; i < message.tool_calls.size(); ++i) {
                message.tool_calls[i].arguments = normalize_tool_arguments(arguments[i]);
            }
        }
    };
    auto flush_response_turn = [&]() {
        if (response_turn.role.empty()) return;
        finish_calls(response_turn, response_arguments);
        chat_msgs.push_back(std::move(response_turn));
        response_turn = {};
        response_arguments.clear();
    };

    if (messages.is_array()) {
        for (const auto & m : messages) {
            if (format == ApiFormat::RESPONSES && m.is_object()) {
                const std::string item_type = m.value("type", "message");
                if (item_type == "function_call") {
                    response_turn.role = "assistant";
                    append_call(response_turn, response_arguments, m,
                                m.value("call_id", m.value("id", "")), "arguments");
                    continue;
                }
                if (item_type != "message" || m.value("role", "user") != "assistant") {
                    flush_response_turn();
                }
                if (item_type == "function_call_output") {
                    std::string output;
                    if (m.contains("output") && m["output"].is_string()) {
                        output = m["output"].get<std::string>();
                    } else if (m.contains("output")) {
                        output = m["output"].dump();
                    }
                    chat_msgs.push_back({"tool", std::move(output),
                                         m.value("call_id", m.value("id", ""))});
                    continue;
                }
            }

            // Responses splits one assistant turn into message/function_call
            // items. Keep adjacent items together for both raw and cold replay.
            const std::string role = m.value("role", "user");
            const bool response_assistant = format == ApiFormat::RESPONSES && role == "assistant";
            ChatMessage local_message;
            std::vector<const json *> local_arguments;
            ChatMessage & cm = response_assistant ? response_turn : local_message;
            auto & arguments = response_assistant ? response_arguments : local_arguments;
            cm.role = role;

            // Carry a replayed assistant turn's prior <think> text through to
            // the Jinja renderer as message.reasoning_content (OpenAI/DeepSeek
            // dialect; `reasoning` is the OpenRouter/Anthropic-gateway flat
            // alias — same field the response side emits, see
            // format_response_message's reasoning_content/reasoning/
            // reasoning_details trio below).
            if (cm.role == "assistant") {
                if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
                    cm.reasoning_content = m["reasoning_content"].get<std::string>();
                } else if (m.contains("reasoning") && m["reasoning"].is_string()) {
                    cm.reasoning_content = m["reasoning"].get<std::string>();
                }
            }

            const bool anthropic_blocks = format == ApiFormat::ANTHROPIC &&
                m.contains("content") && m["content"].is_array();

            // Anthropic tool results precede any user text in the same turn.
            if (anthropic_blocks && cm.role == "user") {
                bool has_results = false;
                std::string text;
                for (const auto & part : m["content"]) {
                    if (!part.is_object()) continue;
                    const std::string ptype = part.value("type", "");
                    if (ptype == "tool_result") {
                        chat_msgs.push_back({"tool", anthropic_tool_result_text(part),
                                             part.value("tool_use_id", "")});
                        has_results = true;
                    } else if (ptype == "text") {
                        text += part.value("text", "");
                    }
                }
                if (has_results) {
                    if (!text.empty()) chat_msgs.push_back({"user", std::move(text)});
                    continue;
                }
            }

            if (cm.role == "assistant" && m.contains("tool_calls") &&
                m["tool_calls"].is_array()) {
                cm.tool_calls.reserve(cm.tool_calls.size() + m["tool_calls"].size());
                arguments.reserve(arguments.size() + m["tool_calls"].size());
                for (const auto & tc : m["tool_calls"]) {
                    if (!tc.is_object()) continue;
                    const auto function = tc.find("function");
                    if (function == tc.end() || !function->is_object()) continue;
                    append_call(cm, arguments, *function, tc.value("id", ""), "arguments");
                }
            }
            if (anthropic_blocks && cm.role == "assistant") {
                for (const auto & part : m["content"]) {
                    if (!part.is_object() || part.value("type", "") != "tool_use") continue;
                    append_call(cm, arguments, part, part.value("id", ""), "input");
                }
            }

            if (!response_assistant) finish_calls(cm, arguments);
            if (!cm.tool_calls_replayed) {
                std::string text;
                if (m.contains("content") && m["content"].is_string()) {
                    text = m["content"].get<std::string>();
                } else if (m.contains("content") && m["content"].is_array()) {
                    for (const auto & part : m["content"]) {
                        if (!part.is_object()) continue;
                        const std::string ptype = part.value("type", "");
                        if (ptype == "text" || ptype == "input_text" || ptype == "output_text") {
                            text += part.value("text", "");
                        }
                    }
                }
                if (!text.empty()) {
                    if (cm.content.empty()) {
                        cm.content = std::move(text);
                    } else {
                        cm.content += "\n\n";
                        cm.content += text;
                    }
                }
            }
            if (cm.role == "tool" || cm.role == "function") {
                cm.tool_call_id = m.value("tool_call_id", "");
                cm.tool_name = m.value("name", "");
            }
            if (response_assistant) continue;

            if (format == ApiFormat::RESPONSES && (cm.role == "system" || cm.role == "developer")) {
                system_parts.push_back(std::move(cm.content));
            } else {
                chat_msgs.push_back(std::move(cm));
            }
        }
        flush_response_turn();
    } else if (messages.is_string()) {
        chat_msgs.push_back({"user", messages.get<std::string>()});
    }

    if (!system_parts.empty()) {
        std::string merged_system;
        for (size_t i = 0; i < system_parts.size(); i++) {
            if (i) merged_system += "\n\n";
            merged_system += system_parts[i];
        }
        chat_msgs.insert(chat_msgs.begin(), {"system", std::move(merged_system)});
    }

    // Resolve names only after the message vector is stable; views avoid
    // copying IDs/names while associating out-of-order tool results.
    std::unordered_map<std::string_view, std::string_view> tool_names;
    for (auto & message : chat_msgs) {
        for (const auto & call : message.tool_calls) {
            if (!call.id.empty()) tool_names[call.id] = call.name;
        }
        if (message.tool_name.empty() && !message.tool_call_id.empty()) {
            const auto name = tool_names.find(message.tool_call_id);
            if (name != tool_names.end()) message.tool_name = name->second;
        }
    }
    return chat_msgs;
}

// ─── Disk-cache identity salt ───────────────────────────────────────────
// Compute a 16-byte salt from inputs that affect KV cache validity:
//   model path + stat(size + mtime)  [covers rope/yarn — GGUF-derived],
//   max_ctx, sha1(chat_template_src), and the effective K-rotation basis
//   (LUCE_KV_ROTATE resolves against the K-cache type; a cache written
//   rotated must never be adopted by an un-rotated session or vice versa).
// Also covered: the KV cache types (a q8_0 snapshot must never be adopted by
// a q4_0 session), the draft model (it decides the captured target-feature
// layers), and a content fingerprint of the model file (SHA-1 of its first
// and last MiB plus its size; hashing the whole multi-GB file at every
// startup would cost tens of seconds, and a re-quantized or replaced file
// changes its header and tail).
// Returns all-zeroes if model_path is empty (back-compat / disk disabled).
static void append_file_identity(std::vector<uint8_t> & buf,
                                 const std::string & path, bool content) {
    uint32_t plen = (uint32_t)path.size();
    buf.insert(buf.end(), (uint8_t *)&plen, (uint8_t *)&plen + 4);
    buf.insert(buf.end(), path.begin(), path.end());
    if (path.empty()) return;
    struct stat st{};
    int64_t file_size = 0, file_mtime = 0;
    if (::stat(path.c_str(), &st) == 0) {
        file_size  = (int64_t)st.st_size;
        file_mtime = (int64_t)st.st_mtime;
    }
    buf.insert(buf.end(), (uint8_t *)&file_size,  (uint8_t *)&file_size  + 8);
    buf.insert(buf.end(), (uint8_t *)&file_mtime, (uint8_t *)&file_mtime + 8);
    if (!content) return;
    uint8_t digest[20] = {};
    std::ifstream in(path, std::ios::binary);
    if (in) {
        constexpr int64_t kChunk = 1 << 20;
        std::vector<uint8_t> data;
        auto read_at = [&](int64_t off, int64_t len) {
            if (len <= 0) return;
            in.clear();
            in.seekg((std::streamoff)off);
            const size_t start = data.size();
            data.resize(start + (size_t)len);
            in.read((char *)data.data() + start, (std::streamsize)len);
            data.resize(start + (size_t)std::max<std::streamsize>(0, in.gcount()));
        };
        read_at(0, std::min(kChunk, file_size));
        if (file_size > kChunk) {
            const int64_t tail = std::max(kChunk, file_size - kChunk);
            read_at(tail, file_size - tail);
        }
        sha1_hash(data.data(), data.size(), digest);
    }
    buf.insert(buf.end(), digest, digest + 20);
}

static uint64_t disk_cache_ttl_seconds(double hours) {
    if (!(hours > 0.0)) return 0;  // 0 (or invalid) = never expire
    const double secs = hours * 3600.0;
    return secs < 1.0 ? 1 : (uint64_t)std::llround(secs);
}

static std::array<uint8_t, 16> compute_disk_cache_salt(const ServerConfig & cfg) {
    std::array<uint8_t, 16> salt{};
    if (cfg.model_path.empty()) return salt;

    const std::string & path = cfg.model_path;
    struct stat st{};
    int64_t file_size  = 0;
    int64_t file_mtime = 0;
    if (::stat(path.c_str(), &st) == 0) {
        file_size  = (int64_t)st.st_size;
        file_mtime = (int64_t)st.st_mtime;
    } else {
        std::fprintf(stderr, "[disk-cache] salt: stat(%s) failed — path-only fingerprint\n",
                     path.c_str());
    }

    // Hash chat_template_src separately (can be large; fold as digest).
    uint8_t tmpl_digest[20] = {};
    sha1_hash(cfg.chat_template_src.data(), cfg.chat_template_src.size(), tmpl_digest);

    // Serialization: path_len(4) + path + file_size(8) + file_mtime(8) + max_ctx(4) + tmpl_digest(20) + k_rotated(1).
    std::vector<uint8_t> buf;
    uint32_t plen = (uint32_t)path.size();
    buf.insert(buf.end(), (uint8_t *)&plen,        (uint8_t *)&plen        + 4);
    buf.insert(buf.end(), (uint8_t *)path.data(),  (uint8_t *)path.data()  + path.size());
    buf.insert(buf.end(), (uint8_t *)&file_size,   (uint8_t *)&file_size   + 8);
    buf.insert(buf.end(), (uint8_t *)&file_mtime,  (uint8_t *)&file_mtime  + 8);
    int32_t mc = (int32_t)cfg.max_ctx;
    buf.insert(buf.end(), (uint8_t *)&mc,          (uint8_t *)&mc          + 4);
    buf.insert(buf.end(), tmpl_digest, tmpl_digest + 20);
    uint8_t k_rotated = dflash_kv_k_rotation_enabled(cfg.kv_cache_k) ? 1 : 0;
    buf.push_back(k_rotated);
    // Snapshot bytes are stored in the cache's own type.
    for (const std::string * kv : {&cfg.kv_cache_k, &cfg.kv_cache_v}) {
        uint32_t n = (uint32_t)kv->size();
        buf.insert(buf.end(), (uint8_t *)&n, (uint8_t *)&n + 4);
        buf.insert(buf.end(), kv->begin(), kv->end());
    }
    append_file_identity(buf, cfg.model_path, /*content=*/true);
    append_file_identity(buf, cfg.draft_path, /*content=*/false);

    uint8_t digest[20];
    sha1_hash(buf.data(), buf.size(), digest);
    std::memcpy(salt.data(), digest, 16);
    return salt;
}

// Static discovery metadata is cached; profile availability can change
// during initialization, so overlay those entries from the current backend.
static json with_serving_profiles(json list, bool codex_schema, const ModelBackend &backend) {
    const char *key = codex_schema ? "models" : "data";
    for (auto profile : {ServingProfile::fast_1bit, ServingProfile::fast_2bit}) {
        if (!backend.supports_serving_profile(profile)) continue;
        auto entry = list[key][0];
        const auto name = serving_profile_model(profile);
        entry[codex_schema ? "slug" : "id"] = name;
        if (codex_schema) entry["display_name"] = name;
        list[key].push_back(std::move(entry));
    }
    return list;
}

static json model_list(const ServerConfig & config, bool codex_schema) {
    // Codex sends ?client_version= — serve the Codex-specific schema.
    if (codex_schema) {
        json codex_models = {
            {"models", json::array({
                {{"slug", config.model_name},
                 {"display_name", config.model_name},
                 {"description", "Local DeepSeek language model server"},
                 {"default_reasoning_level", "low"},
                 // Spec §4.2: every tier activates the phase-1 envelope;
                 // the difference is the budget cap selected from the
                 // model card's effort_tiers. Descriptions surface the
                 // resolved cap so clients can pick a tier purposefully.
                 {"supported_reasoning_levels", json::array({
                     {{"effort", "low"},
                      {"description", "Phase-1 budget at the model card's low tier ("
                                      + std::to_string(config.effort_tiers.low)
                                      + " tokens)"}},
                     {{"effort", "medium"},
                      {"description", "Phase-1 budget at the model card's medium tier ("
                                      + std::to_string(config.effort_tiers.medium)
                                      + " tokens)"}},
                     {{"effort", "high"},
                      {"description", "Phase-1 budget at the model card's standard recommendation ("
                                      + std::to_string(config.effort_tiers.high)
                                      + " tokens)"}},
                     {{"effort", "x-high"},
                      {"description", "Phase-1 budget between high and the complex-problem ceiling ("
                                      + std::to_string(config.effort_tiers.x_high)
                                      + " tokens)"}},
                     {{"effort", "max"},
                      {"description", "Phase-1 budget at the model card's complex-problem ceiling ("
                                      + std::to_string(config.effort_tiers.max)
                                      + " tokens)"}},
                 })},
                 {"shell_type", "shell_command"},
                 {"visibility", "list"},
                 {"supported_in_api", true},
                 {"priority", 1},
                 {"context_window", config.max_ctx},
                 {"supports_reasoning_summaries", false},
                 {"supports_parallel_tool_calls", false}}
            })}
        };
        return codex_models;
    }
    json models = {
        {"object", "list"},
        {"data", json::array({
            {{"id", config.model_name},
             {"object", "model"},
             {"owned_by", "luce"},
             {"created", 1700000000},
             {"context_length", config.max_ctx},
             {"max_context_length", config.max_ctx}}
        })}
    };
    return models;
}

// ─── HttpServer ─────────────────────────────────────────────────────────

// Memory the auto budget takes a quarter of: what is available once the
// model has loaded (a container's cgroup v2 limit included; Windows too),
// else total physical memory where the probe cannot read it.
static size_t budgetable_memory_bytes() {
    if (const auto available = available_kv_offload_memory()) return *available;
#if !defined(_WIN32)
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long page_size = sysconf(_SC_PAGESIZE);
    if (pages > 0 && page_size > 0) return (size_t)pages * (size_t)page_size;
#endif
    return 0;
}

size_t auto_concurrent_prefix_budget(size_t per_checkpoint, int slots, size_t memory) {
    // Each decode slot keeps its conversation's restore point and the capture
    // in flight, plus one shared system/tools head: 2 x slots + 1 checkpoints
    // at --max-ctx. Never less than the former fixed 4096 MiB; above that,
    // never more than a quarter of the memory available (when known).
    const size_t floor = ServerConfig::kConcurrentPrefixBudgetFloor;
    size_t bytes = std::max(floor, per_checkpoint * (2 * (size_t)std::max(1, slots) + 1));
    if (memory > 0) bytes = std::min(bytes, std::max(floor, memory / 4));
    return bytes;
}

size_t HttpServer::concurrent_prefix_budget(size_t per_checkpoint, int slots) const {
    return auto_concurrent_prefix_budget(per_checkpoint, slots, budgetable_memory_bytes());
}

PrefixCacheBudget resolve_prefix_cache_budget(const ServerConfig & config,
                                              const ModelBackend & backend) {
    PrefixCacheBudget out;
    // No prefix cache, nothing to bound (e.g. single-sequence paged serving).
    if (config.prefix_cache_cap <= 0) return out;
    if (config.concurrent_prefix_cache) {
        out.automatic = config.concurrent_prefix_cache_max_bytes ==
            ServerConfig::kPrefixCacheBudgetAuto;
        // Auto starts at the old 4 GiB default; the scheduler resizes it once
        // the batch engine, which owns paged checkpoints, can size one
        // (concurrent_prefix_budget below).
        out.bytes = out.automatic ? ServerConfig::kConcurrentPrefixBudgetFloor
                                  : config.concurrent_prefix_cache_max_bytes;
        return out;
    }
    out.automatic =
        config.prefix_cache_max_bytes == ServerConfig::kPrefixCacheBudgetAuto;
    const size_t full_context_bytes =
        backend.snapshot_bytes_estimate(std::numeric_limits<int>::max());
    out.sized = full_context_bytes > 0;
    if (!out.sized) {
        // The cache cannot check a capture it cannot size, so a requested
        // limit would never apply. Auto stays unlimited, as before.
        if (!out.automatic && config.prefix_cache_max_bytes != 0) {
            out.error = "--prefix-cache-max-mib needs a backend that can size "
                        "prefix snapshots (Qwen or DeepSeek4 single-sequence "
                        "serving); this one cannot. Use --prefix-cache-slots "
                        "to bound memory.";
        }
        return out;
    }
    if (!out.automatic) {
        out.bytes = config.prefix_cache_max_bytes;
        return out;
    }
    // Room for three snapshots at the backend's full context: the
    // system/tools head, the conversation's restore point, and the capture
    // in flight. Never more than a quarter of the memory available.
    out.bytes = full_context_bytes * 3;
    const size_t memory = budgetable_memory_bytes();
    if (memory > 0) out.bytes = std::min(out.bytes, memory / 4);
    // A backend that sized its snapshot allowance against device memory (a
    // split model's smaller target GPU) refuses captures past it; evict first.
    out.bytes = std::min(out.bytes, backend.snapshot_allowance_bytes());
    return out;
}

namespace {
size_t initial_prefix_budget(const ServerConfig &config, const ModelBackend &backend) {
    if (backend.live_session_cache_only()) return 0;
    if (config.resolved_prefix_cache_bytes) return *config.resolved_prefix_cache_bytes;
    const auto budget = resolve_prefix_cache_budget(config, backend);
    if (!budget.error.empty()) throw std::invalid_argument(budget.error);
    return budget.bytes;
}
} // namespace

HttpServer::HttpServer(luce::engine::LuceEngine & engine,
                       Tokenizer & tokenizer,
                       const ServerConfig & config)
    : engine_(engine)
    , backend_(engine.backend())
    , tokenizer_(tokenizer)
    , config_(config)
    , chat_format_(ChatFormat::QWEN3)  // default, overridden by arch
    , prefix_cache_(config.prefix_cache_cap, tokenizer,
          initial_prefix_budget(config, engine.backend()))
    , disk_cache_({config.disk_cache_dir,
                   config.disk_cache_budget_mb * (size_t)(1024 * 1024),
                   config.disk_cache_min_tokens,
                   config.disk_cache_continued_interval,
                   config.disk_cache_cold_max_tokens,
                   disk_cache_ttl_seconds(config.disk_cache_ttl_hours)}, backend_)
{
    config_.image_input_enabled = backend_.supports_images() &&
        config_.pflash_upstream_base.empty() &&
        (!backend_.seq_engine() || backend_.seq_engine()->supports_images());
    if (backend_.supports_images() && !config_.image_input_enabled) {
        std::fprintf(stderr,
            "[server] WARNING: a vision projector is loaded but image input is off: it is "
            "not available with upstream forwarding or concurrent sequence scheduling\n");
    }
    #ifdef LUCE_HAS_CURL
    curl_global_init(CURL_GLOBAL_DEFAULT);
    #endif
    prefix_cache_.set_inline_ttl_seconds(disk_cache_ttl_seconds(config.disk_cache_ttl_hours));
    prefix_cache_.init_full_cache(config.prefill_cache_cap);
    // Commits prune the snapshots they supersede: single-sequence serving in
    // trim_snapshots_after_commit, the concurrent scheduler as each capture lands.
    prefix_cache_.set_prunes_superseded(true);
    // Fold model+config identity into the layout fingerprint BEFORE init()
    // so compute_layout_id sees it on every learn/verify call. Prevents stale
    // KV hits when the server restarts over the same --kv-cache-dir with a
    // different model, max_ctx, or chat_template (gemma4 ↔ qwen3.6, etc.).
    if (!disk_cache_.disabled()) {
        disk_cache_.set_identity_salt(compute_disk_cache_salt(config));
    }
    disk_cache_.init();
    // Report the effective state after initialization failure or a directory
    // lock conflict; serving continues with the ordinary RAM cache.
    if (disk_cache_.disabled()) config_.disk_cache_dir.clear();
    restore_replay_blobs();
    status_html_path_ = resolve_status_html();
    if (!status_html_path_.empty()) {
        std::ifstream page(status_html_path_);
        if (page) status_html_.assign(std::istreambuf_iterator<char>(page), {});
    }

    // PFLASH_UNIFIED=1: read once here; a bad tool list or an unsupported variant fails startup.
    // Defaults under the flag: every tool's output may be paged (PFLASH_REGION_TOOLS unset = "*"; set it empty for
    // none) and recall is gated at theta 0.075 (PFLASH_RECALL_GATE; "off" = ungated recall).
    if (const char * unified = std::getenv("PFLASH_UNIFIED"); config_.pflash_mode != ServerConfig::PflashMode::OFF && unified && std::strcmp(unified, "1") == 0) {
        const auto fail = [] (const std::string & message) {
            std::fprintf(stderr, "[pflash-unified] ERROR: %s\n", message.c_str());
            std::fflush(stderr);
            throw std::runtime_error(message);
        };
        pflash_unified_ = true;
        std::string tools_error;
        const char * tools = std::getenv("PFLASH_REGION_TOOLS");
        if (!pflash_unified::parse_tool_list(tools ? tools : "*", pflash_region_tools_, tools_error)) {
            fail(tools_error);
        }
        for (const char * arm : {"PFLASH_UNIFIED_INPLACE", "PFLASH_UNIFIED_DEFRAG"}) {
            if (const char * value = std::getenv(arm); value && *value) {
                fail(std::string(arm) + " is not supported");
            }
        }
        if (!luce::pflash::has_pflash_selection_environment()) {
            std::fprintf(stderr, "[pflash-unified] no strict-selection environment: every request is served by the "
                                 "chat view, as without PFLASH_UNIFIED\n");
        } else {
            luce::pflash::PFlashSelectionConfig selection;
            std::string selection_error;
            if (luce::pflash::resolve_pflash_selection(1 << 16, 32, selection, selection_error) &&
                !http_detail::pflash_selection_gives_lifts(selection)) {
                std::fprintf(stderr, "[pflash-unified] scorer %s, strategy %s give no per-candidate scores: every "
                                     "request is served by the chat view, as without PFLASH_UNIFIED\n",
                             luce::pflash::pflash_scorer_name(selection.scorer),
                             luce::pflash::pflash_select_strategy_name(selection.strategy));
            }
        }
        const char * recall = std::getenv("PFLASH_RECALL");
        pflash_unified_recall_ = !(recall && std::strcmp(recall, "0") == 0);
        // The default theta was frozen from the dev replay (largest theta whose served gold stays within 3 of
        // ungated recall); see the recall-gate notes in server/README.md.
        pflash_recall_gate_ = 0.075;
        bool gate_given = false;
        if (const char * gate = std::getenv("PFLASH_RECALL_GATE"); gate && *gate) {
            if (std::strcmp(gate, "off") == 0) {
                pflash_recall_gate_ = -1.0;
            } else {
                gate_given = true;
                char * end = nullptr;
                const double theta = std::strtod(gate, &end);
                if (end == gate || *end != '\0' || !std::isfinite(theta) || theta <= 0.0 || theta >= 1.0) {
                    fail(std::string("PFLASH_RECALL_GATE must be a number in (0, 1) or 'off', got '") + gate + "'");
                }
                pflash_recall_gate_ = theta;
            }
        }
        if (const char * source = std::getenv("PFLASH_RECALL_SOURCE"); source && *source) {
            fail("PFLASH_RECALL_SOURCE was removed: recall takes the unheld units, gated by PFLASH_RECALL_GATE");
        }
        if (const char * trace = std::getenv("PFLASH_RECALL_TRACE_UNITS"); trace && *trace) {
            if (std::strcmp(trace, "1") != 0 && std::strcmp(trace, "0") != 0) {
                fail(std::string("PFLASH_RECALL_TRACE_UNITS must be 0 or 1, got '") + trace + "'");
            }
            pflash_recall_trace_units_ = std::strcmp(trace, "1") == 0;
        }
        if (gate_given && !pflash_unified_recall_) {
            fail("PFLASH_RECALL_GATE needs recall on (PFLASH_RECALL=0 is set)");
        }
        if (!pflash_unified_recall_) pflash_recall_gate_ = -1.0;
        // Knobs of the legacy chat view and tool-session rules: they apply only to the requests the unified view
        // hands back to that path (apply_unified_view), named once.
        for (const char * legacy : {"PFLASH_AGENT_PASTE", "PFLASH_ARRIVE", "PFLASH_CHAT_RECALL",
                                    "PFLASH_CHAT_COMPRESS_NEW_TOKENS", "PFLASH_CHAT_REBUILD_MIN_TOKENS",
                                    "PFLASH_CHAT_REBUILD_RATIO", "PFLASH_SELECT_PARAGRAPH_JOIN"}) {
            if (std::getenv(legacy)) {
                std::fprintf(stderr, "[pflash-unified] %s applies only to requests handed back to the chat view\n",
                             legacy);
            }
        }
        const auto env = [] (const char * name) {
            const char * value = std::getenv(name);
            return std::string(value ? value : "");
        };
        pflash_unified_config_ = "unified-v1|tools=" + pflash_region_tools_.identity +
            "|recall=" + (pflash_unified_recall_ ? "1" : "0") +
            (pflash_recall_gate_ > 0.0 ? "|recall_gate=" + std::to_string(pflash_recall_gate_) : std::string()) +
            "|threshold=" + std::to_string(config_.pflash_threshold) +
            "|drafter=" + config_.pflash_drafter_path +
            "|head=" + env("PFLASH_SCORING_HEAD_GGUF") + "|probe=" + env("PFLASH_SEGMENT_PROBE_GGUF") +
            "|request_probe=" + env("PFLASH_REQUEST_PROBE_GGUF") +
            "|curve=";
        for (int tokens : {16384, 32768, 65536, 131072}) {
            pflash_unified_config_ += std::to_string(pflash_keep_ratio(config_, tokens)) + ",";
        }
        char gate_text[32] = "off";
        if (pflash_recall_gate_ > 0.0) std::snprintf(gate_text, sizeof gate_text, "%g", pflash_recall_gate_);
        std::fprintf(stderr, "[pflash-unified] on: region tools=%s recall=%d recall_gate=%s\n",
                     pflash_region_tools_.identity.empty() ? "(none)" : pflash_region_tools_.identity.c_str(),
                     (int) pflash_unified_recall_, gate_text);
        // With the disk session cache on, the views of shortened conversations are kept on disk too: written when
        // they leave the RAM store and at shutdown, read on a RAM miss, so neither a restart nor an eviction turns a
        // shortened conversation cold. Their identity is the disk cache's (model, template, context); the directory
        // starts with a dot, so the KV cache's scan skips it.
        if (!disk_cache_.disabled()) {
            std::string identity;
            for (uint8_t b : compute_disk_cache_salt(config_)) {
                char hex_byte[3];
                std::snprintf(hex_byte, sizeof hex_byte, "%02x", b);
                identity += hex_byte;
            }
            pflash_unified_disk_views_.init(config_.disk_cache_dir + "/.pflash-views", identity,
                                            disk_cache_ttl_seconds(config_.disk_cache_ttl_hours), 256);
            // A new conversation must not take the lineage of one on disk (forget_lineage would drop that one).
            pflash_unified_lineage_ = pflash_unified_disk_views_.max_lineage();
        }
        std::fflush(stderr);
    }

    if (!config_.serving_environment_resolved) {
        std::string error;
        if (!resolve_serving_environment(config_, error))
            throw std::invalid_argument(error);
    }
    std::fprintf(stderr,
        "[ppp] enabled=%d rearrange=%d lcp_window=%d min_pin=%d max_ephemeral=%d\n",
        (int)config_.ppp_enabled, (int)config_.ppp_rearrange,
        config_.ppp_lcp_window, config_.ppp_min_pin_tokens,
        config_.ppp_max_ephemeral_tokens);
}

// Resolve path to share/status.html at startup.
std::string HttpServer::resolve_status_html() {
    // 1. LUCE_SHARE_DIR env var
    if (const char * dir = std::getenv("LUCE_SHARE_DIR")) {
        std::string path = std::string(dir) + "/status.html";
        struct stat st;
        if (::stat(path.c_str(), &st) == 0) return path;
    }
    // 2. share/ relative to exe path (build dir or installed prefix)
    {
    std::string exe_dir;
#if defined(_WIN32)
    char exe_buf[MAX_PATH] = {};
    DWORD n = GetModuleFileNameA(nullptr, exe_buf, sizeof(exe_buf));
    if (n > 0 && n < sizeof(exe_buf)) {
        exe_dir = std::string(exe_buf, n);
        auto slash = exe_dir.find_last_of("/\\");
        if (slash != std::string::npos) exe_dir = exe_dir.substr(0, slash);
    }
#else
    char exe_buf[1024] = {};
    ssize_t len = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (len > 0) {
        exe_buf[len] = '\0';
        exe_dir = exe_buf;
        auto slash = exe_dir.rfind('/');
        if (slash != std::string::npos) exe_dir = exe_dir.substr(0, slash);
    }
#endif
    if (!exe_dir.empty()) {
            // 2a. <exe_dir>/share/status.html  (build directory layout)
            {
                std::string path = exe_dir + "/share/status.html";
                struct stat st;
                if (::stat(path.c_str(), &st) == 0) return path;
            }
            // 2b. <exe_dir>/../share/status.html  (installed prefix layout)
            {
                std::string path = exe_dir + "/../share/status.html";
                struct stat st;
                if (::stat(path.c_str(), &st) == 0) return path;
            }
        }
    }
    // 3. ./share/status.html (development)
    {
        struct stat st;
        if (::stat("share/status.html", &st) == 0) return "share/status.html";
    }
    return {};
}

// Dashboard observers are best effort and cannot stall the execution owner.
void HttpServer::broadcast_status() {
    if (!status_subscribers_.empty())
        status_subscribers_.publish(status_.to_sse_event());
}

void HttpServer::broadcast_token(const std::string & text) {
    if (status_subscribers_.empty()) return;
    const json payload = {{"text", text}};
    status_subscribers_.publish("event: token\ndata: " +
        payload.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n");
}

void HttpServer::sse_heartbeat() {
    status_subscribers_.publish(":heartbeat\n\n");
}

HttpServer::~HttpServer() {
    shutdown();
    #ifdef LUCE_HAS_CURL
    curl_global_cleanup();
    #endif
}

void HttpServer::shutdown() {
    // Signal worker and accept loop to stop.
    stopping_.store(true);
    queue_cv_.notify_all();
    if (socket_is_valid(listen_fd_)) {
        socket_close(listen_fd_);
        listen_fd_ = kInvalidSocket;
    }
    engine_.stop_serving();

    // Close SSE client connections.
    status_subscribers_.clear();

    // Drain any pending jobs.
    {
        std::lock_guard<std::mutex> lk(queue_mu_);
        while (queue_head_) {
            ServerJob * j = queue_head_;
            queue_head_ = j->next;
            j->next = nullptr;
            std::lock_guard<std::mutex> jlk(j->mu);
            j->admission = RoutingAdmission::busy;
            j->done = true;
            j->cv.notify_one();
        }
        queue_tail_ = nullptr;
    }

    // Graceful shutdown is one last eviction: write each conversation's
    // newest snapshot and the heads. Safe without locking — the worker is
    // joined. A crash or kill -9 loses what was only in RAM.
    flush_sessions_to_disk("shutdown");
    slot_tokens_.clear();
    slot_aux_.clear();
    slot_profiles_.clear();
}

bool HttpServer::start_worker() {
    // LuceEngine owns the serving thread: a backend-provided sequence engine
    // replaces the one-request worker with the concurrent scheduler.
    // Upstream forwarding stays on the classic path even when the local
    // backend exposes an engine.
    luce::engine::LuceEngine::ServingLoops loops;
    loops.serial = [this]() { worker_loop(); };
    loops.concurrent =
        [this](SeqEngine & engine) { scheduler_loop(engine); };
    loops.request_stop = [this]() {
        request_stop();
        queue_cv_.notify_all();
    };
    if (!engine_.start_serving(
            std::move(loops), config_.pflash_upstream_base.empty())) {
        std::fprintf(stderr, "[server] failed to start LuceEngine\n");
        return false;
    }
    return true;
}

int HttpServer::run(const std::vector<HttpServer *> & models) {
    auto cleanup_model_table = [this]() {
        for (auto & model : models_)
            run_worker_task("model worker shutdown", [&] { model.server->engine_.stop_serving(); });
        models_.clear();
    };
    struct ModelTableLifetime {
        decltype(cleanup_model_table) & cleanup;
        ~ModelTableLifetime() { cleanup(); }
    } model_table_lifetime{cleanup_model_table};
    if (!models.empty()) {
        if (models.size() < 2 || models.front() != this) {
            std::fprintf(stderr, "[server] model routing requires this listener first and at least two models\n");
            return 2;
        }
        std::unordered_set<std::string> names;
        std::unordered_set<ModelBackend *> backends;
        for (HttpServer * model : models) {
            SeqEngine * engine = model ? model->backend_.seq_engine() : nullptr;
            if (!model || (engine && engine->slot_count() < 1) ||
                model->engine_.is_serving() ||
                !model->config_.pflash_upstream_base.empty() ||
                model->config_.model_name.empty() || model->config_.model_name == "auto" ||
                !names.insert(model->config_.model_name).second ||
                !backends.insert(&model->backend_).second) {
                std::fprintf(stderr, "[server] model routing requires distinct local backends and unique names other than auto\n");
                return 2;
            }
        }
        for (HttpServer * model : models) {
            SeqEngine * engine = model->backend_.seq_engine();
            models_.push_back({model, engine ? engine->slot_count() : 1});
            // CORS belongs to the one listener even when a peer formats output.
            model->config_.enable_cors = config_.enable_cors;
        }
    }

    // Every model is loaded and no worker has started: resolve one shared
    // host-memory allowance without granting each model the whole machine.
    const std::vector<HttpServer *> budget_models = models.empty()
        ? std::vector<HttpServer *>{this} : models;
    size_t explicit_bytes = 0, automatic_models = 0;
    for (auto * model : budget_models) {
        const size_t requested = model->config_.decode_kv_offload_bytes;
        auto * engine = model->backend_.seq_engine();
        if (requested == luce::common::kAutoKvOffloadBytes) {
            if (engine && engine->slot_count() > 1 && engine->kv_offload_capacity()) ++automatic_models;
        } else {
            explicit_bytes += std::min(requested,
                luce::common::kAutoKvOffloadBytes - explicit_bytes);
        }
    }
    const size_t available = automatic_models
        ? luce::common::available_kv_offload_memory().value_or(0) : 0;
    for (auto * model : budget_models) {
        auto & budget = model->config_.decode_kv_offload_bytes;
        if (budget != luce::common::kAutoKvOffloadBytes) continue;
        auto * engine = model->backend_.seq_engine();
        budget = engine && engine->slot_count() > 1
            ? luce::common::auto_kv_offload_budget(engine->kv_offload_capacity(),
                available, explicit_bytes, automatic_models) : 0;
        std::fprintf(stderr, "[server] model %s automatic decode KV offload budget: %zu bytes\n",
                     model->config_.model_name.c_str(), budget);
    }

#if !defined(_WIN32)
    // Ignore SIGPIPE so send() returns EPIPE instead of killing the process.
    signal(SIGPIPE, SIG_IGN);
#else
    // Initialise Winsock — required before any socket call on Windows.
    WSADATA wsa_data;
    const int wsa_error = WSAStartup(MAKEWORD(2, 2), &wsa_data);
    if (wsa_error != 0) {
        std::fprintf(stderr, "[server] WSAStartup() failed: %d\n", wsa_error);
        return 1;
    }
#endif

    // Create listen socket.
    listen_fd_ = socket(AF_INET, SOCK_STREAM, 0);
    if (!socket_is_valid(listen_fd_)) {
        std::fprintf(stderr, "[server] socket() failed: %s\n", sock_strerror());
        return 1;
    }

    int yes = 1;
    setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, SETSOCKOPT_CAST &yes, sizeof(yes));

    struct sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)config_.port);
    if (inet_pton(AF_INET, config_.host.c_str(), &sa.sin_addr) != 1) {
        std::fprintf(stderr, "[server] invalid host address: %s\n", config_.host.c_str());
        socket_close(listen_fd_);
        listen_fd_ = kInvalidSocket;
        return 1;
    }

    if (bind(listen_fd_, (struct sockaddr *)&sa, sizeof(sa)) < 0) {
        std::fprintf(stderr, "[server] bind(%s:%d) failed: %s\n",
                     config_.host.c_str(), config_.port, sock_strerror());
        socket_close(listen_fd_);
        listen_fd_ = kInvalidSocket;
        return 1;
    }

    if (listen(listen_fd_, 128) < 0) {
        std::fprintf(stderr, "[server] listen() failed: %s\n", sock_strerror());
        socket_close(listen_fd_);
        listen_fd_ = kInvalidSocket;
        return 1;
    }

    // Non-blocking listen socket so the accept loop polls stopping_ on a short
    // timeout. This guarantees the loop exits on SIGTERM/SIGINT regardless of
    // which thread the signal handler runs on (it only sets the atomic flag).
    {
        if (!sock_set_nonblock(listen_fd_)) {
            std::fprintf(stderr, "[server] non-blocking listen setup failed: %s\n", sock_strerror());
            socket_close(listen_fd_);
            listen_fd_ = kInvalidSocket;
            return 1;
        }
    }

    std::fprintf(stderr, "[server] listening on http://%s:%d\n",
                 config_.host.c_str(), config_.port);

    if (models_.empty()) {
        if (!start_worker()) return 1;
    } else {
        for (size_t i = 0; i < models_.size(); ++i) {
            if (!models_[i].server->start_worker()) {
                for (size_t j = 0; j < i; ++j)
                    models_[j].server->engine_.stop_serving();
                return 1;
            }
        }
    }

    // Accept loop.
    while (!stopping_.load()) {
        struct pollfd pfd{listen_fd_, POLLIN, 0};
        int pr = poll(&pfd, 1, 200 /* ms */);
        if (pr <= 0) {
            // 0 = timeout (re-check stopping_); <0 with EINTR = signal. Both loop.
            if (pr < 0 && !sock_is_eintr(sock_errno())) {
                std::fprintf(stderr, "[server] poll() error: %s\n", sock_strerror());
            }
            continue;
        }

        struct sockaddr_in client_sa{};
        socklen_t client_len = sizeof(client_sa);
        SocketHandle client_fd = accept(
            listen_fd_, (struct sockaddr *)&client_sa, &client_len);
        if (!socket_is_valid(client_fd)) {
            if (stopping_.load()) break;
            if (sock_is_eintr(sock_errno()) || sock_is_eagain(sock_errno())) continue;
            std::fprintf(stderr, "[server] accept() error: %s\n", sock_strerror());
            continue;
        }

        // Bound the detached handler population, including incomplete HTTP
        // requests. Reject without waiting for an overloaded client to read.
        if (active_clients_.load() >= 128) {
            if (sock_set_nonblock(client_fd)) {
                ClientSendBuffer reply;
                reply.append(format_http_response(503, "application/json",
                    "{\"error\":{\"message\":\"connection limit reached\",\"type\":\"server_error\"}}\n"));
                reply.flush(client_fd);
            }
            socket_close(client_fd);
            continue;
        }

        // Disable Nagle for low-latency SSE streaming.
        int flag = 1;
        setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, SETSOCKOPT_CAST &flag, sizeof(flag));

        // Spawn client thread (detached — client_main owns the fd).
        active_clients_.fetch_add(1);
        try {
            std::thread([this, client_fd]() {
                if (!run_worker_task("HTTP client", [&] { handle_client(client_fd); })) {
                    // Best effort only: an allocation failure must not escape again.
                    run_worker_task("HTTP error response", [&] {
                        send_error(client_fd, 500, "request handling failed");
                    });
                    socket_close(client_fd);
                }
                // Completion shares the lock used by the shutdown waiter.
                std::lock_guard<std::mutex> lk(clients_mu_);
                if (active_clients_.fetch_sub(1) == 1) clients_cv_.notify_all();
            }).detach();
        } catch (...) {
            socket_close(client_fd);
            std::lock_guard<std::mutex> lk(clients_mu_);
            if (active_clients_.fetch_sub(1) == 1) clients_cv_.notify_all();
        }
    }

    auto stop_worker = [](HttpServer * server) {
        server->request_stop();
        server->queue_cv_.notify_all();
    };
    routing_cv_.notify_all();
    stop_worker(this);
    for (auto & model : models_) stop_worker(model.server);
    engine_.stop_serving();
    for (auto & model : models_) model.server->engine_.stop_serving();

    // Every handler borrows a model context. Do not destroy those contexts
    // after an arbitrary grace period. Reads poll stopping_; workers have
    // retired all jobs and unblocked their client monitors before this wait.
    {
        std::unique_lock<std::mutex> lk(clients_mu_);
        clients_cv_.wait(lk, [this]() { return active_clients_.load() == 0; });
    }

    // shutdown() owns final persistence after run() has returned and all
    // borrowed model/client lifetimes have ended.

#if defined(_WIN32)
    // Status-event sockets remain owned until shutdown(). Keep Winsock alive
    // for their cleanup; the process reclaims the global runtime on exit.
#endif

    return 0;
}

// ─── Client thread ──────────────────────────────────────────────────────

void HttpServer::handle_client(SocketHandle fd) {
    HttpRequest hr;
    const auto read = http_transport::read_request(fd, hr, stopping_);
    if (read != http_transport::ReadResult::Ok) {
        if (read == http_transport::ReadResult::Invalid) send_error(fd, 400, "bad HTTP request");
        else if (read == http_transport::ReadResult::TimedOut && !stopping_.load())
            send_error(fd, 408, "HTTP request read deadline exceeded");
        socket_close(fd);
        return;
    }

    if (handle_expert_admin(fd, hr)) {
        socket_close(fd);
        return;
    }

    // CORS preflight.
    if (hr.method == "OPTIONS") {
        send_response(fd, 204, "", "");
        socket_close(fd);
        return;
    }

    // Health check.
    if (hr.method == "GET" && (hr.path == "/health" || hr.path == "/")) {
        send_response(fd, 200, "application/json", "{\"status\":\"ok\"}\n");
        socket_close(fd);
        return;
    }

    if (hr.method == "GET" && hr.path == "/ready") {
        const auto readiness = backend_.serving_readiness();
        json body = {{"ready", readiness.ready}, {"state", readiness.state}};
        send_response(fd, readiness.ready ? 200 : 503, "application/json", body.dump() + "\n");
        socket_close(fd);
        return;
    }

    if (hr.method == "GET" && hr.path == "/metrics") {
        const auto readiness = backend_.serving_readiness();
        // Operational JSON uses the existing synchronized status/memory views;
        // never walks owner-only graph or expert containers on a client thread.
        json body = {{"readiness", {{"ready", readiness.ready}, {"state", readiness.state}}},
                     {"pending_jobs", has_pending_jobs()},
                     {"server", status_.to_json()}, {"memory", memory_json()}};
        body["backend"] = json::parse(backend_.serving_metrics_json());
        const auto disk=disk_cache_.stats(); // Index counters only; no filesystem access.
        body["disk_prefix_cache"]={
            {"enabled",!config_.disk_cache_dir.empty()},
            {"ttl_hours",config_.disk_cache_ttl_hours},
            {"writes",disk.writes},{"write_bytes",disk.write_bytes},
            {"write_failures",disk.write_failures},{"write_cancelled",disk.write_cancelled},
            {"loads",disk.loads},{"load_deferred",disk.load_deferred},{"load_failures",disk.load_failures},
            {"pending_files",disk.pending_files},{"pending_bytes",disk.pending_bytes},
            {"backpressure_waits",disk.backpressure_waits},{"backpressure_skips",disk.backpressure_skips}};

        send_response(fd, 200, "application/json", body.dump() + "\n");
        socket_close(fd);
        return;
    }

    if (!models_.empty() && hr.method == "GET") {
        if (hr.path == "/props" || hr.path == "/status/json") {
            json body = hr.path == "/props" ? props_json() : status_.to_json();
            body.update(model_routing_status());
            send_response(fd, 200, "application/json", body.dump() + "\n");
            socket_close(fd);
            return;
        }
        if (hr.path == "/status" || hr.path == "/status/events") {
            send_error(fd, 404, "multi-model status is available at /status/json");
            socket_close(fd);
            return;
        }
    }

    // Introspection: server config + cache stats + arch + capabilities.
    if (hr.method == "GET" && hr.path == "/props") {
        json body = props_json();
        send_response(fd, 200, "application/json", body.dump() + "\n");
        socket_close(fd);
        return;
    }

    // Status page: serve HTML file from disk.
    if (hr.method == "GET" && hr.path == "/status") {
        if (status_html_path_.empty()) {
            send_error(fd, 404,
                "status.html not found. Set LUCE_SHARE_DIR or place it in share/status.html");
            socket_close(fd);
            return;
        }
        send_response(fd, 200, "text/html; charset=utf-8", status_html_);
        socket_close(fd);
        return;
    }

    // Status JSON snapshot (for non-SSE clients / debugging).
    if (hr.method == "GET" && hr.path == "/status/json") {
        send_response(fd, 200, "application/json",
            status_.to_json().dump(-1, ' ', false, json::error_handler_t::replace) + "\n");
        socket_close(fd);
        return;
    }

    // Status SSE stream: hold connection open and push updates.
    if (hr.method == "GET" && hr.path == "/status/events") {
        // Send SSE headers.
        const char * headers =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Connection: keep-alive\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "\r\n";
        if (!send_all(fd, headers, std::strlen(headers))) {
            socket_close(fd);
            return;
        }
        // Send initial state immediately.
        std::string initial = status_.to_sse_event();
        if (!send_all(fd, initial.data(), initial.size())) {
            socket_close(fd);
            return;
        }
        // Register for future broadcasts. The fd is NOT closed here — it stays
        // open until the client disconnects (detected on next broadcast send).
        status_subscribers_.adopt(fd);
        return;  // Do NOT close fd — it's now owned by the SSE broadcast loop.
    }

    // Models endpoint (including the existing Codex discovery schema).
    if (hr.method == "GET" && hr.path == "/v1/models") {
        const bool codex_schema = hr.query.find("client_version") != std::string::npos;
        json response = model_list_json(codex_schema);
        if (!models_.empty()) {
            const char * key = codex_schema ? "models" : "data";
            for (size_t i = 0; i < models_.size(); ++i) {
                if(i!=0) {
                    const auto listed=models_[i].server->model_list_json(codex_schema);
                    for(const auto &entry:listed[key])response[key].push_back(entry);
                }
            }
        }
        send_response(fd, 200, "application/json", response.dump() + "\n");
        socket_close(fd);
        return;
    }

    // Route POST endpoints.
    if (!route_request(fd, hr)) {
        send_error(fd, 404, "unknown endpoint");
    }
    socket_close(fd);
}

// Endpoint structure is parsed once by the listener. Model defaults, templates
// and token IDs are resolved only by the selected model's handler.
bool HttpServer::route_model_request(SocketHandle fd, ParsedRequest & req,
                                     bool count_only) {
    json & body = req.raw_body;
    const std::string requested = body.value("model", std::string());
    const bool unnamed = requested.empty() || requested == "auto";
    if (count_only && unnamed) {
        send_error(fd, 400, "token counting requires an explicit model name");
        return true;
    }
    // Generation always follows operator priority. Only token counting needs
    // an explicit tokenizer, since no generating model has been selected yet.
    const bool automatic = !count_only;

    // A routing reservation owns a backend slot through retirement and output
    // draining. Engine admission, on its worker, remains the KV authority.
    struct Reservation {
        HttpServer & owner;
        RoutedModel * model;
        RoutingAdmission admission = RoutingAdmission::handled;
        ~Reservation() {
            if (!model) return;
            std::lock_guard<std::mutex> lock(owner.routing_mu_);
            --model->in_flight;
            // Busy/unfit probes released no engine capacity. Waking peers
            // here makes waiting clients repeatedly trigger each other.
            if (admission == RoutingAdmission::handled) owner.routing_cv_.notify_all();
        }
    };
    struct Waiting {
        HttpServer & owner;
        bool active = false;
        ~Waiting() {
            if (!active) return;
            std::lock_guard<std::mutex> lock(owner.routing_mu_);
            --owner.routing_waiters_;
        }
    } waiting{*this};

    std::unordered_set<HttpServer *> unfit;
    for (;;) {
        if (http_detail::inspect_peer_socket(fd) ==
                http_detail::PeerSocketState::Disconnected) return true;
        bool known = automatic;
        for (auto & model : models_) {
            const auto profile=serving_profile_from_model(requested);
            const bool alias=profile && *profile!=ServingProfile::full &&
                model.server->backend_.supports_serving_profile(*profile);
            if (!automatic && requested != model.server->config_.model_name && !alias) continue;
            known = true;
            if (unfit.count(model.server)) continue;
            {
                std::lock_guard<std::mutex> lock(routing_mu_);
                if (stopping_.load()) break;
                if (!count_only && model.in_flight >= model.capacity) continue;
                if (!count_only) ++model.in_flight;
                if (waiting.active) {
                    --routing_waiters_;
                    waiting.active = false;
                }
            }
            Reservation reservation{*this, count_only ? nullptr : &model};
            // Always restart from the endpoint parse, before any model-specific
            // template, tokenizer, reasoning or sampler defaults were applied.
            ParsedRequest attempt = req;
            attempt.raw_body["model"] = alias?requested:model.server->config_.model_name;
            model.server->handle_model_request(fd, attempt, count_only,
                                               &reservation.admission);
            if (reservation.admission == RoutingAdmission::handled) return true;
            if (reservation.admission == RoutingAdmission::unfit) {
                if (!automatic) {
                    send_error(fd, 400, "request exceeds model context or KV pool capacity");
                    return true;
                }
                unfit.insert(model.server);
            }
        }
        if (unfit.size() == models_.size()) {
            send_error(fd, 400, "request exceeds the context or KV pool capacity of every model");
            return true;
        }
        if (!known) {
            send_error(fd, 404, "unknown model '" + requested + "'");
            return true;
        }
        if (!automatic || stopping_.load()) {
            send_error(fd, 503, "no available model capacity or server stopping");
            return true;
        }
        std::unique_lock<std::mutex> lock(routing_mu_);
        if (!waiting.active) {
            if (routing_waiters_ >= config_.routing_queue_limit) {
                lock.unlock();
                send_error(fd, 503, "model routing waiting queue is full");
                return true;
            }
            ++routing_waiters_;
            waiting.active = true;
        }
        // Capacity can also change inside an engine without HTTP retirement.
        // A bounded retry probes that state on its owning worker and observes
        // cancellation/shutdown even when all model reservations stay occupied.
        routing_cv_.wait_for(lock, kClientMonitorInterval);
        lock.unlock();
        if (http_detail::inspect_peer_socket(fd) ==
                http_detail::PeerSocketState::Disconnected) return true;
    }
}

json HttpServer::props_json() {
    json props = build_props_body(config_, prefix_cache_, tool_memory_);
    props["memory"] = memory_json();
    if (props.contains("pflash") && props["pflash"].value("enabled", false)) {
        props["pflash"]["failures"] = pflash_failure_counters_json();
        if (auto keep = pflash_keep_history_json(); !keep.is_null())
            props["pflash"]["keep_history"] = std::move(keep);
        if (auto unified = pflash_unified_json(); !unified.is_null())
            props["pflash"]["unified"] = std::move(unified);
    }
    return props;
}

json HttpServer::model_list_json(bool codex_schema) {
    const size_t index = codex_schema ? 1 : 0;
    std::call_once(model_list_once_[index], [&] {
        model_list_cache_[index] = model_list(config_, codex_schema);
    });
    return with_serving_profiles(model_list_cache_[index], codex_schema, backend_);
}

json HttpServer::model_routing_status() {
    json models = json::array();
    std::vector<RoutedModel> snapshot;
    int waiting = 0;
    {
        std::lock_guard<std::mutex> lock(routing_mu_);
        snapshot = models_;
        waiting = routing_waiters_;
    }
    // Model lifetimes are stable throughout run(); formatting snapshots must
    // not hold the reservation mutex needed by incoming requests.
    for (const auto & model : snapshot) {
        HttpServer & server = *model.server;
        json props = server.props_json();
        models.push_back({{"id", server.config_.model_name},
            {"capacity", model.capacity}, {"in_flight", model.in_flight},
            {"execution_mode", server.backend_.seq_engine() ? "batched" : "single-request"},
            {"target_device", server.config_.target_device},
            {"draft_device", server.config_.draft_device},
            {"max_context", server.config_.max_ctx},
            {"props", std::move(props)},
            {"status", server.status_.to_json()}});
    }
    return {{"routing", "primary-first"}, {"waiting", waiting},
            {"queue_limit", config_.routing_queue_limit}, {"models", models}};
}

// ─── Structured output ──────────────────────────────────────────────────

namespace http_detail {

nlohmann::ordered_json request_output_format(const std::string & body) {
    return request_output_format(nlohmann::ordered_json::parse(body, nullptr, false));
}

nlohmann::ordered_json request_output_format(const nlohmann::ordered_json & ordered) {
    if (!ordered.is_object()) return nullptr;
    if (ordered.contains("response_format")) return ordered["response_format"];
    if (ordered.contains("output_format")) return ordered["output_format"];
    const auto text = ordered.find("text");
    if (text != ordered.end() && text->is_object() && text->contains("format")) {
        return (*text)["format"];
    }
    return nullptr;
}

// A string member of a client object; "" when it is absent or not a string.
// (json::value would throw on a client's {"type": 1}.)
template <typename Json>
std::string string_member(const Json & object, const char * key) {
    if (!object.is_object()) return {};
    const auto it = object.find(key);
    return it != object.end() && it->is_string() ? it->template get<std::string>()
                                                 : std::string();
}

bool output_format_schema(const nlohmann::ordered_json & format,
                          nlohmann::ordered_json & schema, std::string & error) {
    schema = nullptr;
    if (format.is_null()) return true;
    if (!format.is_object()) {
        error = "response_format must be an object";
        return false;
    }
    if (format.contains("type") && !format["type"].is_string()) {
        error = "response_format type must be a string";
        return false;
    }
    const std::string type = string_member(format, "type");
    if (type.empty() || type == "text") return true;
    if (type == "json_object") {
        // A schema beside json_object narrows it, as in llama-server.
        schema = format.contains("schema") ? format["schema"]
                                           : nlohmann::ordered_json::object();
    } else if (type == "json_schema") {
        // Chat completions nest the schema under json_schema; responses and
        // messages put it on the format itself.
        const auto & holder = format.contains("json_schema") ? format["json_schema"] : format;
        schema = holder.is_object() && holder.contains("schema")
            ? holder["schema"] : nlohmann::ordered_json::object();
    } else {
        error = "response_format type must be text, json_object or json_schema, not '" +
                type + "'";
        return false;
    }
    if (!schema.is_object()) {
        error = "the response_format schema must be a JSON object";
        return false;
    }
    if (schema.empty()) schema["type"] = "object";  // an empty schema means any object
    return true;
}

bool tool_choice_requires_call(const json & tool_choice) {
    if (tool_choice.is_string()) {
        return tool_choice == "required" || tool_choice == "any";
    }
    if (!tool_choice.is_object()) return false;
    const std::string type = string_member(tool_choice, "type");
    return type == "any" || type == "tool" || type == "function" ||
           tool_choice.contains("function");
}

static std::string gbnf_literal(const std::string & text) {
    std::string out = "\"";
    for (const char c : text) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:   out += c;
        }
    }
    return out + "\"";
}

std::string output_constraint_grammar(const nlohmann::ordered_json & schema,
                                      const std::vector<std::string> & tool_openers) {
    return build_grammar([&](const GrammarBuilder & builder) {
        std::string replies;
        if (!schema.is_null()) {
            auto resolved = schema;
            builder.resolve_refs(resolved);
            replies = builder.add_schema("reply", resolved);
        }
        if (!tool_openers.empty()) {
            std::string openers;
            for (const auto & opener : tool_openers) {
                if (!openers.empty()) openers += " | ";
                openers += gbnf_literal(opener);
            }
            // The grammar only admits the opener; the tool parser reads the
            // call, and the constraint lets go of the output once it starts.
            if (!replies.empty()) replies += " | ";
            replies += builder.add_rule("tool-call", "(" + openers + ") .*");
        }
        builder.add_rule("root", "[ \\t\\n]{0,4} (" + replies + ")");
    });
}

}  // namespace http_detail

std::shared_ptr<const ConstraintVocab> HttpServer::output_constraint_vocab() {
    std::call_once(constraint_vocab_once_, [this] {
        std::vector<std::string> pieces((size_t) tokenizer_.vocab_size());
        for (int32_t id = 0; id < tokenizer_.vocab_size(); ++id) {
            pieces[(size_t) id] = tokenizer_.token_text(id);
        }
        constraint_vocab_ = ConstraintVocab::build(
            std::move(pieces), {tokenizer_.eos_id(), tokenizer_.eos_chat_id()});
    });
    return constraint_vocab_;
}

bool HttpServer::attach_output_constraint(SocketHandle fd, ParsedRequest & req) {
    nlohmann::ordered_json schema;
    std::string error;
    if (!http_detail::output_format_schema(req.output_format, schema, error)) {
        send_error(fd, 400, error);
        return false;
    }
    const bool tools_off = req.tool_choice == "none" ||
        http_detail::string_member(req.tool_choice, "type") == "none";
    const bool has_tools = req.tools.is_array() && !req.tools.empty() && !tools_off;
    const bool must_call = has_tools && http_detail::tool_choice_requires_call(req.tool_choice);
    if (schema.is_null() && !must_call) return true;

    // With tools the reply may call one first; a forced call must.
    std::vector<std::string> openers = has_tools ? tool_call_openers(req.tools)
                                                 : std::vector<std::string>{};
    std::string grammar;
    try {
        grammar = http_detail::output_constraint_grammar(
            must_call ? nlohmann::ordered_json() : schema, openers);
    } catch (const std::exception & e) {
        send_error(fd, 400, std::string("response_format: ") + e.what());
        return false;
    }
    static CompiledGrammarCache grammar_cache;
    auto matcher = grammar_cache.get(grammar, error);
    if (!matcher) {
        send_error(fd, 400, "response_format: " + error);
        return false;
    }
    OutputConstraint::Options options;
    if (req.started_in_thinking) {
        options.wait_for = config_.think_marker_token_ids.empty()
            ? std::string("</think>")
            : tokenizer_.decode(config_.think_marker_token_ids);
    }
    options.release_prefixes = std::move(openers);
    options.calls_only = must_call;
    req.sampler.constraint = std::make_shared<OutputConstraint>(
        output_constraint_vocab(), std::move(matcher), std::move(options));
    return true;
}

// ─── Request parsing ────────────────────────────────────────────────────

// Fields shared by every endpoint: stream/model/max-tokens, sampler,
// tools, prefix-cache overrides, stop sequences.
bool HttpServer::parse_common_request_fields(
        SocketHandle fd, const json & body, ParsedRequest & req) {
    req.stream = body.value("stream", false);
    req.model = config_.model_name;
    req.serving_profile = ServingProfile::full;
    if (body.contains("model") && body["model"].is_string()) {
        const auto requested = body["model"].get<std::string>();
        const auto profile = serving_profile_from_model(requested);
        if (profile && *profile != ServingProfile::full) {
            if (!backend_.supports_serving_profile(*profile)) {
                send_error(fd, 404, "requested fast serving profile is not available");
                return false;
            }
            req.serving_profile = *profile;
            req.model = requested;
        } else if (requested.rfind("ds41-fast",0)==0) {
            send_error(fd, 404, "unknown fast serving profile");
            return false;
        }
    }
    req.disk_cache_policy = config_.disk_cache_policy;

    // Accept the output-token names used by each supported API dialect.
    // Default when the client omits all three: --default-max-tokens, so
    // thinking-budget requests that omit max_tokens keep headroom for the
    // visible reply after thinking.
    req.max_output =
        resolve_max_output_tokens(body, config_.default_max_tokens);
    // Spec §4.4: clamp request max_tokens to --default-max-tokens.
    if (req.max_output > config_.default_max_tokens) {
        std::fprintf(stderr,
            "[server] max_tokens=%d clamped to default_max_tokens=%d\n",
            req.max_output, config_.default_max_tokens);
        req.max_output = config_.default_max_tokens;
    }

    req.sampler = parse_request_sampler(body, config_.sampler_defaults);
    if (body.contains("tools")) req.tools = body["tools"];
    // Tool choice constraint for hint generation.
    if (body.contains("tool_choice")) req.tool_choice = body["tool_choice"];

    if (body.contains("prefix_cache") && body["prefix_cache"].is_object()) {
        const auto & prefix_cache = body["prefix_cache"];
        if (prefix_cache.contains("scope") && prefix_cache["scope"].is_string() &&
            !apply_request_scope_override(
                req.disk_cache_policy, prefix_cache["scope"].get<std::string>())) {
            send_error(fd, 400,
                "prefix_cache.scope must be off, full, auto, auto:<window>, or a positive token count");
            return false;
        }
        if (prefix_cache.contains("window") &&
            prefix_cache["window"].is_number_integer()) {
            const int window = prefix_cache["window"].get<int>();
            if (window <= 0 || window > 1000000) {
                send_error(fd, 400,
                           "prefix_cache.window must be a positive integer");
                return false;
            }
            req.disk_cache_policy.auto_window = window;
        }
    }

    // Stop sequences — OpenAI uses "stop" (string or array), Anthropic
    // uses "stop_sequences" (array).
    if (body.contains("stop")) {
        const auto & stop = body["stop"];
        if (stop.is_string()) {
            std::string value = stop.get<std::string>();
            if (!value.empty()) req.stop_sequences.push_back(std::move(value));
        } else if (stop.is_array()) {
            for (const auto & item : stop) {
                if (!item.is_string()) continue;
                std::string value = item.get<std::string>();
                if (!value.empty()) req.stop_sequences.push_back(std::move(value));
            }
        }
    }
    if (body.contains("stop_sequences") && body["stop_sequences"].is_array()) {
        for (const auto & item : body["stop_sequences"]) {
            if (!item.is_string()) continue;
            std::string value = item.get<std::string>();
            if (!value.empty()) req.stop_sequences.push_back(std::move(value));
        }
    }
    return true;
}

// Path dispatch: sets the API format, response id, and message
// extraction for each supported dialect.
bool HttpServer::parse_endpoint_request(
        const std::string & path, const json & body, ParsedRequest & req,
        bool & count_tokens_only) {
    count_tokens_only = false;
    if (path == "/v1/chat/completions") {
        req.format = ApiFormat::OPENAI_CHAT;
        req.response_id = generate_id("chatcmpl");
        req.messages = require_messages_array(body);
        // Strip volatile billing header from messages[0] (OpenAI system).
        if (req.messages.is_array() && !req.messages.empty()) {
            auto & first_message = req.messages[0];
            if (first_message.is_object() &&
                first_message.value("role", "") == "system" &&
                first_message.contains("content") &&
                first_message["content"].is_string()) {
                first_message["content"] = normalize_system_for_cache(req.messages);
            }
        }
        return true;
    }
    if (path == "/v1/messages/count_tokens") {
        // Shares Anthropic's message parsing; the flag makes route_request
        // short-circuit before enqueueing a generation job.
        req.format = ApiFormat::ANTHROPIC;
        req.response_id = generate_id("count");
        req.messages = body.value("messages", json::array());
        normalize_anthropic_system(body, req.messages);
        count_tokens_only = true;
        return true;
    }
    if (path == "/v1/messages") {
        req.format = ApiFormat::ANTHROPIC;
        req.response_id = generate_id("msg");
        req.messages = require_messages_array(body);
        normalize_anthropic_system(body, req.messages);
        return true;
    }
    if (path == "/v1/responses") {
        req.format = ApiFormat::RESPONSES;
        req.response_id = generate_id("resp");
        // Responses API uses "input" instead of "messages".
        if (body.contains("input")) req.messages = body["input"];
        if (body.contains("instructions")) {
            // Strip billing header from codex instructions before hashing.
            std::string instructions = normalize_system_for_cache(body["instructions"]);
            json system_message = {{"role", "system"}, {"content", instructions}};
            if (req.messages.is_array()) {
                req.messages.insert(req.messages.begin(), system_message);
            } else {
                req.messages = json::array({
                    system_message,
                    {{"role", "user"},
                     {"content", body.value("input", json())}},
                });
            }
        }
        return true;
    }
    return false;
}

void apply_request_reasoning(
        const json & body, const ServerConfig & config, ParsedRequest & req) {
    // Explicit thinking budgets override reasoning-effort tiers. Template
    // kwargs can still override whether the rendered prompt enables thinking.
    // Default: thinking OFF (Qwen3.6 thinking wrecks DFlash acceptance
    // rates; clients opt in explicitly). Qwen3.8-Flash-Next's own template
    // thinks by default, so it keeps the budget envelope on unless disabled.
    bool enable_thinking = config.arch == "qwen4exp";
    int request_budget_tokens = -1;
    int request_reply_budget = -1;
    int effort_phase1_cap = -1;
    bool effort_set = false;
    std::string normalized_effort;

    req.thinking_opt_in = enable_thinking;
    req.per_req_phase1_cap = -1;
    req.per_req_reply_budget = -1;
    req.preserve_thinking = -1;

    auto apply_reasoning_effort = [&](const std::string & effort) {
        const bool ds41 = config.arch == "deepseek41";
        const bool numeric = ds41 && !effort.empty() && effort.size()<=3 &&
            effort.find_first_not_of("0123456789")==std::string::npos;
        const int native_budget = numeric ? std::stoi(effort) : 0;
        if (ds41 && ((numeric && (native_budget<1 || native_budget>100)) ||
                (!numeric && effort!="none" && effort!="minimal" && effort!="low" &&
                 effort!="medium" && effort!="high" && effort!="xhigh" &&
                 effort!="x-high" && effort!="max")))
            throw std::invalid_argument("DS4.1 reasoning effort must be a supported level or a string from 1 to 100");
        if (effort == "none") {
            enable_thinking = false;
            normalized_effort.clear();
            effort_set = true;
            return;
        }

        // Five-tier vocabulary (spec §4.2). Unknown tier → high.
        int tier_value = config.effort_tiers.high;
        if (effort == "minimal" || effort == "low") {
            tier_value = config.effort_tiers.low;
            normalized_effort = "low";
        } else if (effort == "medium") {
            tier_value = config.effort_tiers.medium;
            normalized_effort = arch_is_deepseek4_family(config.arch) ? "high" : "medium";
        } else if (effort == "xhigh") {
            // DeepSeek V4 Flash's OpenAI-compatible APIs map xhigh to high.
            // Other architectures retain Lucebox's x-high tier alias.
            if (arch_is_deepseek4_family(config.arch)) {
                tier_value = config.effort_tiers.high;
                normalized_effort = "high";
            } else {
                tier_value = config.effort_tiers.x_high;
                normalized_effort = "x-high";
            }
        } else if (effort == "x-high") {
            // Hyphenated x-high is Lucebox's explicit five-tier extension.
            tier_value = config.effort_tiers.x_high;
            normalized_effort = arch_is_deepseek4_family(config.arch) ? "max" : "x-high";
        } else if (effort == "max") {
            tier_value = config.effort_tiers.max;
            normalized_effort = "max";
        } else if (numeric) {
            normalized_effort = effort;
            tier_value = native_budget<=50 ? config.effort_tiers.low :
                native_budget<=75 ? config.effort_tiers.high : config.effort_tiers.max;
        } else {
            normalized_effort = "high";
        }

        effort_phase1_cap = tier_value;
        effort_set = true;
        enable_thinking = true;
        // Spec §4.2: reasoning effort activates the budget envelope.
        req.thinking_opt_in = true;
    };

    if (body.contains("reasoning") && !body["reasoning"].is_null() && !body["reasoning"].is_object())
        throw std::invalid_argument("reasoning must be an object");
    if (body.contains("reasoning_effort") && !body["reasoning_effort"].is_null() && !body["reasoning_effort"].is_string())
        throw std::invalid_argument("reasoning_effort must be a string");
    if (body.contains("reasoning") && body["reasoning"].is_object()) {
        const auto & reasoning = body["reasoning"];
        if (reasoning.contains("effort") && !reasoning["effort"].is_null()) {
            apply_reasoning_effort(reasoning.value("effort", "high"));
        } else {
            enable_thinking = true;
        }
    }
    if (!effort_set && body.contains("reasoning_effort") &&
        body["reasoning_effort"].is_string()) {
        apply_reasoning_effort(body["reasoning_effort"].get<std::string>());
    }
    if (body.contains("thinking") && body["thinking"].is_boolean()) {
        enable_thinking = body["thinking"].get<bool>();
        req.thinking_opt_in = enable_thinking;
    } else if (body.contains("thinking") && !body["thinking"].is_null() && !body["thinking"].is_object()) {
        throw std::invalid_argument("thinking must be a boolean or an object");
    }
    if (body.contains("thinking") && body["thinking"].is_object()) {
        const auto & thinking = body["thinking"];
        for (const char *field : {"budget_tokens","reply_budget"})
            if (thinking.contains(field) && (!thinking[field].is_number_integer() ||
                    thinking[field]<0 || thinking[field]>INT_MAX))
                throw std::invalid_argument(std::string("thinking.")+field+" must be a nonnegative integer");
        if (thinking.contains("type") && (!thinking["type"].is_string() ||
                (thinking["type"]!="enabled" && thinking["type"]!="disabled" && thinking["type"]!="adaptive")))
            throw std::invalid_argument("thinking.type must be enabled, disabled or adaptive");
        // "adaptive" (Claude Code's default) leaves thinking to the model: the
        // same as no thinking field.
        if (thinking.contains("type") && thinking.value("type", "") != "adaptive") {
            const bool enabled = thinking.value("type", "") == "enabled";
            enable_thinking = enabled;
            req.thinking_opt_in = enabled;
        }
        if (thinking.contains("budget_tokens") &&
            thinking["budget_tokens"].is_number_integer()) {
            request_budget_tokens = thinking["budget_tokens"].get<int>();
        }
        if (thinking.contains("reply_budget") &&
            thinking["reply_budget"].is_number_integer()) {
            request_reply_budget = thinking["reply_budget"].get<int>();
        }
    }
    if (body.contains("chat_template_kwargs") &&
        body["chat_template_kwargs"].is_object()) {
        const auto & kwargs = body["chat_template_kwargs"];
        if (!effort_set && kwargs.contains("reasoning_effort") &&
            kwargs["reasoning_effort"].is_string()) {
            apply_reasoning_effort(
                kwargs["reasoning_effort"].get<std::string>());
        }
        if (kwargs.contains("thinking") && kwargs["thinking"].is_boolean()) {
            enable_thinking = kwargs["thinking"].get<bool>();
        }
        if (kwargs.contains("enable_thinking")) {
            if (!kwargs["enable_thinking"].is_boolean())
                throw std::invalid_argument("chat_template_kwargs.enable_thinking must be a boolean");
            enable_thinking = kwargs["enable_thinking"].get<bool>();
        }
        if (kwargs.contains("preserve_thinking") &&
            kwargs["preserve_thinking"].is_boolean()) {
            req.preserve_thinking = kwargs["preserve_thinking"].get<bool>() ? 1 : 0;
        }
    }
    // DeepSeek uses high whenever thinking is enabled without an explicit
    // model-facing effort. Only API-style thinking.type="enabled" also selects
    // the high budget tier; bare template toggles affect rendering alone.
    if (enable_thinking && arch_is_deepseek4_family(config.arch) &&
        normalized_effort.empty()) {
        normalized_effort = "high";
        if (req.thinking_opt_in) {
            effort_phase1_cap = config.effort_tiers.high;
            effort_set = true;
        }
    }
    if (!enable_thinking) {
        normalized_effort.clear();
        req.thinking_opt_in = false;
    }
    req.thinking_enabled = enable_thinking;
    req.reasoning_effort = normalized_effort;

    // Spec §4.3 combined precedence + §4.4 clamping: thinking.budget_tokens
    // (if set) wins over reasoning.effort for the phase-1 cap; either is
    // clamped to the server ceilings.
    if (req.thinking_opt_in && request_budget_tokens >= 0) {
        req.per_req_phase1_cap =
            (std::min)(request_budget_tokens, config.think_max_tokens);
        if (request_budget_tokens > config.think_max_tokens) {
            std::fprintf(stderr,
                "[server] thinking.budget_tokens=%d clamped to "
                "think_max_tokens=%d\n",
                request_budget_tokens, config.think_max_tokens);
        }
    } else if (req.thinking_opt_in && effort_set) {
        // Spec §4.4: effective cap is min(tier value, max_tokens - reply
        // reserve). Tier values can legitimately exceed default_max_tokens;
        // clients that want the full tier budget must pass an explicit
        // max_tokens. Otherwise we narrow silently to fit.
        const int reply_reserve = luce::common::reply_reserve_within(
            config.hard_limit_reply_budget, req.max_output);
        const int max_output_phase1_room =
            (std::max)(0, req.max_output - reply_reserve);
        req.per_req_phase1_cap =
            (std::min)(effort_phase1_cap, max_output_phase1_room);
        if (effort_phase1_cap > max_output_phase1_room) {
            std::fprintf(stderr,
                "[server] reasoning.effort tier=%d narrowed to %d "
                "(max_tokens=%d - reply reserve=%d); "
                "pass a larger max_tokens to use the full tier budget\n",
                effort_phase1_cap, req.per_req_phase1_cap,
                req.max_output, reply_reserve);
        }
    }
    if (req.thinking_opt_in && request_reply_budget >= 0) {
        req.per_req_reply_budget =
            (std::min)(request_reply_budget, config.hard_limit_reply_budget);
        if (request_reply_budget > config.hard_limit_reply_budget) {
            std::fprintf(stderr,
                "[server] thinking.reply_budget=%d clamped to "
                "hard_limit_reply_budget=%d\n",
                request_reply_budget, config.hard_limit_reply_budget);
        }
    }
    // (The effort tier doesn't influence reply_budget — spec §4.2: the
    // reply reserve falls back to --hard-limit-reply-budget.)
}

bool HttpServer::render_messages_to_text(
        const std::vector<ChatMessage> & chat_messages,
        const ParsedRequest & req, bool add_generation_prompt,
        std::string & rendered, std::string & error) {
    std::string tools_json;
    if (req.tools.is_array() && !req.tools.empty()) {
        tools_json = req.tools.dump();
    }

    if (!config_.chat_template_src.empty()) {
        // Custom templates receive structured calls and normalized schemas;
        // unlike the built-in renderers, they cannot safely replay raw turns.
        //
        // Special tokens like <|im_start|> / <|im_end|> are stored verbatim
        // in the GGUF vocab — use raw_token() to skip the GPT-2 byte decode
        // (otherwise <0xC4><0x91> nonsense appears).
        const std::string & bos = tokenizer_.bos_id() >= 0
            ? tokenizer_.raw_token(tokenizer_.bos_id())
            : std::string();
        const std::string & eos = tokenizer_.eos_id() >= 0
            ? tokenizer_.raw_token(tokenizer_.eos_id())
            : std::string();
        try {
            rendered = render_chat_template_jinja(
                config_.chat_template_src, chat_messages, bos, eos,
                add_generation_prompt,
                req.thinking_enabled, tools_json,
                config_.arch == "qwen4exp" ? qwen4exp_template_effort(req.reasoning_effort) : std::string(),
                req.preserve_thinking);
        } catch (const std::exception & e) {
            error = std::string("chat template (jinja) render failed: ") + e.what();
            return false;
        }
    } else {
        rendered = render_chat_template(
            chat_messages, chat_format_, add_generation_prompt,
            req.thinking_enabled, tools_json, req.reasoning_effort);
    }

    return true;
}

// Render messages to prompt text and tokenize into req.prompt_tokens.
bool HttpServer::render_and_tokenize_request(
        SocketHandle fd, const std::vector<ChatMessage> & chat_messages,
        ParsedRequest & req) {
    std::string error;
    if (!render_messages_to_text(chat_messages, req,
                                 /*add_generation_prompt=*/true,
                                 req.rendered_prompt, error)) {
        // The template rejected these messages: a client error, which a
        // client must not retry as it would a server failure.
        send_error(fd, 400, error);
        return false;
    }
    req.started_in_thinking = prompt_ends_in_open_think(req.rendered_prompt);
    req.prompt_tokens = tokenizer_.encode(req.rendered_prompt);
    return true;
}

// Context-length gate. Oversized prompts pass through when compression
// (pflash) will run — the post-compress check is the real gate.
bool HttpServer::validate_request_context(
        SocketHandle fd, ParsedRequest & req, bool routed) {
    const int prompt_tokens = (int) req.prompt_tokens.size();
    const bool pflash_will_run =
        !req.images && config_.pflash_mode != ServerConfig::PflashMode::OFF &&
        drafter_tokenizer_ != nullptr &&
        (config_.pflash_mode == ServerConfig::PflashMode::ALWAYS ||
         prompt_tokens >= config_.pflash_threshold);
    if (!routed && !pflash_will_run) {
        const int fitted =
            fit_reply_to_context(prompt_tokens, req.max_output, config_.max_ctx);
        if (fitted > 0 && fitted < req.max_output) {
            std::fprintf(stderr,
                "[server] max_tokens=%d trimmed to %d: the prompt takes %d of "
                "the %d-token context\n",
                req.max_output, fitted, prompt_tokens, config_.max_ctx);
            req.max_output = fitted;
        }
    }
    if (!should_reject_oversized(
            prompt_tokens, req.max_output, config_.max_ctx, pflash_will_run)) {
        return true;
    }
    if (!routed) {
        if (pflash_will_run) {
            // PFlash takes raw prompts up to --max-ctx (it makes room for the reply), so only the prompt counts.
            send_error(fd, 400,
                "This model's maximum context length is " + std::to_string(config_.max_ctx) +
                " tokens. However, your messages resulted in " + std::to_string(prompt_tokens) +
                " tokens. Please reduce the length of the messages.");
        } else {
            send_error(fd, 400,
                context_overflow_message(
                    config_.max_ctx, prompt_tokens, req.max_output));
        }
    }
    return false;
}

void HttpServer::log_parsed_request(const ParsedRequest & req) const {
    std::fprintf(stderr,
        "[server] chat %s format=%s stream=%s msgs=%zu tools=%zu prompt_tokens=%zu "
        "max_tokens=%d max_ctx=%d thinking=%s reasoning_effort=%s "
        "started_in_thinking=%s stops=%zu grammar=%s model=%s\n",
        req.response_id.c_str(), api_format_name(req.format),
        req.stream ? "true" : "false",
        json_array_size(req.messages), json_array_size(req.tools),
        req.prompt_tokens.size(), req.max_output, config_.max_ctx,
        req.thinking_enabled ? "true" : "false",
        !req.thinking_enabled ? "none" :
            (req.reasoning_effort.empty() ? "default" :
                req.reasoning_effort.c_str()),
        req.started_in_thinking ? "true" : "false",
        req.stop_sequences.size(), req.sampler.constraint ? "on" : "off",
        req.model.c_str());
}

RoutingAdmission HttpServer::enqueue_request_and_wait(SocketHandle fd, ParsedRequest req,
                                           bool report_admission) {
    // Set socket non-blocking for send() stall detection during streaming.
    sock_set_nonblock(fd);

    ServerJob job;
    job.fd = fd;
    job.req = std::move(req);
    job.report_admission = report_admission;
    enqueue(&job);

    // The worker can spend minutes in prefill before its first token. Keep the
    // SSE response active and watch the read side independently so an orderly
    // client close is observed before the kernel send buffer eventually fills.
    std::unique_lock<std::mutex> lock(job.mu);
    while (!job.done) {
        if (job.cv.wait_for(lock, kClientMonitorInterval,
                            [&]() { return job.done; })) {
            break;
        }

        lock.unlock();
        const auto peer_state = http_detail::inspect_peer_socket(fd);
        if (peer_state == http_detail::PeerSocketState::Disconnected) {
            job.client_disconnected.store(true, std::memory_order_release);
        } else {
            // Once queued, this stack-owned job must outlive its worker.
            // A heartbeat allocation failure therefore cancels the connection
            // but continues waiting for the worker's terminal notification.
            if (!run_worker_task("request heartbeat", [&] {
                    maybe_send_job_heartbeat(
                        &job,
                        peer_state == http_detail::PeerSocketState::ReadClosed);
                })) {
                job.client_disconnected.store(true, std::memory_order_release);
            }
        }
        lock.lock();
    }
    const auto admission = job.admission;
    lock.unlock();
    if (!report_admission && admission == RoutingAdmission::busy && stopping_.load())
        send_error(fd, 503, "server is shutting down");
    return admission;
}

bool HttpServer::route_request(SocketHandle fd, const HttpRequest & hr) {
    if (hr.method != "POST") return false;

    std::fprintf(stderr, "[server] request path=%s body_bytes=%zu\n",
                 hr.path.c_str(), hr.body.size());

    ParsedRequest req;
    bool count_tokens_only = false;
    try {
        // Parse once with ordering retained for constrained output schemas.
        const auto ordered = nlohmann::ordered_json::parse(hr.body);
        req.raw_body = ordered;
        req.output_format = http_detail::request_output_format(ordered);
    } catch (const json::parse_error & e) {
        send_error(fd, 400, std::string("JSON parse error: ") + e.what());
        return true;
    }
    try {
        if (!parse_endpoint_request(hr.path, req.raw_body, req, count_tokens_only))
            return false;
    } catch (const json::exception & e) {
        send_error(fd, 400, std::string("Invalid request: ") + e.what());
        return true;
    } catch (const std::invalid_argument & e) {
        send_error(fd, 400, std::string("Invalid request: ") + e.what());
        return true;
    }
    // Execution is deliberately outside the parse/validation catches: an
    // internal failure must never be mislabeled as malformed client JSON.
    return models_.empty()
        ? handle_model_request(fd, req, count_tokens_only)
        : route_model_request(fd, req, count_tokens_only);
}

bool HttpServer::handle_model_request(SocketHandle fd, ParsedRequest & req,
                                      bool count_tokens_only,
                                      RoutingAdmission * admission) {
#if !defined(_WIN32)
    if (!count_tokens_only && req.format == ApiFormat::OPENAI_CHAT &&
        tool_checks::requested(req.raw_body, config_.tool_checks)) {
        return serve_with_tool_checks(fd, req, admission);
    }
#endif
    try {
        const json & body = req.raw_body;
        if (!parse_common_request_fields(fd, body, req)) return true;
        // Image extraction and redaction apply only to an image-capable
        // backend; every other backend sees the request exactly as before.
        std::vector<EncodedImage> encoded_images;
        if (config_.image_input_enabled) {
            json normalized;
            std::string extraction_error;
            const ImageRequestPolicy image_policy{
                req.format == ApiFormat::OPENAI_CHAT,
                config_.image_input_enabled,
                backend_.image_placeholder()};
            if (!prepare_request_images(req.messages, image_policy, normalized,
                                        encoded_images, extraction_error)) {
                send_error(fd, 400, extraction_error);
                return true;
            }
            req.messages = std::move(normalized);
            redact_image_urls(req.raw_body);
            redact_image_urls(req.messages);
        }

        const std::vector<ChatMessage> chat_messages =
            normalize_chat_messages(req.messages, req.format, tool_memory_,
                                    config_.chat_template_src.empty());
        req.ends_with_tool_result =
            http_detail::ends_with_tool_result(chat_messages);
        // Reasoning must be applied BEFORE rendering: the template injects
        // the empty <think>\n\n</think>\n\n block when thinking is disabled.
        apply_request_reasoning(body, config_, req);
        // req.sampler was built by parse_common_request_fields above, before
        // the final thinking state was known — it can only have applied the
        // thinking-mode `sampler_defaults`. Now that req.thinking_enabled is
        // resolved, backfill any still-omitted fields from the card's
        // no-thinking defaults when thinking ended up OFF.
        if (!req.thinking_enabled) {
            apply_no_thinking_sampler_defaults(
                body, config_.sampler_defaults_no_thinking, req.sampler);
        }
        // Bandit: parse session_id from extra_body (opt-in adaptive keep_ratio).
        req.session_id = parse_session_id_from_body(body);
        req.pflash_query = parse_pflash_query_from_body(body);
        req.pflash_required = parse_pflash_required_from_body(body);

        // PPP rearrange (optional): peel ephemeral system banners into a
        // following system message so the first chat boundary is stable.
        std::vector<ChatMessage> render_messages = chat_messages;
        if (encoded_images.empty() && config_.ppp_enabled && config_.ppp_rearrange && !req.tools.empty()) {
            auto layout = PinFriendlyPrompt::rearrange(chat_messages, true);
            if (layout.rearranged) {
                render_messages = std::move(layout.messages);
                // Keep FlowKV / response formatting aligned with the served
                // layout (FlowKV re-renders from req.messages).
                if (req.messages.is_array() && !req.messages.empty() &&
                    req.messages[0].value("role", "") == "system" &&
                    render_messages.size() >= 2) {
                    req.messages[0]["content"] = render_messages[0].content;
                    json meta = {
                        {"role", "system"},
                        {"content", render_messages[1].content},
                    };
                    req.messages.insert(req.messages.begin() + 1, std::move(meta));
                }
                std::fprintf(stderr,
                    "[ppp] rearranged: peeled ephemeral system tail\n");
            }
        }

        if (!render_and_tokenize_request(fd, render_messages, req)) return true;

        std::string image_error;
        const ImagePrepareStatus image_status = backend_.prepare_images(
                req.prompt_tokens, std::move(encoded_images),
                uint64_t(std::max(0, config_.max_ctx)), uint64_t(std::max(0, req.max_output)),
                req.images, image_error);
        if (image_status != ImagePrepareStatus::ok) {
            // A full image gate is capacity, not a bad request: clients retry 503.
            send_error(fd, image_status == ImagePrepareStatus::busy ? 503 : 400, image_error);
            return true;
        }

        // count_tokens: short-circuit after tokenization. Skip generation
        // entirely — Anthropic's contract is just {"input_tokens": N}.
        if (count_tokens_only) {
            const json response = {
                {"input_tokens", (int) req.prompt_tokens.size()},
            };
            send_response(fd, 200, "application/json", response.dump() + "\n");
            return true;
        }
        if (!attach_output_constraint(fd, req)) return true;
    } catch (const json::parse_error & e) {
        send_error(fd, 400, std::string("JSON parse error: ") + e.what());
        return true;
    } catch (const json::exception & e) {
        send_error(fd, 400, std::string("Invalid request: ") + e.what());
        return true;
    } catch (const std::invalid_argument & e) {
        send_error(fd, 400, std::string("Invalid request: ") + e.what());
        return true;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "[server] request preparation failed: %s\n", e.what());
        send_error(fd, 500, "request preparation failed");
        return true;
    }

    if (!validate_request_context(fd, req, admission != nullptr)) {
        if (admission) *admission = RoutingAdmission::unfit;
        return true;
    }
    log_parsed_request(req);
    const auto outcome = enqueue_request_and_wait(fd, std::move(req), admission != nullptr);
    if (admission) *admission = outcome;
    return true;
}

namespace {

// Keeps a held SSE response open with comment lines while the checks run.
class SseKeepAlive {
public:
    explicit SseKeepAlive(std::function<bool()> beat)
        : beat_(std::move(beat)), thread_([this] { run(); }) {}
    ~SseKeepAlive() { stop(); }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stopped_ = true;
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
    }

private:
    void run() {
        std::unique_lock<std::mutex> lock(mu_);
        while (!cv_.wait_for(lock, kSseHeartbeatInterval, [this] { return stopped_; })) {
            if (!beat_()) return;
        }
    }

    std::function<bool()> beat_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stopped_ = false;
    std::thread thread_;
};

}  // namespace

bool HttpServer::inner_chat_completion(const json & request, RoutingAdmission * admission,
                                       int & status, std::string & body) {
#if defined(_WIN32)
    (void) request; (void) admission;
    status = 501;
    body = json({{"error", {{"message", "tool checks need socketpair"}}}}).dump();
    return true;
#else
    int pair[2];
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, pair) != 0) {
        status = 500;
        body = json({{"error", {{"message", std::string("socketpair: ") + sock_strerror()}}}}).dump();
        return true;
    }
    struct SocketPairOwner {
        SocketHandle * sockets;
        ~SocketPairOwner() { socket_close(sockets[0]); socket_close(sockets[1]); }
    } sockets{pair};
    std::string raw;
    bool reader_ok = false;
    std::thread reader([&] {
        reader_ok = run_worker_task("tool-check response capture", [&] {
            char buf[65536];
            for (;;) {
                const ssize_t n = ::recv(pair[1], buf, sizeof(buf), 0);
                if (n > 0) {
                    if (raw.size() + size_t(n) > 64u * 1024 * 1024)
                        throw std::length_error("tool-check response exceeds capture limit");
                    raw.append(buf, size_t(n));
                } else if (n == 0 || !sock_is_eintr(sock_errno())) break;
            }
        });
        if (!reader_ok) ::shutdown(pair[1], SHUT_RDWR);
    });
    RoutingAdmission outcome = RoutingAdmission::handled;
    const bool prepared = run_worker_task("tool-check subrequest", [&] {
        ParsedRequest inner;
        bool count_only = false;
        inner.raw_body = request;
        inner.output_format = http_detail::request_output_format(nlohmann::ordered_json(request));
        parse_endpoint_request("/v1/chat/completions", inner.raw_body, inner, count_only);
        handle_model_request(pair[0], inner, false, admission ? &outcome : nullptr);
    });
    if (!prepared) run_worker_task("tool-check failure response", [&] {
        send_error(pair[0], 500, "tool-check subrequest failed");
    });
    ::shutdown(pair[0], SHUT_WR);
    reader.join();
    if (!reader_ok) {
        status = 500;
        body = R"({"error":{"message":"tool-check response capture failed","type":"server_error"}})";
        return true;
    }
    if (admission) {
        *admission = outcome;
        if (outcome != RoutingAdmission::handled) return false;
    }
    const size_t head_end = raw.find("\r\n\r\n");
    status = raw.size() > 12 && raw.rfind("HTTP/1.1 ", 0) == 0 ? std::atoi(raw.c_str() + 9) : 500;
    body = head_end == std::string::npos ? raw : raw.substr(head_end + 4);
    return true;
#endif
}

bool HttpServer::serve_with_tool_checks(SocketHandle fd, ParsedRequest & req,
                                        RoutingAdmission * admission) {
    namespace tc = tool_checks;
    const auto started = std::chrono::steady_clock::now();
    const bool stream = req.raw_body.value("stream", false);
    const json request = tc::agent_request(req.raw_body, tc::kEffort);
    const json & messages = request["messages"];

    // A routed request reports admission before any byte goes out, so its
    // stream opens after the first pass; otherwise it opens now.
    std::unique_ptr<SseKeepAlive> keepalive;
    auto open_stream = [&] {
        if (!stream || keepalive) return;
        std::string header = "HTTP/1.1 200 OK\r\n";
        if (config_.enable_cors) header += "Access-Control-Allow-Origin: *\r\n";
        header += "Content-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                  "Connection: keep-alive\r\n\r\n";
        send_all(fd, header.data(), header.size());
        keepalive = std::make_unique<SseKeepAlive>([fd] {
            constexpr size_t size = sizeof(kSseHeartbeat) - 1;
            const auto sent = ::send(fd, kSseHeartbeat, size, MSG_NOSIGNAL | MSG_DONTWAIT);
            if (sent == static_cast<ssize_t>(size)) return true;
            // A partial comment must never be followed by a data frame. The
            // optional check stream is best effort; close instead of waiting.
            ::shutdown(fd, SHUT_RDWR);
            return false;
        });
    };
    if (!admission) open_stream();

    // A pass that fails leaves the reply it would have replaced.
    auto pass = [&](const json & body, json & response) {
        if (http_detail::inspect_peer_socket(fd) == http_detail::PeerSocketState::Disconnected) {
            return false;
        }
        int status = 0;
        std::string raw;
        if (!inner_chat_completion(body, nullptr, status, raw) || status != 200) return false;
        response = json::parse(raw, nullptr, false);
        return !response.is_discarded() && tc::reply_message(response) != nullptr;
    };

    int status = 0;
    std::string raw;
    if (!inner_chat_completion(request, admission, status, raw)) return true;
    json response = json::parse(raw, nullptr, false);
    json * reply = status == 200 && !response.is_discarded() ? tc::reply_message(response) : nullptr;
    if (!reply) {
        if (keepalive) {
            keepalive->stop();
            raw.erase(raw.find_last_not_of(" \r\n") + 1);
            const std::string error = "data: " + raw + "\n\ndata: [DONE]\n\n";
            send_all(fd, error.data(), error.size());
        } else {
            send_response(fd, status ? status : 500, "application/json", raw);
        }
        return true;
    }
    open_stream();

    const char * replan = "-";
    const char * final_check = "-";
    if (tc::needs_replan(*reply)) {
        json again;
        json * again_reply = pass(tc::with_note(request, *reply, tc::kReplanNote), again)
            ? tc::reply_message(again) : nullptr;
        replan = "kept";
        if (again_reply && again_reply->contains("tool_calls") &&
            !(*again_reply)["tool_calls"].empty()) {
            response = std::move(again);
            reply = tc::reply_message(response);
            replan = "replanned";
        }
    }
    if (tc::needs_final_check(messages, *reply, checked_calls_)) {
        json again;
        json * again_reply = pass(tc::with_note(request, *reply, tc::kFinalNote), again)
            ? tc::reply_message(again) : nullptr;
        json fresh = again_reply ? tc::fresh_calls(messages, *again_reply) : json::array();
        final_check = "done";
        if (!fresh.empty()) {
            checked_calls_.add(fresh);
            (*again_reply)["tool_calls"] = std::move(fresh);
            response = std::move(again);
            final_check = "more_work";
        }
    }
    std::fprintf(stderr, "[tool-checks] %s replan=%s final_check=%s ms=%lld\n",
                 response.value("id", std::string()).c_str(), replan, final_check,
                 (long long) std::chrono::duration_cast<std::chrono::milliseconds>(
                     std::chrono::steady_clock::now() - started).count());

    if (keepalive) {
        keepalive->stop();
        const std::string events = tc::as_sse(response);
        send_all(fd, events.data(), events.size());
    } else {
        send_response(fd, 200, "application/json", response.dump() + "\n");
    }
    return true;
}

// ─── Worker thread ──────────────────────────────────────────────────────

// Non-streaming response serialization is API-specific but independent of
// prompt preparation and model execution.

namespace {

// Disk-cache staging lives above both PrefixCache pools.
constexpr int kDiskStagingSlot = PrefixCache::DISK_STAGING_SLOT;
static_assert(kDiskStagingSlot < ModelBackend::kMaxSlots);

}  // namespace

http_detail::PflashRestorablePrefix HttpServer::restorable_prefix_tokens(
        const std::vector<int32_t> & prompt,
        const DiskPrefixCachePolicy & disk_policy) {
    const int ram = ram_restorable_prefix_tokens(prompt);
    // The generation path looks the whole prompt up on disk only in Full
    // scope; its probe is index-only, so is this one.
    const bool disk_enabled = !disk_cache_.disabled() &&
        disk_policy.mode == DiskPrefixCacheMode::Full;
    int disk = 0;
    if (disk_enabled) {
        const auto probe = disk_cache_.longest_prefix(prompt);
        disk = (std::min)(probe.len, probe.cur_pos);
    }
    return http_detail::pflash_restorable_prefix(ram, disk_enabled, disk);
}

int HttpServer::ram_restorable_prefix_tokens(
        const std::vector<int32_t> & prompt) {
    if (prefix_cache_.disabled()) return 0;
    int limit = (int) prompt.size();
    while (limit > 0) {
        const auto [slot, length] =
            prefix_cache_.lookup_candidate(prompt, limit);
        if (slot < 0 || length <= 0) return 0;
        if (backend_.snapshot_used(slot)) {
            const int position = backend_.snapshot_cur_pos(slot);
            if (position > 0) return (std::min)(length, position);
        }
        // A key whose snapshot is gone: try the next shorter one; the
        // generation path invalidates it when it gets there.
        limit = length - 1;
    }
    return 0;
}

bool HttpServer::forward_upstream(
        ServerJob * job, const ParsedRequest & req,
        const PreparedPrompt & prepared) {
    if (req.images) return false;
#ifdef LUCE_HAS_CURL
    if (config_.pflash_upstream_base.empty()) return false;

    const std::string & upstream = config_.pflash_upstream_base;
    const std::string & upstream_key = config_.pflash_upstream_key;
    const std::string & upstream_model = config_.pflash_upstream_model.empty()
        ? req.model : config_.pflash_upstream_model;

    if (prepared.compressed) {
        std::string compressed_text = tokenizer_.decode(prepared.tokens);
        compressed_text += "\n<|im_start|>assistant\n";

        json body;
        body["model"] = upstream_model;
        body["prompt"] = compressed_text;
        body["stream"] = req.stream;
        if (req.raw_body.contains("max_tokens")) {
            body["max_tokens"] = req.raw_body["max_tokens"];
        } else {
            body["max_tokens"] = req.max_output;
        }
        for (const char * key : {
                 "temperature", "top_p", "top_k", "min_p",
                 "frequency_penalty", "presence_penalty", "stop", "seed"}) {
            if (req.raw_body.contains(key)) body[key] = req.raw_body[key];
        }

        std::fprintf(stderr,
            "[pflash-proxy] compressed forward → %s/completions  "
            "prompt=%zu tokens  model=%s\n",
            upstream.c_str(), prepared.tokens.size(), upstream_model.c_str());
        curl_forward(
            upstream + "/completions", upstream_key, body,
            req.stream, /*rewrite_to_chat=*/true,
            req.response_id, upstream_model,
            [this, job](const void * data, size_t size) {
                return send_job_bytes(job, data, size);
            },
            [this, job]() { stop_job_stream(job); },
            [job]() {
                return job->client_disconnected.load(std::memory_order_acquire);
            });
    } else {
        json body = req.raw_body;
        body["model"] = upstream_model;

        std::fprintf(stderr,
            "[pflash-proxy] passthrough → %s/chat/completions  model=%s\n",
            upstream.c_str(), upstream_model.c_str());
        curl_forward(
            upstream + "/chat/completions", upstream_key, body,
            req.stream, /*rewrite_to_chat=*/false,
            req.response_id, upstream_model,
            [this, job](const void * data, size_t size) {
                return send_job_bytes(job, data, size);
            },
            [this, job]() { stop_job_stream(job); },
            [job]() {
                return job->client_disconnected.load(std::memory_order_acquire);
            });
    }
    return true;
#else
    (void) job;
    (void) req;
    (void) prepared;
    return false;
#endif
}

std::vector<int> HttpServer::request_restore_points(const std::vector<int32_t> & prompt,
                                                    std::initializer_list<int> cuts) const {
    return prefix_restore_points(prompt, prefix_cache_.chat_markers(), cuts,
        /*drop_last_boundary=*/!backend_.prefill_cuts_at_restore_points(),
        backend_.restore_point_spacing());
}

// Cache lookup and snapshot preparation form one lifecycle; confirmation is
// deferred until generation proves that the snapshot contains useful output.
HttpServer::GenerationCacheState HttpServer::prepare_generation_cache(
        const ParsedRequest & req, PreparedPrompt & prepared,
        GenerateRequest & generate_request) {
    request_session_slots_.clear();
    if (req.images) return {};
    auto & effective_prompt = prepared.tokens;
    // Tool-heavy requests prefer the reusable system/tool boundary under eviction.
    const bool prefer_inline_snap = !req.tools.empty();
    const bool prefer_tools_boundary =
        ppp_prefers_tools_boundary(config_.ppp_enabled, prefer_inline_snap);
    int forced_cut = req.pin_end_token;
    if (forced_cut <= 0) forced_cut = prepared.snapshot_cut;

    // PPP runs *before* lookup. Default (rearrange=0): annotate a sticky
    // pin_end only — never mutate tokens. Token-level DiffPin rewrite
    // (prefix|suffix|middle float) is opt-in via LUCE_PPP_REARRANGE=1;
    // unconstrained middle peels can scramble tool-schema JSON and yield
    // empty post-tool completions.
    bool ppp_rewrote = false;
    if (config_.ppp_enabled && prefer_tools_boundary) {
        const auto boundaries = find_all_boundaries(
            effective_prompt, prefix_cache_.chat_markers());
        if (config_.ppp_rearrange) {
            auto rewrite = PinFriendlyPrompt::diff_make_pin_friendly(
                effective_prompt, boundaries, recent_tool_prefixes_,
                prefix_cache_.chat_markers(),
                config_.ppp_lcp_window, config_.ppp_min_pin_tokens,
                config_.ppp_max_ephemeral_tokens);
            if (rewrite.rewritten) {
                effective_prompt = std::move(rewrite.tokens);
                generate_request.prompt = effective_prompt;
                ppp_rewrote = true;
                // Full-cache hits/keys from unrearranged tokens are stale.
                prepared.full_cache_hit_slot = -1;
                prepared.full_cache_hit_len = 0;
                prepared.full_cache_served_tokens = -1;
                std::fprintf(stderr,
                    "[ppp] diff-rewrite prefix=%d suffix=%d middle=%d "
                    "pin_end=%d prompt=%zu\n",
                    rewrite.prefix_len, rewrite.suffix_len, rewrite.middle_len,
                    rewrite.pin_end, effective_prompt.size());
            }
            if (forced_cut <= 0) forced_cut = rewrite.pin_end;
            if (forced_cut > 0 && !rewrite.rewritten) {
                std::fprintf(stderr,
                    "[ppp] pin_end=%d (no rewrite; prompt=%zu)\n",
                    forced_cut, effective_prompt.size());
            }
        } else if (forced_cut <= 0) {
            forced_cut = PinFriendlyPrompt::annotate_pin_end(
                effective_prompt, boundaries, recent_tool_prefixes_,
                config_.ppp_lcp_window, config_.ppp_min_pin_tokens);
            if (forced_cut > 0) {
                std::fprintf(stderr,
                    "[ppp] pin_end=%d (pin-only; prompt=%zu)\n",
                    forced_cut, effective_prompt.size());
            }
        }
        const auto & remember_ids = ppp_tool_prefix_source(
            prepared.compressed, req.prompt_tokens, effective_prompt);
        const auto remember_bounds = find_all_boundaries(
            remember_ids, prefix_cache_.chat_markers());
        const int remember_n = !remember_bounds.empty()
            ? remember_bounds.front()
            : (int)remember_ids.size();
        PinFriendlyPrompt::remember_tool_prefix(
            recent_tool_prefixes_, remember_ids, remember_n,
            config_.ppp_lcp_window);
    }

    GenerationCacheState cache;
    cache.cache_slot = prepared.full_cache_hit_slot;
    cache.prefix_len = prepared.full_cache_hit_len;
    cache.using_restore = cache.cache_slot >= 0;
    cache.disk_policy = req.disk_cache_policy;
    cache.full_snap_key_effective = ppp_rewrote;

    // Exact full-prompt snapshots. After a DiffPin rewrite, key by the
    // tokens we actually serve (effective_prompt), not the client wire form.
    if (!cache.using_restore) {
        const auto & full_key =
            ppp_rewrote ? effective_prompt : req.prompt_tokens;
        auto [full_slot, full_len] = prefix_cache_.lookup_full(full_key);
        if (full_slot >= 0) {
            cache.cache_slot = full_slot;
            cache.prefix_len = full_len;
            cache.using_restore = true;
            if (prepared.compressed) {
                effective_prompt.assign((size_t) full_len, 0);
                generate_request.prompt = effective_prompt;
            }
        }
    }
    // An entry whose backend snapshot is gone is dropped and the next
    // deepest one tried, instead of prefilling the whole prompt.
    while (!cache.using_restore) {
        const auto [inline_slot, inline_len] = prefix_cache_.lookup_candidate(
            effective_prompt, (int) effective_prompt.size());
        if (inline_slot < 0) break;
        if (!backend_.snapshot_used(inline_slot)) {
            forget_inline_slot_metadata(inline_slot);
            prefix_cache_.invalidate_inline_snap(inline_slot);
            continue;
        }
        prefix_cache_.record_inline_hit(
            inline_slot, inline_len, effective_prompt.size());
        cache.cache_slot = inline_slot;
        cache.prefix_len = inline_len;
        cache.using_restore = true;
    }

    if (backend_.live_session_cache_only()) {
        // Retain the validated matching prefix, but allocate no independent KV
        // checkpoints during prefill. Completion will replace the single alias.
        generate_request.restore_points.clear();
        return cache;
    }

    // FlowKV may rewrite aged messages, so only its stable system prefix is
    // safe for scoped disk reuse. Whole-prompt PFlash requires Full scope.
    int system_end = 0;
    if (http_detail::should_clamp_flowkv_disk_cache(
            prepared.flowkv, req.disk_cache_policy)) {
        const auto boundaries = find_all_boundaries(
            effective_prompt, prefix_cache_.chat_markers());
        system_end = boundaries.empty() ? 0 : boundaries[0];
        if (system_end >= config_.disk_cache_min_tokens) {
            cache.disk_policy.mode = DiskPrefixCacheMode::Fixed;
            cache.disk_policy.fixed_tokens = system_end;
            std::fprintf(stderr,
                "[flowkv] disk-clamp: boundary clamped to system_end=%d\n",
                system_end);
        } else {
            cache.disk_policy.mode = DiskPrefixCacheMode::Off;
            std::fprintf(stderr,
                "[flowkv] disk-clamp: system_end=%d < min=%d — disk off\n",
                system_end, config_.disk_cache_min_tokens);
        }
    } else if (prepared.compressed && !prepared.flowkv &&
               cache.disk_policy.mode != DiskPrefixCacheMode::Full) {
        cache.disk_policy.mode = DiskPrefixCacheMode::Off;
    }

    std::vector<int> safe_boundaries;
    if (cache.disk_policy.mode == DiskPrefixCacheMode::Auto) {
        safe_boundaries = find_all_boundaries(
            effective_prompt, prefix_cache_.chat_markers());
    }

    int selected_boundary = 0;
    if (cache.disk_policy.mode == DiskPrefixCacheMode::Fixed) {
        selected_boundary = disk_prefix_cache_fixed_boundary(
            cache.disk_policy, (int) effective_prompt.size(),
            config_.disk_cache_min_tokens);
    } else if (cache.disk_policy.mode == DiskPrefixCacheMode::Auto) {
        selected_boundary = disk_prefix_cache_auto_boundary(
            effective_prompt, recent_disk_prompts_,
            cache.disk_policy.auto_window, safe_boundaries,
            config_.disk_cache_min_tokens);
        std::fprintf(stderr,
            "[disk-cache] auto scope: window=%d recent=%zu safe=%zu selected=%d\n",
            cache.disk_policy.auto_window,
            std::min(recent_disk_prompts_.size(),
                     (size_t) cache.disk_policy.auto_window),
            safe_boundaries.size(), selected_boundary);
    }

    std::vector<int> lookup_lengths;
    DiskPrefixCache::PrefixProbe disk_probe;
    if (cache.disk_policy.mode == DiskPrefixCacheMode::Full &&
        !effective_prompt.empty()) {
        // Probes are index lookups; only a hit reads a file. A restart then
        // recovers any inline snapshot the previous process persisted, not
        // just exact prompts and the short cold prefix.
        lookup_lengths = disk_prefix_cache_full_lookup_lengths(
            (int) effective_prompt.size(),
            find_all_boundaries(effective_prompt, prefix_cache_.chat_markers()),
            config_.disk_cache_min_tokens);
        // Session states (agent turns with their generated text) are keyed
        // past the prompt's chat boundaries; the index knows their lengths.
        const auto probe = disk_cache_.longest_prefix(effective_prompt);
        disk_probe = probe;
        if (probe.len > 0 &&
            std::find(lookup_lengths.begin(), lookup_lengths.end(), probe.len) ==
                lookup_lengths.end()) {
            lookup_lengths.insert(lookup_lengths.begin(), probe.len);
            std::sort(lookup_lengths.begin(), lookup_lengths.end(),
                      std::greater<int>());
        }
    } else if (selected_boundary > 0) {
        lookup_lengths.push_back(selected_boundary);
    } else if (cache.disk_policy.mode == DiskPrefixCacheMode::Auto) {
        for (auto it = safe_boundaries.rbegin();
             it != safe_boundaries.rend(); ++it) {
            if (*it >= config_.disk_cache_min_tokens &&
                *it <= (int) effective_prompt.size()) {
                lookup_lengths.push_back(*it);
            }
        }
    }

    // A RAM hit does not end the search: a session whose deep snapshot was
    // evicted to disk often still matches a shallow resident entry (the
    // shared system/tools head). The deeper disk state wins; the index
    // answers without a read, and a failed read keeps the RAM hit.
    bool disk_lookup = !cache.using_restore;
    const int ram_prefix_len = cache.using_restore ? cache.prefix_len : 0;
    if (cache.using_restore && !disk_cache_.disabled() &&
        (!prepared.compressed || prepared.unified_view) && disk_probe.len > 0 &&
        disk_probe.cur_pos > cache.prefix_len &&
        disk_probe.len < (int) effective_prompt.size()) {
        lookup_lengths.assign(1, disk_probe.len);
        disk_lookup = true;
    }
    if (disk_lookup && !disk_cache_.disabled()) {
        for (int lookup_length : lookup_lengths) {
            std::vector<int32_t> prefix_tokens(
                effective_prompt.begin(),
                effective_prompt.begin() + lookup_length);
            if (!disk_cache_.lookup(prefix_tokens, kDiskStagingSlot)) continue;

            const int hit_pos = backend_.snapshot_cur_pos(kDiskStagingSlot);
            if (hit_pos <= 0 || hit_pos > (int) effective_prompt.size()) {
                std::fprintf(stderr,
                    "[disk-cache] ignoring invalid hit pos=%d prompt=%zu\n",
                    hit_pos, effective_prompt.size());
                backend_.snapshot_free(kDiskStagingSlot);
                continue;
            }
            cache.cache_slot = kDiskStagingSlot;
            cache.prefix_len = hit_pos;
            cache.using_restore = true;
            cache.disk_hit = true;
            std::fprintf(stderr,
                "[disk-cache] hit policy=%s len=%d slot=%d pos=%d (RAM had %d)\n",
                disk_prefix_cache_policy_name(cache.disk_policy).c_str(),
                lookup_length, kDiskStagingSlot, cache.prefix_len,
                ram_prefix_len);
            break;
        }
    }

    // Scoped entries must prefill exactly to their hashed boundary before
    // the staging snapshot can be used for the remaining prompt.
    if (!cache.using_restore && !disk_cache_.disabled() &&
        selected_boundary > 0) {
        std::fprintf(stderr,
            "[disk-cache] scoped prefix: policy=%s boundary=%d\n",
            disk_prefix_cache_policy_name(cache.disk_policy).c_str(),
            selected_boundary);
        GenerateRequest scoped_request;
        scoped_request.prompt = std::vector<int32_t>(
            effective_prompt.begin(),
            effective_prompt.begin() + selected_boundary);
        scoped_request.n_gen = 0;
        scoped_request.snap_slot = kDiskStagingSlot;
        scoped_request.snap_pos = selected_boundary;
        scoped_request.restore_points = prefix_restore_points(
            scoped_request.prompt, prefix_cache_.chat_markers(), {forced_cut},
            false, backend_.restore_point_spacing());
        DaemonIO scoped_io;
        scoped_io.stream_fd = -1;
        const auto scoped_result =
            backend_.generate(scoped_request, scoped_io);
        if (scoped_result.ok() &&
            backend_.snapshot_used(kDiskStagingSlot)) {
            disk_cache_.learn_layout(kDiskStagingSlot);
            const bool saved =
                disk_cache_.save(kDiskStagingSlot, scoped_request.prompt);
            cache.cache_slot = kDiskStagingSlot;
            cache.prefix_len = selected_boundary;
            cache.using_restore = true;
            cache.disk_hit = true;
            std::fprintf(stderr,
                "[disk-cache] scoped prefix %s, restoring from %d\n",
                saved ? "saved" : "staged", selected_boundary);
        } else {
            backend_.snapshot_free(kDiskStagingSlot);
        }
    }

    // Edited or summarized histories can be shorter than the stored KV.
    // Such snapshots cannot be diff-prefilled safely.
    // The logical entry length (what the PrefixCache believes is cached, e.g.
    // the tools-head pin at 3620) can exceed the chunk-aligned KV position the
    // backend actually restored (e.g. 3584). Deepen decisions must compare
    // against the logical length; otherwise that chunk gap keeps
    // `forced_cut > restored` true on every tool-heavy turn, the pin branch
    // keeps targeting the already-cached head, and the cache never deepens
    // past the head pin (full conversation re-prefilled each turn).
    const int pre_overwrite_prefix_len = cache.prefix_len;
    int logical_prefix_len =
        cache.using_restore ? pre_overwrite_prefix_len : 0;
    if (cache.using_restore) {
        const int snapshot_length =
            backend_.snapshot_cur_pos(cache.cache_slot);
        if (snapshot_length <= 0 ||
            snapshot_length > (int) effective_prompt.size()) {
            std::fprintf(stderr,
                "[pc] slot=%d invalid snapshot pos=%d prompt=%zu — treating as miss\n",
                cache.cache_slot, snapshot_length, effective_prompt.size());
            if (cache.disk_hit) {
                backend_.snapshot_free(kDiskStagingSlot);
            } else {
                // A memory-cache key whose backend snapshot disappeared
                // must not remain discoverable on every later request.
                // Inline and full caches use disjoint slot ranges, so
                // invalidating both ownership tables is unambiguous.
                forget_inline_slot_metadata(cache.cache_slot);
                backend_.snapshot_free(cache.cache_slot);
                prefix_cache_.invalidate_inline_snap(cache.cache_slot);
                prefix_cache_.abort_full_snap(cache.cache_slot);
            }
            cache.cache_slot = -1;
            cache.prefix_len = 0;
            cache.using_restore = false;
            cache.disk_hit = false;
        } else {
            // PrefixCache keys use safe chat boundaries. Qwen may save at an
            // earlier chunk-aligned position to keep prefill numerically
            // identical, so backend state is the authoritative amount of
            // work actually reused.
            cache.prefix_len = snapshot_length;
        }
    }

    // A compressed prompt is not raw history: never persist a prefix of it.
    // With RAM prefix slots the inline snapshot holds the head and reaches
    // disk when it is evicted, so this extra prefill-and-write is only the
    // fallback without them.
    if (!cache.using_restore && !disk_cache_.disabled() &&
        prefix_cache_.disabled() && !prepared.compressed &&
        cache.disk_policy.mode == DiskPrefixCacheMode::Full) {
        const auto boundaries = find_all_boundaries(
            effective_prompt, prefix_cache_.chat_markers());
        const int cold_boundary =
            disk_cache_.cold_prefix_boundary(effective_prompt, boundaries);
        if (cold_boundary > 0) {
            std::fprintf(stderr,
                "[disk-cache] cold prefix: prefilling to boundary=%d\n",
                cold_boundary);
            GenerateRequest cold_request;
            cold_request.prompt = std::vector<int32_t>(
                effective_prompt.begin(),
                effective_prompt.begin() + cold_boundary);
            cold_request.n_gen = 0;
            cold_request.snap_slot = kDiskStagingSlot;
            cold_request.snap_pos = cold_boundary;
            cold_request.restore_points = prefix_restore_points(
                cold_request.prompt, prefix_cache_.chat_markers(), {forced_cut},
                false, backend_.restore_point_spacing());
            DaemonIO cold_io;
            cold_io.stream_fd = -1;
            const auto cold_result = backend_.generate(cold_request, cold_io);
            if (cold_result.ok() &&
                backend_.snapshot_used(kDiskStagingSlot)) {
                disk_cache_.learn_layout(kDiskStagingSlot);
                const std::vector<int32_t> prefix_tokens(
                    effective_prompt.begin(),
                    effective_prompt.begin() + cold_boundary);
                disk_cache_.save(kDiskStagingSlot, prefix_tokens);
                cache.cache_slot = kDiskStagingSlot;
                cache.prefix_len = cold_boundary;
                cache.using_restore = true;
                cache.disk_hit = true;
                // This restore was created after the pre-overwrite capture.
                logical_prefix_len = cold_boundary;
                std::fprintf(stderr,
                    "[disk-cache] cold prefix saved, restoring from %d\n",
                    cold_boundary);
            } else {
                backend_.snapshot_free(kDiskStagingSlot);
            }
        }
    }

    // A generation can save only one snapshot during prefill. Tool-heavy
    // requests prefer the reusable system/tool boundary; otherwise an
    // enabled exact full-prompt cache retains its existing priority.
    auto prepare_inline = [&]() {
        // Never let the new snapshot land in the slot this request restores
        // from: the guard below would cancel it, pinning the restore point at
        // the deepest slot on linearly-growing conversations.
        const int restore_source_slot =
            cache.using_restore ? cache.cache_slot : -1;
        // Prefill resumes at the backend's restored position, and a save
        // lands at least one snapshot step past it.
        const int reachable_from =
            (cache.using_restore ? cache.prefix_len : 0) +
            backend_.snapshot_granularity();
        cache.snap_reservation = prefix_cache_.reserve_inline_snap(
            effective_prompt,
            cache.using_restore ? logical_prefix_len : 0,
            prefer_tools_boundary,
            forced_cut,
            restore_source_slot,
            [this](int target_cut) {
                return backend_.snapshot_bytes_estimate(target_cut);
            },
            reachable_from, backend_.restore_point_spacing());
        cache.snap_slot = cache.snap_reservation.slot();
        cache.snap_cut = cache.snap_reservation.target_cut();
    };
    auto prepare_full = [&]() {
        const auto & full_key = cache.full_snap_key_effective
            ? effective_prompt : req.prompt_tokens;
        cache.full_snap_slot = prefix_cache_.prepare_full_snap(full_key);
        if (cache.full_snap_slot >= 0) {
            cache.full_snap_pos = (int) effective_prompt.size();
            generate_request.snap_slot = cache.full_snap_slot;
            generate_request.snap_pos = cache.full_snap_pos;
            cache.full_snap_prepared = true;
        }
    };

    // An agent turn that continues its generated-turn checkpoint is itself
    // continued the same way by the next request, so its own snapshot only
    // backs an interrupted or edited turn. Take one when the deepest other
    // checkpoint lies kAgentFallbackStride tokens behind; each copy costs
    // the whole prefix.
    bool skip_inline = false;
    if (cache.using_restore && !cache.disk_hit && req.ends_with_tool_result &&
        agent_turn_cache_slots_.count(cache.cache_slot)) {
        constexpr int kAgentFallbackStride = 2048;
        const auto boundaries = find_all_boundaries(
            effective_prompt, prefix_cache_.chat_markers());
        const int cut = boundaries.empty() ? 0 : boundaries.back();
        const int fallback = prefix_cache_.lookup_candidate(
            effective_prompt, logical_prefix_len - 1).second;
        skip_inline = cut - fallback < kAgentFallbackStride;
    }
    if (!skip_inline && (prefer_inline_snap || cache.using_restore)) {
        prepare_inline();
    }
    if (!cache.using_restore && cache.snap_slot < 0) {
        prepare_full();
    }

    // Full cache may be disabled or already contain this exact key. Fall
    // back to an inline snapshot when no target has been selected yet.
    if (!skip_inline && !cache.full_snap_prepared && cache.snap_slot < 0) {
        prepare_inline();
    }

    // Never destroy the snapshot needed by this request's restore. With a
    // one-slot cache there may be no independent destination for a deeper
    // checkpoint; preserving the current hit is better than invalidating
    // it before restore starts.
    if (cache.using_restore && cache.snap_slot == cache.cache_slot) {
        cache.snap_reservation.cancel();
        cache.snap_slot = -1;
        cache.snap_cut = 0;
    }
    cache.snap_prepared = cache.snap_slot >= 0;
    if (cache.snap_prepared) {
        evict_inline_slot(cache.snap_slot);
        backend_.snapshot_free(cache.snap_slot);
        generate_request.snap_slot = cache.snap_slot;
        generate_request.snap_pos = cache.snap_cut;
    }
    if (cache.full_snap_prepared) {
        backend_.snapshot_free(cache.full_snap_slot);
    }

    if (cache.using_restore && disk_cache_digest_enabled()) {
        backend_.snapshot_flush_deferred();
        int n_tensors = 0;
        uint64_t n_bytes = 0;
        const uint64_t digest = snapshot_state_digest(
            backend_.snapshot_ref(cache.cache_slot), &n_tensors, &n_bytes);
        std::fprintf(stderr,
            "[disk-cache] digest %s source=%s pos=%d tensors=%d bytes=%llu "
            "xxh64=%016llx\n",
            req.response_id.c_str(), cache.disk_hit ? "ssd" : "ram",
            cache.prefix_len, n_tensors, (unsigned long long)n_bytes,
            (unsigned long long)digest);
    }
    std::fprintf(stderr,
        "[server] chat CACHE %s restore=%s slot=%d prefix_len=%d "
        "effective_prompt=%zu pflash=%s disk_policy=%s disk_hit=%s "
        "snap_slot=%d snap_pos=%d full_snap_slot=%d full_snap_pos=%d\n",
        req.response_id.c_str(),
        cache.using_restore ? "true" : "false",
        cache.cache_slot, cache.prefix_len, effective_prompt.size(),
        prepared.compressed ? "true" : "false",
        disk_prefix_cache_policy_name(cache.disk_policy).c_str(),
        cache.disk_hit ? "true" : "false",
        cache.snap_slot, cache.snap_cut,
        cache.full_snap_slot, cache.full_snap_pos);

    if (!prefix_cache_.disabled() || !disk_cache_.disabled()) {
        generate_request.restore_points = request_restore_points(
            effective_prompt,
            {forced_cut, selected_boundary,
             cache.snap_prepared ? cache.snap_cut : 0});
    }

    status_.set_flags(
        cache.using_restore, prepared.compressed,
        !config_.draft_path.empty());
    broadcast_status();
    return cache;
}

void HttpServer::finalize_generation_cache(
        const ParsedRequest & req, const PreparedPrompt & prepared,
        GenerationCacheState & cache, const GenerateResult & result,
        int completion_tokens, bool visible_output_seen,
        bool client_disconnected) {
    if (req.images) return;
    const auto & effective_prompt = prepared.tokens;
    const bool generation_produced_output = result.ok() &&
        completion_tokens > 0 && visible_output_seen && !client_disconnected;

    // A deferred restore can be consumed, or a deeper snapshot can replace
    // its source under memory pressure. Neither entry may stay discoverable.
    if (cache.using_restore && !cache.disk_hit &&
        !backend_.snapshot_used(cache.cache_slot)) {
        forget_inline_slot_metadata(cache.cache_slot);
        prefix_cache_.invalidate_inline_snap(cache.cache_slot);
    }

    if (cache.full_snap_prepared) {
        if (generation_produced_output &&
            backend_.snapshot_used(cache.full_snap_slot)) {
            const int saved_position =
                backend_.snapshot_cur_pos(cache.full_snap_slot);
            if (saved_position > 0 &&
                saved_position <= cache.full_snap_pos) {
                const auto & full_key = cache.full_snap_key_effective
                    ? effective_prompt : req.prompt_tokens;
                prefix_cache_.confirm_full_snap(
                    cache.full_snap_slot, full_key, saved_position);
            } else {
                backend_.snapshot_free(cache.full_snap_slot);
                prefix_cache_.abort_full_snap(cache.full_snap_slot);
            }
        } else {
            backend_.snapshot_free(cache.full_snap_slot);
            prefix_cache_.abort_full_snap(cache.full_snap_slot);
        }
    }

    if (cache.snap_prepared) {
        if (generation_produced_output &&
            backend_.snapshot_used(cache.snap_slot)) {
            const int saved_position =
                backend_.snapshot_cur_pos(cache.snap_slot);
            if (saved_position > 0 && saved_position <= cache.snap_cut) {
                std::fprintf(stderr,
                    "[pc] inline snapshot requested=%d saved=%d slot=%d\n",
                    cache.snap_cut, saved_position, cache.snap_slot);
                // Key the entry at the requested cut even when Qwen saved at
                // an earlier chunk boundary. Matching the longer prefix still
                // guarantees the saved rows, the restore resumes at the
                // backend's own position, and the next request's deepen
                // decision sees the requested cut as covered. Keying at the
                // saved position re-targets the same cut on every request
                // and the restore point never moves past it.
                evict_extra_victims(cache.snap_reservation);
                cache.snap_reservation.commit(
                    effective_prompt,
                    backend_.snapshot_bytes_estimate(saved_position));
                trim_snapshots_after_commit(cache.snap_slot);
                // The disk key is exact: it must not claim rows the snapshot
                // lacks. A compressed prompt gets no key, except one served
                // from a unified view: that view is kept on disk too, so the
                // conversation's next request serves the same tokens again.
                // The write happens only if this snapshot is evicted from RAM
                // (evict_inline_slot) or at shutdown.
                if ((!prepared.compressed || prepared.unified_view) &&
                    cache.disk_policy.mode == DiskPrefixCacheMode::Full) {
                    slot_tokens_[cache.snap_slot] = std::vector<int32_t>(
                        effective_prompt.begin(),
                        effective_prompt.begin() + saved_position);
                    note_session_slot(cache.snap_slot);
                }
            } else {
                backend_.snapshot_free(cache.snap_slot);
                cache.snap_reservation.abort();
            }
        } else {
            backend_.snapshot_free(cache.snap_slot);
            cache.snap_reservation.abort();
        }
    }

    if (cache.disk_hit) backend_.snapshot_free(kDiskStagingSlot);

    // Long conversations get a continued checkpoint after crossing the
    // configured interval so a future turn can restore prompt plus output.
    // With RAM prefix slots a session's state is written when it is evicted
    // from RAM instead; this checkpoint is the fallback without them.
    if (!disk_cache_.disabled() && prefix_cache_.disabled() &&
        !prepared.compressed &&
        cache.disk_policy.mode == DiskPrefixCacheMode::Full && result.ok() &&
        generation_produced_output) {
        const int final_position =
            (int) effective_prompt.size() + (int) result.tokens.size();
        if (final_position >= disk_cache_.continued_interval()) {
            std::vector<int32_t> all_tokens(effective_prompt);
            all_tokens.insert(
                all_tokens.end(), result.tokens.begin(), result.tokens.end());
            if (backend_.snapshot_save(kDiskStagingSlot)) {
                disk_cache_.learn_layout(kDiskStagingSlot);
                disk_cache_.maybe_store_continued(
                    kDiskStagingSlot, all_tokens, final_position);
                backend_.snapshot_free(kDiskStagingSlot);
            }
        }
    }

    if (disk_cache_.disabled() || !result.ok()) return;

    if (!prepared.compressed) {
        recent_disk_prompts_.insert(
            recent_disk_prompts_.begin(), effective_prompt);
    } else if (prepared.flowkv) {
        // FlowKV history is rewritten; retain the verbatim prompt for future
        // Auto-boundary comparisons.
        recent_disk_prompts_.insert(
            recent_disk_prompts_.begin(), req.prompt_tokens);
    }
    static constexpr size_t kMaxRecentDiskPrompts = 256;
    if (recent_disk_prompts_.size() > kMaxRecentDiskPrompts) {
        recent_disk_prompts_.resize(kMaxRecentDiskPrompts);
    }
}

void HttpServer::forget_inline_slot_metadata(int slot) {
    if (slot < 0) return;
    agent_turn_cache_slots_.erase(slot);
    slot_tokens_.erase(slot);
    slot_aux_.erase(slot);
    slot_profiles_.erase(slot);
}

bool HttpServer::persist_evicted_slot(int slot, bool persist, const char * reason) {
    if (slot < 0 || !persist || disk_cache_.disabled()) return false;
    const auto key = slot_tokens_.find(slot);
    // No key: a compressed view, a non-`full` disk scope, or no snapshot.
    if (key == slot_tokens_.end() || !backend_.snapshot_used(slot)) return false;
    const auto aux = slot_aux_.find(slot);
    const auto profile_at = slot_profiles_.find(slot);
    const auto profile = profile_at == slot_profiles_.end()
        ? ServingProfile::full : profile_at->second;
    OwnedSnapshot snap = backend_.snapshot_detach(slot);
    if (snap.empty()) return false;
    const int pos = snap.cur_pos();
    const bool queued = disk_cache_.save_async(
        std::move(snap), key->second,
        aux == slot_aux_.end() ? std::string() : aux->second, profile);
    std::fprintf(stderr,
        "[disk-cache] %s slot=%d tokens=%zu pos=%d -> %s\n",
        reason, slot, key->second.size(), pos,
        queued ? "write queued" : "not written");
    return queued;
}

void HttpServer::evict_inline_slot(int slot) {
    if (slot >= 0) {
        persist_evicted_slot(slot, prefix_cache_.persist_on_evict(slot), "ram eviction");
    }
    forget_inline_slot_metadata(slot);
}

void HttpServer::evict_extra_victims(
        const PrefixCache::InlineReservation & reservation) {
    for (const int slot : reservation.extra_victim_slots()) {
        evict_inline_slot(slot);
        backend_.snapshot_free(slot);
    }
}

void HttpServer::note_session_slot(int slot) {
    if (slot >= 0) request_session_slots_.push_back(slot);
}

std::string HttpServer::session_replay_blob(const ParsedRequest & req,
                                           const SseEmitter * emitter) {
    json entries = json::array();
    if (tool_memory_.disabled()) return std::string();
    const auto messages =
        normalize_chat_messages(req.messages, req.format, tool_memory_, true);
    for (const auto & m : messages) {
        if (!m.tool_calls_replayed || m.content.empty()) continue;
        json ids = json::array();
        for (const auto & call : m.tool_calls) ids.push_back(call.id);
        entries.push_back({{"ids", ids}, {"raw", m.content}});
    }
    // This response's own calls, remembered by remember_agent_turn().
    std::vector<std::string> ids;
    if (emitter) {
        for (const auto & call : emitter->tool_calls()) ids.push_back(call.id);
    }
    if (!ids.empty()) {
        const std::string raw = tool_memory_.lookup(ids);
        if (!raw.empty()) entries.push_back({{"ids", ids}, {"raw", raw}});
    }
    if (entries.empty()) return std::string();
    return json{{"tool_memory", entries}}.dump();
}

void HttpServer::restore_replay_blobs() {
    size_t restored = 0;
    disk_cache_.for_each_aux([&](const std::string & blob) {
        const json doc = json::parse(blob, nullptr, /*allow_exceptions=*/false);
        if (!doc.is_object() || !doc.contains("tool_memory") ||
            !doc["tool_memory"].is_array()) {
            return;
        }
        for (const auto & entry : doc["tool_memory"]) {
            if (!entry.is_object() || !entry.contains("ids") ||
                !entry["ids"].is_array() || !entry.contains("raw") ||
                !entry["raw"].is_string()) {
                continue;
            }
            std::vector<std::string> ids;
            for (const auto & id : entry["ids"]) {
                if (id.is_string()) ids.push_back(id.get<std::string>());
            }
            tool_memory_.remember(ids, entry["raw"].get<std::string>());
            ++restored;
        }
    });
    if (restored > 0) {
        std::fprintf(stderr,
            "[disk-cache] restored %zu tool-call replay entries\n", restored);
    }
}

void HttpServer::record_session_aux(const ParsedRequest & req,
                                    const SseEmitter & emitter) {
    std::vector<int> slots;
    slots.swap(request_session_slots_);
    if (disk_cache_.disabled()) return;
    std::string blob;
    bool computed = false;
    for (const int slot : slots) {
        if (!slot_tokens_.count(slot)) continue;
        if (!computed) {
            blob = session_replay_blob(req, &emitter);
            computed = true;
        }
        slot_aux_[slot] = blob;
    }
}

void HttpServer::flush_sessions_to_disk(const char * reason) {
    if (disk_cache_.disabled()) return;
    const auto t0 = std::chrono::steady_clock::now();
    const double limit = config_.disk_cache_shutdown_flush_s;
    const auto elapsed = [&] {
        return std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
    };
    // The views of shortened conversations first: they are small, and a shortened conversation's KV state is only
    // reused through its view.
    if (pflash_unified_disk_views_.enabled()) {
        size_t views = 0;
        for (const auto & view : pflash_unified_views_.all()) views += pflash_unified_disk_views_.save(view) ? 1 : 0;
        std::fprintf(stderr, "[pflash-unified] %s flush: %zu views written\n", reason, views);
    }
    size_t queued = 0, backups = 0, skipped = 0;
    const auto before = disk_cache_.stats();
    // Graceful shutdown evicts everything: each conversation's newest
    // snapshot and the heads, most recently used first, so the time limit
    // drops the least valuable ones. Enqueue never waits for the writer;
    // snapshots beyond the bounded pending-byte quota are skipped.
    for (const auto & entry : prefix_cache_.entries_for_shutdown()) {
        if (!entry.persist) {
            ++backups;
            continue;
        }
        if (limit >= 0 && elapsed() >= limit) {
            ++skipped;
            continue;
        }
        if (persist_evicted_slot(entry.slot, true, reason)) ++queued;
        forget_inline_slot_metadata(entry.slot);
    }
    const auto drained = disk_cache_.drain(
        limit < 0 ? -1.0 : (std::max)(0.0, limit - elapsed()));
    std::fprintf(stderr,
        "[disk-cache] %s flush: %zu snapshots queued (%zu edit backups not "
        "written), %llu files %.1f MB written in %.2fs (limit %.0fs; %llu "
        "writes and %zu snapshots dropped by it)\n",
        reason, queued, backups,
        (unsigned long long)(disk_cache_.stats().writes - before.writes),
        (double)(disk_cache_.stats().write_bytes - before.write_bytes) / (1024.0 * 1024.0),
        elapsed(), limit,
        (unsigned long long)drained.cancelled, skipped);
}

void HttpServer::trim_snapshots_after_commit(int slot) {
    const auto release = [this](const std::vector<int> & slots) {
        for (const int released : slots) {
            forget_inline_slot_metadata(released);
            backend_.snapshot_free(released);
        }
    };
    release(prefix_cache_.prune_superseded_ancestors(slot));
    std::vector<bool> persist;
    const auto evicted = prefix_cache_.enforce_resident_budget(slot, &persist);
    for (size_t i = 0; i < evicted.size(); ++i) {
        persist_evicted_slot(evicted[i], persist[i], "ram eviction");
        forget_inline_slot_metadata(evicted[i]);
        backend_.snapshot_free(evicted[i]);
    }
}

void HttpServer::publish_memory_report() {
    // Only the execution owner may inspect backend snapshots. HTTP readers
    // request a refresh and consume the last published immutable report.
    const auto now = std::chrono::steady_clock::now();
    if (!memory_report_requested_.load(std::memory_order_relaxed) ||
        now - last_memory_report_at_ < std::chrono::seconds(1)) return;
    const ModelBackend::MemoryReport report = backend_.memory_report();
    json cache = nullptr;
    if (report.available) {
        cache = {
            {"location", report.cache.host ? "host" : "device"},
            {"capacity_tokens", report.cache.capacity_tokens},
            {"live_tokens", report.cache.live_tokens >= 0
                ? json(report.cache.live_tokens) : json(nullptr)},
            {"kv_bytes", report.cache.kv_bytes},
            {"recurrent_bytes", report.cache.recurrent_bytes},
            {"draft_feature_bytes", report.cache.draft_feature_bytes},
            {"other_bytes", report.cache.other_bytes},
            {"host_state_bytes", report.cache.host_state_bytes},
        };
    }
    // Slot ranges: inline prefix entries, then the exact-prompt cache, and
    // the last backend slot stages disk-cache hits.
    const int prefix_slots = prefix_cache_.stats().capacity;
    json slots = json::array();
    uint64_t host_bytes = 0, device_bytes = 0;
    for (const auto & snap : report.snapshots) {
        const char * kind = snap.slot == kDiskStagingSlot ? "disk_staging"
            : snap.slot >= prefix_slots ? "prefill_cache"
            : agent_turn_cache_slots_.count(snap.slot) ? "agent_turn"
            : "prefix";
        // Host-side copies are system RAM wherever the buffer lives.
        (snap.host ? host_bytes : device_bytes) += snap.bytes;
        host_bytes += snap.host_copy_bytes;
        slots.push_back({{"slot", snap.slot}, {"kind", kind},
                         {"tokens", snap.tokens},
                         {"bytes", snap.bytes + snap.host_copy_bytes},
                         {"location", snap.host ? "host" : "device"}});
    }
    json out = {
        {"cache", std::move(cache)},
        {"snapshots", {
            {"count", report.snapshots.size()},
            {"host_bytes", host_bytes},
            {"device_bytes", device_bytes},
            {"slots", std::move(slots)},
        }},
    };
    std::lock_guard<std::mutex> lock(memory_report_mu_);
    memory_report_ = std::move(out);
    ++memory_report_requests_;
    last_memory_report_at_ = now;
    memory_report_requested_.store(false, std::memory_order_relaxed);
}

// Resident and peak resident set of this process, read now.
static json process_memory_json() {
    json out = {{"rss_bytes", nullptr}, {"peak_rss_bytes", nullptr}};
#if defined(__linux__)
    std::ifstream status("/proc/self/status");
    std::string key;
    uint64_t kib = 0;
    std::string unit;
    std::string line;
    while (std::getline(status, line)) {
        std::istringstream fields(line);
        if (!(fields >> key >> kib >> unit) || unit != "kB") continue;
        if (key == "VmRSS:") out["rss_bytes"] = kib * 1024;
        if (key == "VmHWM:") out["peak_rss_bytes"] = kib * 1024;
    }
#endif
    return out;
}

json HttpServer::memory_json() const {
    memory_report_requested_.store(true, std::memory_order_relaxed);
    json out;
    {
        std::lock_guard<std::mutex> lock(memory_report_mu_);
        // Before the first report, the same shape with nothing counted.
        out = memory_report_.is_null()
            ? json{{"cache", nullptr},
                   {"snapshots", {{"count", 0}, {"host_bytes", 0},
                                  {"device_bytes", 0},
                                  {"slots", json::array()}}}}
            : memory_report_;
        // Reports are taken at startup and after each request.
        out["reports_published"] = memory_report_requests_;
    }
    out["process"] = process_memory_json();
    return out;
}

bool HttpServer::save_generated_turn(
        const std::vector<int32_t> & prompt,
        const std::vector<int32_t> & generated,
        const std::vector<int32_t> & canonical,
        const GenerationCacheState & cache) {
    // The live state after generation holds the prompt and the generated
    // tokens (the last one sampled may not be decoded yet). It is reusable
    // up to where those tokens stop matching the turn the next request
    // renders, which is all of it when tool memory replays the text exactly.
    const int prompt_len = (int) prompt.size();
    if (canonical.size() <= prompt.size() ||
        !std::equal(prompt.begin(), prompt.end(), canonical.begin())) {
        return false;
    }
    int matched = prompt_len;
    const int limit = (std::min)(
        (int) canonical.size(), prompt_len + (int) generated.size());
    while (matched < limit &&
           generated[(size_t) (matched - prompt_len)] == canonical[(size_t) matched]) {
        ++matched;
    }
    if (matched <= prompt_len) return false;

    // Keep this request's own checkpoints: they are the fallback when the
    // next request diverges inside the generated turn.
    const bool live_only = backend_.live_session_cache_only();
    const int keep_slot = live_only ? -1 : cache.snap_prepared ? cache.snap_slot
        : cache.using_restore && !cache.disk_hit ? cache.cache_slot : -1;
    auto reservation = prefix_cache_.reserve_inline_snap(
        canonical, prompt_len, false, matched, keep_slot,
        [this](int target_cut) {
            return backend_.live_session_cache_only() ? 0 :
                backend_.snapshot_bytes_estimate(target_cut);
        });
    if (!reservation.active() || reservation.target_cut() != matched) {
        return false;
    }
    const int slot = reservation.slot();
    evict_inline_slot(slot);
    backend_.snapshot_free(slot);
    // The next request usually continues this state, so the backend may
    // keep it live instead of copying it out.
    const bool saved = backend_.snapshot_save_deferred(slot);
    const int saved_pos = saved ? backend_.snapshot_cur_pos(slot) : 0;
    // The final sampled token may not have been decoded into KV. A live
    // prefix ending exactly at the prompt is still valuable and safe to reuse.
    if (saved_pos < prompt_len || (!live_only && saved_pos == prompt_len) ||
        saved_pos > matched) {
        backend_.snapshot_free(slot);
        reservation.abort();
        return false;
    }
    evict_extra_victims(reservation);
    reservation.commit_at(
        canonical, saved_pos,
        live_only ? 0 : backend_.snapshot_bytes_estimate(saved_pos));
    std::vector<bool> persist;
    const auto evicted = prefix_cache_.enforce_resident_budget(slot, &persist);
    for (size_t i = 0; i < evicted.size(); ++i) {
        persist_evicted_slot(evicted[i], persist[i], "ram eviction");
        forget_inline_slot_metadata(evicted[i]);
        backend_.snapshot_free(evicted[i]);
    }
    if (cache.disk_policy.mode == DiskPrefixCacheMode::Full) {
        slot_tokens_[slot] = std::vector<int32_t>(
            canonical.begin(), canonical.begin() + saved_pos);
        note_session_slot(slot);
    }
    agent_turn_cache_slots_.insert(slot);
    std::fprintf(stderr,
        "[agent-turn-cache] saved generated turn slot=%d prefix=%d "
        "(prompt=%d generated=%zu)\n",
        slot, saved_pos, prompt_len, generated.size());
    return true;
}

void HttpServer::remember_agent_turn(
        const ParsedRequest & req, const PreparedPrompt & prepared,
        const GenerationCacheState & cache, const GenerateResult & result,
        const SseEmitter & emitter, int completion_tokens,
        bool visible_output_seen, bool client_disconnected,
        bool replay_cache) {
    const bool supported_format = req.format == ApiFormat::OPENAI_CHAT ||
        req.format == ApiFormat::RESPONSES;
    const bool valid_tool_turn = result.ok() && completion_tokens > 0 &&
        visible_output_seen && !client_disconnected && !req.tools.empty() &&
        !emitter.tool_calls().empty() && !emitter.accumulated_raw().empty();
    const bool valid_chat_turn = config_.agent_turn_cache && result.ok() &&
        completion_tokens > 0 && visible_output_seen && !client_disconnected &&
        emitter.tool_calls().empty() && !emitter.accumulated_raw().empty();
    // Arbitrary Jinja templates need structured calls to render their results;
    // raw-turn caching cannot preserve that contract.
    if (!supported_format || (!valid_tool_turn && !valid_chat_turn) ||
        !config_.chat_template_src.empty()) return;
    // Ordinary chat needs no tool-memory update before response framing.
    if (!valid_tool_turn && !replay_cache) return;

    std::vector<ChatMessage> messages =
        normalize_chat_messages(req.messages, req.format, tool_memory_, true);
    static constexpr const char * kSentinel =
        "__LUCE_AGENT_TURN_CONTENT_7A21D9__";
    messages.push_back({"assistant", kSentinel});

    std::string sentinel_rendered;
    std::string render_error;
    if (!render_messages_to_text(
            messages, req, /*add_generation_prompt=*/false,
            sentinel_rendered, render_error)) {
        std::fprintf(stderr, "[agent-turn-cache] render skipped: %s\n",
                     render_error.c_str());
        return;
    }
    // Preserve template-injected generation text (for example Qwen's
    // <think> prefix) in tool memory so the next stateless request renders the
    // same token stream as the checkpointed generation.
    std::string assistant_content;
    if (!http_detail::canonical_assistant_content(
            req.rendered_prompt, sentinel_rendered, kSentinel,
            emitter.accumulated_raw(), assistant_content)) {
        return;
    }
    messages.back().content = assistant_content;

    // Stateless tool APIs send structured calls back on the next request.
    // Retain the exact generated text so normalization recreates the same
    // assistant turn, even when no compatible KV checkpoint is available.
    std::vector<std::string> call_ids;
    for (const auto & call : emitter.tool_calls()) call_ids.push_back(call.id);
    if (valid_tool_turn) tool_memory_.remember(call_ids, assistant_content);

    if (!replay_cache || req.images) return;
    if (prefix_cache_.disabled()) return;
    // Cache only stateless-equivalent prompts. Compression and token rewrites
    // need a separate replay contract.
    if (prepared.compressed || prepared.tokens != req.prompt_tokens) return;

    auto & replayed_turn = messages.back();
    replayed_turn.tool_calls_replayed = valid_tool_turn;
    replayed_turn.tool_calls.reserve(emitter.tool_calls().size());
    for (const auto & call : emitter.tool_calls()) {
        replayed_turn.tool_calls.push_back({call.id, call.name, {}});
    }

    std::string canonical_rendered;
    if (!render_messages_to_text(
            messages, req, /*add_generation_prompt=*/false,
            canonical_rendered, render_error)) {
        return;
    }
    std::vector<int32_t> canonical_tokens = tokenizer_.encode(canonical_rendered);
    if (save_generated_turn(prepared.tokens, result.tokens, canonical_tokens,
                            cache)) {
        return;
    }
    if (backend_.live_session_cache_only() ||
        !config_.agent_turn_cache || has_pending_jobs()) return;

    // Reuse the deepest checkpoint ordinary prefix caching already produced.
    // Matching at the checkpoint, instead of at the prompt end, tolerates the
    // BPE boundary change caused by appending the generated assistant turn.
    int source_slot = -1;
    int source_pos = 0;
    auto consider_source = [&](int slot) {
        if (slot < 0 || !backend_.snapshot_used(slot)) return;
        const int pos = backend_.snapshot_cur_pos(slot);
        if (pos <= source_pos ||
            !http_detail::canonical_turn_matches_checkpoint(
                prepared.tokens, canonical_tokens, pos)) {
            return;
        }
        source_slot = slot;
        source_pos = pos;
    };
    if (cache.using_restore) consider_source(cache.cache_slot);
    if (cache.snap_prepared) consider_source(cache.snap_slot);
    if (source_slot < 0) {
        std::fprintf(stderr,
            "[agent-turn-cache] no compatible prefix checkpoint; skipped\n");
        return;
    }

    const int canonical_end = (int) canonical_tokens.size();
    // The replay saves at the end of its prefill, which every backend can do
    // whatever its snapshot granularity.
    auto reservation = prefix_cache_.reserve_inline_snap(
        canonical_tokens, source_pos, false, canonical_end, source_slot,
        [this](int target_cut) {
            return backend_.snapshot_bytes_estimate(target_cut);
        });
    // No safe victim (only the restore source and/or protected pins remain)
    // or no useful boundary: nothing to replay into.
    if (!reservation.active() ||
        reservation.target_cut() != canonical_end) return;

    const int slot = reservation.slot();
    if (slot == source_slot) {
        reservation.cancel();
        return;
    }
    evict_inline_slot(slot);
    backend_.snapshot_free(slot);

    GenerateRequest replay;
    replay.prompt = canonical_tokens;
    replay.n_gen = 0;
    replay.snap_slot = slot;
    replay.snap_pos = canonical_end;
    DaemonIO replay_io;
    replay_io.should_cancel = [this]() { return stopping_.load() || has_pending_jobs(); };
    const GenerateResult replay_result = backend_.restore_and_generate(
        source_slot, replay, replay_io);
    backend_.release_scratch();
    const int saved_pos = replay_result.ok() && backend_.snapshot_used(slot)
        ? backend_.snapshot_cur_pos(slot) : 0;
    if (saved_pos > source_pos && saved_pos <= canonical_end) {
        evict_extra_victims(reservation);
        reservation.commit_at(
            canonical_tokens, saved_pos,
            backend_.snapshot_bytes_estimate(saved_pos));
        trim_snapshots_after_commit(slot);
        canonical_tokens.resize((size_t) saved_pos);
        if (cache.disk_policy.mode == DiskPrefixCacheMode::Full) {
            slot_tokens_[slot] = std::move(canonical_tokens);
            note_session_slot(slot);
        }
        agent_turn_cache_slots_.insert(slot);
        std::fprintf(stderr,
            "[agent-turn-cache] saved slot=%d prefix=%d source=%d:%d "
            "replayed=%d\n",
            slot, saved_pos, source_slot, source_pos,
            canonical_end - source_pos);
    } else {
        backend_.snapshot_free(slot);
        reservation.abort();
    }
}

// Populate model-ready input. GenerateRequest owns every retained token
// sequence, eliminating pointer lifetime coupling to GenerationInputs.
void HttpServer::prepare_generation_inputs(
        const ParsedRequest & req, const PreparedPrompt & prepared,
        GenerationInputs & inputs) {
    const bool budget_active = req.thinking_opt_in;
    const int thinking_ceiling = req.per_req_phase1_cap >= 0
        ? req.per_req_phase1_cap
        : config_.think_max_tokens;
    const int reply_budget = luce::common::reply_reserve_within(
        req.per_req_reply_budget >= 0 ? req.per_req_reply_budget
                                      : config_.hard_limit_reply_budget,
        req.max_output);
    inputs.generation_cap = budget_active
        ? (std::min)(thinking_ceiling + reply_budget, req.max_output)
        : req.max_output;

    inputs.request.prompt = prepared.tokens;
    inputs.request.images = prepared.images;
    // Image requests may speculate; each backend decides (Qwen3.5 verifies at
    // image-shifted rotary positions, DeepSeek4 drafts from the text after
    // the last image).
    inputs.request.n_gen = inputs.generation_cap;
    inputs.request.sampler = req.sampler;
    inputs.request.do_sample = req.sampler.needs_logit_processing();
    // A grammar masks one position at a time: no speculative blocks.
    inputs.request.force_ar_decode = req.sampler.constraint != nullptr;
    // Tokens are delivered through DaemonIO so all API formats share the
    // same disconnect and streaming state machine.
    inputs.request.stream = false;

    // The budget hook injects the close sequence while KV state is live,
    // leaving the remaining reserve for a visible answer.
    if (budget_active && !config_.think_close_token_ids.empty() &&
        config_.hard_limit_reply_budget > 0) {
        inputs.request.budget_hook.close_token_ids =
            config_.think_close_token_ids;
        inputs.request.budget_hook.marker_token_ids =
            config_.think_marker_token_ids;
        inputs.request.budget_hook.hard_limit_remaining = reply_budget;
    }

    if (!req.tools.empty() && !req.tool_choice.is_null()) {
        ToolHintGenerator hint_generator(tokenizer_);
        auto hint = hint_generator.build_hint(req.tools, req.tool_choice);
        if (!hint.empty()) {
            inputs.request.hint_tokens = std::move(hint.prefix_tokens);
        }
    }

    if (req.tools.empty() || !config_.stall_tool_prefix) {
        return;
    }

    inputs.request.stall_tool_prefix_tokens = tokenizer_.encode(
        build_stall_tool_prefix(req.tools, req.tool_choice));
    inputs.request.stall_action_suffix_tokens = tokenizer_.encode(":");

    // The detector matches recent terminal tokens, not the full action
    // prefix. Collect the final token for common colon spellings.
    auto add_suffix_terminal = [&](const std::string & text) {
        const auto ids = tokenizer_.encode(text);
        if (ids.empty()) return;
        const int32_t token = ids.back();
        if (std::find(inputs.request.stall_action_suffix_tokens.begin(),
                      inputs.request.stall_action_suffix_tokens.end(), token) ==
            inputs.request.stall_action_suffix_tokens.end()) {
            inputs.request.stall_action_suffix_tokens.push_back(token);
        }
    };
    add_suffix_terminal("`:");
    add_suffix_terminal("):");
    add_suffix_terminal("\":");

    inputs.request.stall_skip_tokens = tokenizer_.encode(" done");
}

void HttpServer::configure_generation_io(
        ServerJob * job, const ParsedRequest & req, SseEmitter & emitter,
        GenerationOutputState & output, DaemonIO & io) {
    io.stream_fd = -1;
    io.should_cancel = [this, job]() {
        return stopping_.load(std::memory_order_relaxed) ||
            job->client_disconnected.load(std::memory_order_acquire);
    };
    if (config_.trace_requests) io.observer = [this](const char *, const std::vector<int32_t> & tokens) {
        std::vector<std::string> token_strings;
        token_strings.reserve(tokens.size());
        for (int32_t token : tokens) {
            token_strings.push_back(tokenizer_.token_text(token));
        }
        status_.set_draft_tokens(token_strings);
        broadcast_status();
    };

    io.on_token = [this, job, &req, &emitter, &output](
            int32_t token) -> bool {
        // The grammar moves with every token the request keeps, before the
        // backend samples the next one.
        if (req.sampler.constraint) req.sampler.constraint->accept(token);
        if (output.client_disconnected ||
            job->client_disconnected.load(std::memory_order_acquire)) {
            output.client_disconnected = true;
            return false;
        }
        ++output.completion_tokens;

        if (output.completion_tokens == 1) {
            // Prefill is over: the first generated token marks the decode phase.
            // The count goes with it, so the transition a client sees is not
            // "decode with nothing generated" — the counter otherwise only
            // moves on multiples of ten.
            status_.set_decode();
            status_.update_completion_tokens(output.completion_tokens);
            broadcast_status();
        }
        if (output.completion_tokens % 10 == 0) {
            status_.update_completion_tokens(output.completion_tokens);
            broadcast_status();
        }

        std::string text;
        const TokenDelivery delivery =
            classify_generated_token(tokenizer_, emitter, token, text);
        if (delivery == TokenDelivery::kSkip) return true;

        if (!text.empty()) {
            output.visible_output_seen = true;
            broadcast_token(text);
        }
        if (text.empty() && req.stream) return true;

        // The emitter owns stop matching for both API delivery modes. A
        // non-streaming request still consumes tokens during generation;
        // only writing the resulting frames is deferred.
        for (const auto & chunk : emitter.emit_token(text)) {
            if (req.stream && !send_job_bytes(job, chunk.data(), chunk.size())) {
                output.client_disconnected = true;
                return false;
            }
        }
        // Only ordinary text is checked against stop sequences — think-tag
        // markers never terminate generation.
        return delivery == TokenDelivery::kThinkTag || !emitter.stop_hit();
    };
}

bool HttpServer::deliver_generation_token(
        ServerJob * job, const ParsedRequest & req, SseEmitter & emitter,
        int32_t token, int & completion_tokens,
        ClientSendBuffer & send_buffer) {
    ++completion_tokens;

    std::string text;
    const TokenDelivery delivery =
        classify_generated_token(tokenizer_, emitter, token, text);
    if (delivery == TokenDelivery::kSkip) return true;

    // Non-stream replay counts every non-skipped token, including tokens
    // whose decoded text is empty. Keep concurrent usage accounting aligned;
    // streaming still has no frame to send for an empty string.
    if (text.empty() && req.stream) return true;

    const auto chunks = emitter.emit_token(text);
    if (req.stream && !chunks.empty()) {
        // Disable silent-prefill heartbeats only once there is a real frame
        // to buffer. Complete a partial comment ahead of that frame.
        stop_job_stream(job, &send_buffer);
        for (const auto & chunk : chunks) {
            send_buffer.append(chunk);
        }
    }
    return delivery == TokenDelivery::kThinkTag || !emitter.stop_hit();
}

void HttpServer::send_nonstream_response(
        const ParsedRequest & req, SocketHandle fd, SseEmitter & emitter,
        const std::vector<int32_t> & gen_tokens, int n_gen_cap,
        bool budget_forced_close, bool degenerate_decode_close,
        const GenTimings & gen_timings,
        ClientSendBuffer * send_buffer) {
    GenerateResult result;
    result.tokens = gen_tokens;
    result.budget_forced_close = budget_forced_close;
    result.degenerate_decode_close = degenerate_decode_close;
    result.spec_decode_ran = gen_timings.spec_decode_ran;
    result.accept_rate = float(gen_timings.accept_rate);

    const json response = build_non_streaming_response(
        req, result, n_gen_cap, gen_timings, tokenizer_, emitter);

    const std::string body = response.dump() + "\n";
    const int status = emitter.error()
        ? response_error_http_status(*emitter.error()) : 200;
    if (send_buffer) {
        send_buffer->append(
            format_http_response(status, "application/json", body));
    } else {
        send_response(fd, status, "application/json", body);
    }
}

void HttpServer::worker_loop() {
    run_worker_task("serving metrics", [&] { publish_memory_report(); });
    while (true) {
        const bool idle_enabled = backend_.has_idle_maintenance();
        ServerJob * job = idle_enabled
            ? dequeue_for(std::chrono::milliseconds(100)) : dequeue();
        if (!job) {
            if (stopping_.load()) break;
            if (idle_enabled && !has_pending_jobs()) {
                const auto should_cancel = [this] {
                    return stopping_.load() || has_pending_jobs();
                };
                try {
                    if (backend_.run_idle_maintenance(should_cancel))
                        run_worker_task("serving metrics", [&] { publish_memory_report(); });
                } catch (const std::exception &error) {
                    std::fprintf(stderr, "[server] idle maintenance error: %s\n", error.what());
                }
            }
            continue;
        }
        // Retire private idle graphs on this same execution owner before a
        // foreground graph runs, even if the idle adapter yielded between steps.
        if (idle_enabled) {
            try { backend_.run_idle_maintenance([] { return true; }); }
            catch (const std::exception &error) {
                std::fprintf(stderr, "[server] idle retirement error: %s\n", error.what());
            }
        }
        process_job(job);
        run_worker_task("serving metrics", [&] { publish_memory_report(); });
    }
    // Backend destruction may run on another thread. Retire worker-TLS graphs
    // here while their owning executor and backend streams still exist.
    if (backend_.has_idle_maintenance()) {
        try { backend_.run_idle_maintenance([] { return true; }); }
        catch (const std::exception &error) {
            std::fprintf(stderr, "[server] idle shutdown retirement error: %s\n", error.what());
        }
    }
}

void HttpServer::fail_job_exception(ServerJob * job) {
    // Error framing is best effort even when the original failure was an
    // allocation failure. Completion itself must happen on every path.
    run_worker_task("request failure response", [&] {
        stop_job_stream(job);
        if (job->client_disconnected.load(std::memory_order_acquire) ||
            job->response_state == ServerJob::ResponseState::Complete) return;
        const auto error = ResponseError::internal("execution_failed", "request execution failed");
        if (job->response_state == ServerJob::ResponseState::Streaming) {
            const auto &req = job->req;
            SseEmitter emitter(req.format, req.response_id, req.model,
                usage_prompt_tokens(req), req.tools,
                &tool_memory_, req.stop_sequences, req.started_in_thinking);
            for (const auto &chunk : emitter.emit_error(error))
                if (!send_job_bytes(job, chunk.data(), chunk.size())) break;
        } else {
            const auto body = build_error_response(job->req.format, error, job->req.response_id);
            send_response(job->fd, 500, "application/json", body.dump() + "\n");
        }
    });
    // A parked client owns this job on its stack. Publish last; after notify
    // the client may immediately destroy it, so do not touch job again.
    std::lock_guard<std::mutex> lock(job->mu);
    job->done = true;
    job->cv.notify_one();
}

void HttpServer::process_job(ServerJob * job) {
    if (!run_worker_task("request execution", [&] { process_job_impl(job); }))
        fail_job_exception(job);
}

void HttpServer::process_job_impl(ServerJob * job) {
    SocketHandle fd = job->fd;
    const auto & req = job->req;
    auto started_at = std::chrono::steady_clock::now();

    // Track live status for /status page. RAII guard ensures idle on all paths.
    std::string prompt_excerpt;
    if (req.images) {
        prompt_excerpt = req.rendered_prompt.substr(0, 200);
    } else if (!req.prompt_tokens.empty()) {
        // Decode first ~40 tokens as a prompt excerpt (cheap, bounded).
        const int excerpt_len = (std::min)((int)req.prompt_tokens.size(), 40);
        std::vector<int32_t> excerpt_toks(req.prompt_tokens.begin(),
                                           req.prompt_tokens.begin() + excerpt_len);
        prompt_excerpt = tokenizer_.decode(excerpt_toks);
        if (prompt_excerpt.size() > 200) prompt_excerpt.resize(200);
    }
    {
        ServerStatus::RequestInfo info;
        info.model = req.model;
        info.format = api_format_name(req.format);
        info.session_id = req.session_id;
        info.max_output = req.max_output;
        info.temperature = req.sampler.temp;
        info.top_p = req.sampler.top_p;
        info.top_k = req.sampler.top_k;
        info.thinking_enabled = req.thinking_enabled;
        status_.set_running(prompt_excerpt, (int)req.prompt_tokens.size(), req.stream, info);
    }
    // Store messages JSON for request inspection (truncate to avoid huge payloads).
    if (config_.trace_requests && !req.messages.is_null()) {
        std::string msg_str = req.messages.dump();
        if (msg_str.size() > 4096) msg_str.resize(4096);
        status_.set_messages(msg_str);
    }
    broadcast_status();
    StatusGuard status_guard{status_};

    auto finish_job = [&]() {
        stop_job_stream(job);
        std::lock_guard<std::mutex> lk(job->mu);
        job->done = true;
        job->cv.notify_one();
    };
    std::fprintf(stderr,
        "[server] chat START %s format=%s stream=%s prompt_tokens=%zu "
        "max_tokens=%d tools=%zu\n",
        req.response_id.c_str(),
        api_format_name(req.format),
        req.stream ? "true" : "false",
        req.prompt_tokens.size(),
        req.max_output,
        json_array_size(req.tools));

    // The server owns the downstream SSE transport for local and proxied
    // generation so both paths share heartbeat and disconnect handling.
    if (req.stream) {
        if (!send_sse_headers(job)) {
            finish_job();
            return;
        }
    }

    // Create SSE emitter for streaming state machine.
    SseEmitter emitter(req.format, req.response_id, req.model,
                       (int)req.prompt_tokens.size(), req.tools,
                       &tool_memory_,
                       req.stop_sequences,
                       req.started_in_thinking);

    // Emit initial SSE events only for local generation. The upstream owns
    // the proxied event sequence.
    if (req.stream && config_.pflash_upstream_base.empty()) {
        bool start_ok = true;
        for (const auto & chunk : emitter.emit_start()) {
            if (!send_job_bytes(job, chunk.data(), chunk.size())) {
                start_ok = false;
                break;
            }
        }
        if (!start_ok) {
            finish_job();
            return;
        }
    }
    if (req.stream) start_job_stream(job);

    auto fail_request = [&](int status, const std::string & message) {
        std::fprintf(stderr, "[server] request failed: %s\n", message.c_str());
        ResponseError error;
        if (status == 400) {
            error = ResponseError::invalid_request(
                "invalid_request", message);
        } else if (status == 503) {
            error = ResponseError::unavailable("unavailable", message);
        } else {
            error = ResponseError::internal("server_error", message);
        }
        stop_job_stream(job);
        if (req.stream) {
            for (const std::string & chunk : emitter.emit_error(error)) {
                send_job_bytes(job, chunk.data(), chunk.size());
            }
        } else {
            const json body = build_error_response(
                req.format, error, req.response_id);
            send_response(fd, response_error_http_status(error),
                          "application/json", body.dump() + "\n");
        }
        finish_job();
    };

    PreparedPrompt prepared = prepare_prompt(req);
    if (prepared.error_status != 0) {
        fail_request(prepared.error_status, prepared.error);
        return;
    }
    if (forward_upstream(job, req, prepared)) {
        finish_job();
        return;
    }

    auto & effective_prompt = prepared.tokens;
    const bool pflash_compressed = prepared.compressed;

    GenerationInputs generation_inputs;
    prepare_generation_inputs(req, prepared, generation_inputs);
    GenerateRequest & gen_req = generation_inputs.request;
    const int n_gen_cap = generation_inputs.generation_cap;

    GenerationCacheState cache =
        prepare_generation_cache(req, prepared, gen_req);
    const bool using_restore = cache.using_restore;
    const int cache_slot = cache.cache_slot;
    const int prefix_len = cache.prefix_len;

    DaemonIO io;
    GenerationOutputState output;
    configure_generation_io(job, req, emitter, output, io);
    int & completion_tokens = output.completion_tokens;
    bool & visible_output_seen = output.visible_output_seen;
    bool & client_disconnected = output.client_disconnected;

    const auto dflash_residency =
        resolve_draft_residency_action(
            config_.draft_residency,
            DraftResidencyContext{
                DraftResidencyUse::DFlashDecode,
                config_.lazy_draft,
                !config_.draft_path.empty(),
            });

    // Run generation (with or without restore).
    // Request-scoped draft residency ensures decode draft is loaded only
    // around the generation window, leaving room for PFlash/target state.
    if (dflash_residency == DraftResidencyAction::ReleaseAfterUse &&
        !config_.draft_path.empty()) {
        backend_.free_drafter();    // free pflash drafter (~1.4 GB) if loaded
        backend_.unpark(ParkTarget::DraftModel);   // reload decode draft (~3.3 GB)
    }

    // The status stays in PREFILL until the first generated token (set in the
    // token callback): generate() below prefills first, so flipping here makes
    // a long prompt report decode for the whole time it is still prefilling.

    GenerateResult result;
    if (using_restore) {
        result = backend_.restore_and_generate(cache_slot, gen_req, io);
    } else {
        result = backend_.generate(gen_req, io);
    }

    if (dflash_residency == DraftResidencyAction::ReleaseAfterUse &&
        !config_.draft_path.empty()) {
        backend_.park(ParkTarget::DraftModel);
    }

    if (job->client_disconnected.load(std::memory_order_acquire)) {
        client_disconnected = true;
    }

    // Release oversized scratch buffers (gallocr, BSA cache) so VRAM
    // doesn't grow monotonically across requests with different sizes.
    backend_.release_scratch();

    // Bandit: update when spec decode actually ran — including 0-accept case,
    // which signals the current keep_ratio is too low.
    if (result.ok() && !req.session_id.empty() && result.spec_decode_ran) {
        const float configured_keep =
            pflash_keep_ratio(config_, (int) req.prompt_tokens.size());
        float old_keep = sessions_.get_keep_ratio(req.session_id, configured_keep);
        int   old_turn = sessions_.turn_count(req.session_id);
        sessions_.update(req.session_id, result.accept_rate, configured_keep);
        float new_keep = sessions_.get_keep_ratio(req.session_id);
        float ema      = sessions_.get_ema(req.session_id);
        std::fprintf(stderr,
            "[pflash-bandit] session=%s turn=%d keep=%.4f->%.4f ema=%.3f accept=%.3f\n",
            req.session_id.c_str(), old_turn + 1,
            old_keep, new_keep, ema, result.accept_rate);
    }

    // Finalizing may prune the restore source, and its agent-turn mark with
    // it, once a deeper snapshot lands.
    const bool restored_agent_turn =
        agent_turn_cache_slots_.count(cache_slot) != 0;
    finalize_generation_cache(
        req, prepared, cache, result, completion_tokens,
        visible_output_seen, client_disconnected);

    auto log_done = [&]() {
        const auto done_at = std::chrono::steady_clock::now();
        const double elapsed_s =
            std::chrono::duration<double>(done_at - started_at).count();
        const int result_tokens = (int)result.tokens.size();
        const int out_tokens = (std::max)(completion_tokens, result_tokens);
        const double tok_s = elapsed_s > 0.0 ? out_tokens / elapsed_s : 0.0;
        const double decode_tok_s =
            result.decode_s > 0.0 ? out_tokens / result.decode_s : 0.0;
        const std::string finish = client_disconnected
            ? "client_disconnect"
            : (result.ok() ? emitter.finish_reason() : "error");

        std::fprintf(stderr,
            "[server] chat DONE %s ok=%s in=%zu effective_in=%zu out=%d "
            "%.1fs %.1f tok/s finish=%s restore=%s slot=%d prefix_len=%d "
            "prefill=%.3fs decode=%.3fs(%.1ftok/s) error=%s detail=%s\n",
            req.response_id.c_str(),
            (result.ok() && !emitter.error()) ? "true" : "false",
            req.prompt_tokens.size(),
            effective_prompt.size(),
            out_tokens,
            elapsed_s,
            tok_s,
            finish.c_str(),
            using_restore ? "true" : "false",
            cache_slot,
            prefix_len,
            result.prefill_s,
            result.decode_s,
            decode_tok_s,
            result.ok() ? "-" : result.error_code().data(),
            result.error_detail().empty() ? "-" : result.error_detail().data());
    };

    // A backend failure terminates the request here. Everything below this
    // branch records or frames a successful generation.
    if (!result.ok()) {
        stop_job_stream(job);
        if (job->client_disconnected.load(std::memory_order_acquire)) {
            client_disconnected = true;
        }
        if (!client_disconnected) {
            const ResponseError error = to_response_error(*result.error);
            if (req.stream) {
                for (const std::string & chunk : emitter.emit_error(error)) {
                    if (!send_job_bytes(job, chunk.data(), chunk.size())) {
                        client_disconnected = true;
                        break;
                    }
                }
            } else {
                const json body = build_error_response(
                    req.format, error, req.response_id);
                send_response(fd, response_error_http_status(error),
                              "application/json", body.dump() + "\n");
            }
        }
        job->response_state = ServerJob::ResponseState::Complete;
        log_done();
        finish_job();
        return;
    }

    // Per-request wall-clock timings forwarded to the response's
    // `usage.timings` (OpenAI Chat usage chunk, Anthropic
    // message_delta usage, Responses response.completed usage).
    // See docs/specs/thinking-budget.md §6.3.
    const int effective_prompt_tokens = (int) effective_prompt.size();
    const int cached_prefix_tokens = (std::clamp)(
        result.restored_prefix_tokens, 0, effective_prompt_tokens);
    const bool cache_hit = cached_prefix_tokens > 0;
    const bool agent_turn_cache_hit = cache_hit && restored_agent_turn;
    GenTimings gen_timings{
        result.prefill_s,
        result.decode_s,
        cache_hit,
        cached_prefix_tokens,
        effective_prompt_tokens - cached_prefix_tokens,
        effective_prompt_tokens,
        agent_turn_cache_hit,
        prepared.pflash_stats,
        result.spec_decode_ran,
        result.accept_rate,
    };

    // Record performance for /status page.
    PerfRecord perf;
    perf.prompt_tokens = effective_prompt_tokens;
    perf.completion_tokens = completion_tokens;
    // Use actual prefilled token count: on cache hit the backend only
    // prefills the delta beyond the cached prefix, so dividing the full
    // prompt size by delta time would be wrong.
    const int prefill_tokens =
        (std::max)(0, effective_prompt_tokens - cached_prefix_tokens);
    perf.prefill_tok_s = (result.prefill_s > 0.0)
        ? (double)prefill_tokens / result.prefill_s : 0.0;
    perf.decode_tok_s = (result.decode_s > 0.0)
        ? (double)completion_tokens / result.decode_s : 0.0;
    perf.accept_rate = result.accept_rate;
    perf.cache_hit = cache_hit;
    perf.pflash = pflash_compressed;
    perf.spec_decode = result.spec_decode_ran;
    perf.timestamp = std::chrono::steady_clock::now();
    status_.record_perf(perf);
    status_.update_completion_tokens(completion_tokens);
    broadcast_status();
    // Serialize final frames after disabling heartbeat comments so no comment
    // can appear after the protocol's [DONE] marker.
    stop_job_stream(job);
    if (job->client_disconnected.load(std::memory_order_acquire)) {
        client_disconnected = true;
    }
    const bool is_eos = !result.tokens.empty() &&
        (result.tokens.back() == tokenizer_.eos_id() ||
         result.tokens.back() == tokenizer_.eos_chat_id());
    if (req.stream && !client_disconnected) {
        auto final_chunks = emitter.emit_finish(
            completion_tokens, &gen_timings, n_gen_cap, is_eos);
        remember_agent_turn(
            req, prepared, cache, result, emitter, completion_tokens,
            visible_output_seen, client_disconnected,
            /*replay_cache=*/false);
        for (const auto & chunk : final_chunks) {
            if (!send_job_bytes(job, chunk.data(), chunk.size())) {
                client_disconnected = true;
                break;
            }
        }
    } else if (!req.stream && !client_disconnected) {
        const json response = build_non_streaming_response(
            req, result, n_gen_cap, gen_timings, tokenizer_, emitter);
        remember_agent_turn(
            req, prepared, cache, result, emitter, completion_tokens,
            visible_output_seen, client_disconnected,
            /*replay_cache=*/false);
        const std::string payload = response.dump() + "\n";
        job->response_state = ServerJob::ResponseState::Complete;
        send_response(fd, emitter.error() ? response_error_http_status(*emitter.error()) : 200,
                      "application/json", payload);
    }
    if (req.stream) job->response_state = ServerJob::ResponseState::Complete;

    remember_agent_turn(
        req, prepared, cache, result, emitter, completion_tokens,
        visible_output_seen, client_disconnected,
        /*replay_cache=*/true);
    record_session_aux(req, emitter);

    if (client_disconnected) {
        std::fprintf(stderr, "[server] client disconnected — generation aborted "
                     "(prompt=%zu out=%d)\n",
                     req.prompt_tokens.size(), completion_tokens);
    }

    log_done();

    // Signal client thread that we're done.
    finish_job();
}

// ─── Job queue ──────────────────────────────────────────────────────────

void HttpServer::enqueue(ServerJob * job) {
    std::lock_guard<std::mutex> lk(queue_mu_);
    if (stopping_.load()) {
        // Return routed requests to the listener for a shutdown response.
        std::lock_guard<std::mutex> jlk(job->mu);
        job->admission = RoutingAdmission::busy;
        job->done = true;
        job->cv.notify_one();
        return;
    }
    job->next = nullptr;
    if (queue_tail_) queue_tail_->next = job;
    else queue_head_ = job;
    queue_tail_ = job;
    queue_cv_.notify_one();
}

bool HttpServer::has_pending_jobs() {
    std::lock_guard<std::mutex> lock(queue_mu_);
    return queue_head_ != nullptr;
}

ServerJob * HttpServer::dequeue() {
    std::unique_lock<std::mutex> lk(queue_mu_);
    // Use timed wait so the worker periodically wakes to send SSE heartbeats.
    while (!queue_head_ && !stopping_.load() && !maintenance_requested_.load()) {
        if (queue_cv_.wait_for(lk, std::chrono::seconds(30)) == std::cv_status::timeout) {
            // Send SSE heartbeat (comment line) to detect disconnected clients.
            lk.unlock();
            sse_heartbeat();
            lk.lock();
        }
    }
    maintenance_requested_.store(false);
    if (!queue_head_) return nullptr;
    ServerJob * j = queue_head_;
    queue_head_ = j->next;
    if (!queue_head_) queue_tail_ = nullptr;
    j->next = nullptr;
    return j;
}

ServerJob * HttpServer::try_dequeue() {
    std::lock_guard<std::mutex> lk(queue_mu_);
    if (!queue_head_) return nullptr;
    ServerJob * job = queue_head_;
    queue_head_ = job->next;
    if (!queue_head_) queue_tail_ = nullptr;
    job->next = nullptr;
    return job;
}

ServerJob * HttpServer::dequeue_for(
        std::chrono::steady_clock::duration timeout) {
    std::unique_lock<std::mutex> lk(queue_mu_);
    if (!queue_head_ && !stopping_.load() &&
        timeout > std::chrono::steady_clock::duration::zero()) {
        queue_cv_.wait_for(lk, timeout, [&] {
            return queue_head_ != nullptr || stopping_.load() || maintenance_requested_.load();
        });
    }
    maintenance_requested_.store(false);
    if (!queue_head_) return nullptr;
    ServerJob * job = queue_head_;
    queue_head_ = job->next;
    if (!queue_head_) queue_tail_ = nullptr;
    job->next = nullptr;
    return job;
}

// ─── HTTP I/O ───────────────────────────────────────────────────────────

bool HttpServer::send_all(SocketHandle fd, const void * data, size_t len) {
    return http_transport::write_all(fd, data, len);
}

bool HttpServer::send_job_bytes(
        ServerJob * job, const void * data, size_t len) {
    std::lock_guard<std::mutex> lock(job->write_mu);
    if (job->client_disconnected.load(std::memory_order_acquire)) {
        return false;
    }
    // A heartbeat may have made a short write on the previous monitor tick.
    // Finish that comment before writing an SSE data frame so their bytes
    // cannot be interleaved on the stream.
    if (job->heartbeat_offset > 0) {
        constexpr size_t heartbeat_size = sizeof(kSseHeartbeat) - 1;
        if (!send_all(job->fd, kSseHeartbeat + job->heartbeat_offset,
                      heartbeat_size - job->heartbeat_offset)) {
            job->heartbeat_offset = 0;
            job->client_disconnected.store(true, std::memory_order_release);
            return false;
        }
        job->heartbeat_offset = 0;
    }
    if (!send_all(job->fd, data, len)) {
        job->client_disconnected.store(true, std::memory_order_release);
        return false;
    }
    job->last_stream_write = std::chrono::steady_clock::now();
    return true;
}

void HttpServer::start_job_stream(ServerJob * job) {
    std::lock_guard<std::mutex> lock(job->write_mu);
    if (job->client_disconnected.load(std::memory_order_acquire)) return;
    job->stream_ready = true;
    job->heartbeat_offset = 0;
    job->last_stream_write = std::chrono::steady_clock::now();
}

void HttpServer::stop_job_stream(
        ServerJob * job, ClientSendBuffer * pending_output) {
    std::lock_guard<std::mutex> lock(job->write_mu);
    job->stream_ready = false;
    if (pending_output && job->heartbeat_offset > 0) {
        constexpr size_t heartbeat_size = sizeof(kSseHeartbeat) - 1;
        pending_output->append(std::string_view(
            kSseHeartbeat + job->heartbeat_offset,
            heartbeat_size - job->heartbeat_offset));
        job->heartbeat_offset = 0;
    }
}

void HttpServer::maybe_send_job_heartbeat(
        ServerJob * job, bool peer_read_closed) {
    std::lock_guard<std::mutex> lock(job->write_mu);
    if (!job->stream_ready ||
        job->client_disconnected.load(std::memory_order_acquire)) {
        return;
    }
    const auto now = std::chrono::steady_clock::now();
    const auto heartbeat_interval =
        peer_read_closed ? kReadClosedProbeInterval : kSseHeartbeatInterval;
    if (now - job->last_stream_write < heartbeat_interval) {
        return;
    }

    // The scheduler also takes write_mu when it switches from prefill
    // heartbeats to buffered token output.  Never hold that shared mutex
    // across send_all()'s 30-second stall window.
    const auto result = http_detail::try_send_sse_heartbeat(
        job->fd, job->heartbeat_offset);
    if (result == http_detail::HeartbeatSendResult::Disconnected) {
        job->client_disconnected.store(true, std::memory_order_release);
        return;
    }
    if (result == http_detail::HeartbeatSendResult::Retry) return;
    job->last_stream_write = now;
}

std::string HttpServer::format_http_response(
        int status, const std::string & content_type,
        const std::string & body) {
    const char * reason = "Status";
    switch (status) {
        case 200: reason = "OK"; break;
        case 202: reason = "Accepted"; break;
        case 403: reason = "Forbidden"; break;
        case 409: reason = "Conflict"; break;
        case 408: reason = "Request Timeout"; break;
        case 429: reason = "Too Many Requests"; break;
        case 501: reason = "Not Implemented"; break;
        case 204: reason = "No Content"; break;
        case 400: reason = "Bad Request"; break;
        case 404: reason = "Not Found"; break;
        case 405: reason = "Method Not Allowed"; break;
        case 413: reason = "Payload Too Large"; break;
        case 500: reason = "Internal Server Error"; break;
        case 503: reason = "Service Unavailable"; break;
    }
    std::string header = "HTTP/1.1 " + std::to_string(status) + " " + reason + "\r\n";
    if (config_.enable_cors) {
        header += "Access-Control-Allow-Origin: *\r\n"
                  "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                  "Access-Control-Allow-Headers: *\r\n";
    }
    if (!content_type.empty()) {
        header += "Content-Type: " + content_type + "\r\n";
    }
    header += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    header += "Connection: close\r\n\r\n";
    header += body;
    return header;
}

bool HttpServer::send_response(
        SocketHandle fd, int status, const std::string & content_type,
        const std::string & body) {
    const std::string payload =
        format_http_response(status, content_type, body);
    if (status == 503 && stopping_.load()) {
        // Reject unstarted requests without delaying shutdown for a stalled
        // reader. Active native requests keep the normal send/drain path;
        // the socket closes when its handler returns.
        sock_set_nonblock(fd);
        ClientSendBuffer pending;
        pending.append(payload);
        return pending.flush(fd) && pending.empty();
    }
    return send_all(fd, payload.data(), payload.size());
}

bool HttpServer::send_error(
        SocketHandle fd, int status, const std::string & message) {
    json err = {{"error", {{"message", message}, {"type", http_error_type(status)}}}};
    return send_response(fd, status, "application/json", err.dump() + "\n");
}

bool HttpServer::send_sse_headers(ServerJob * job) {
    std::string header = "HTTP/1.1 200 OK\r\n";
    if (config_.enable_cors) {
        header += "Access-Control-Allow-Origin: *\r\n";
    }
    header += "Content-Type: text/event-stream\r\n"
              "Cache-Control: no-cache\r\n"
              "Connection: keep-alive\r\n\r\n";
    const bool sent = send_job_bytes(job, header.data(), header.size());
    if (sent) job->response_state = ServerJob::ResponseState::Streaming;
    return sent;
}

}  // namespace luce::common
