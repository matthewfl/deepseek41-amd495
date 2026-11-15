// Loopback-only bounded expert control plane. Numerical work stays on the
// existing execution owner; this handler only observes or queues operations.
#include "http_server.h"
#include <climits>
#include <cstring>
#if !defined(_WIN32)
#include <arpa/inet.h>
#include <sys/socket.h>
#endif

namespace luce::common {
namespace {
bool admin_peer_is_loopback(SocketHandle fd) {
    sockaddr_storage peer{};
#if defined(_WIN32)
    int length = sizeof(peer);
#else
    socklen_t length = sizeof(peer);
#endif
    if (getpeername(fd, reinterpret_cast<sockaddr *>(&peer), &length) != 0) return false;
    if (peer.ss_family == AF_INET) {
        const auto address = ntohl(reinterpret_cast<const sockaddr_in *>(&peer)->sin_addr.s_addr);
        return (address >> 24) == 127;
    }
    if (peer.ss_family == AF_INET6) {
        const auto & address = reinterpret_cast<const sockaddr_in6 *>(&peer)->sin6_addr;
        static const unsigned char loopback[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1};
        if (std::memcmp(&address, loopback, 16) == 0) return true;
        const auto * bytes = reinterpret_cast<const unsigned char *>(&address);
        static const unsigned char mapped_prefix[12] = {0,0,0,0,0,0,0,0,0,0,255,255};
        return std::memcmp(bytes, mapped_prefix, 12) == 0 && bytes[12] == 127;
    }
    return false;
}
const char * rollback_state_name(deepseek4::RollbackState state) {
    using State = deepseek4::RollbackState;
    switch (state) {
        case State::queued: return "queued";
        case State::loading: return "loading";
        case State::capacity_deferred: return "capacity_deferred";
        case State::ready: return "ready";
        case State::persisting: return "persisting";
        case State::published: return "published";
        case State::cancelled: return "cancelled";
        case State::stale: return "stale";
        case State::failed: return "failed";
    }
    return "failed";
}
json rollback_status_json(const deepseek4::RollbackStatus & status) {
    return {{"operation", status.operation}, {"layer", status.layer}, {"expert", status.expert},
            {"expected_version", status.expected_version}, {"state", rollback_state_name(status.state)},
            {"target_id", status.target_id}, {"error", status.error}};
}
uint64_t admin_decimal(std::string_view text) {
    if (text.empty()) throw std::invalid_argument("missing numeric identifier");
    uint64_t value = 0;
    for (const char c : text) {
        if (c < '0' || c > '9' || value > (UINT64_MAX - unsigned(c - '0')) / 10)
            throw std::invalid_argument("invalid numeric identifier");
        value = value * 10 + unsigned(c - '0');
    }
    return value;
}
} // namespace

bool HttpServer::handle_expert_admin(SocketHandle fd, const HttpRequest & hr) {
    if (hr.path == "/admin/experts" || hr.path.rfind("/admin/experts/", 0) == 0) {
        // Authentication is the actual TCP peer. Forwarded headers and Host
        // never grant administrative access to a remotely connected caller.
        if (!admin_peer_is_loopback(fd)) {
            send_error(fd, 403, "expert administration requires a loopback peer");
            return true;
        }
        try {
            if (hr.path == "/admin/experts/usage" && hr.method == "GET") {
                // The backend releases its registry lock before formatting or
                // network IO. All counters come from completed journal copies.
                const auto snapshot = backend_.expert_usage_snapshot();
                json entries = json::array();
                for (const auto & entry : snapshot.entries) {
                    entries.push_back({{"layer", entry.layer}, {"expert", entry.expert},
                        {"total", entry.total}, {"native", entry.native},
                        {"frequency", entry.frequency}, {"last_window", entry.last_window},
                        {"observed_format", entry.observed_format},
                        {"observed_version", entry.observed_version}});
                }
                json body = {{"scope", "committed_journal_snapshot"},
                    {"native_counter", "exact_committed_native_fp4"},
                    {"sequence", snapshot.sequence}, {"age_ms", snapshot.age_ms},
                    {"entries", std::move(entries)}};
                send_response(fd, 200, "application/json", body.dump() + "\n");
            } else if (hr.path == "/admin/experts/rollback" && hr.method == "POST") {
                const auto body = json::parse(hr.body);
                if (!body.is_object() || body.size() != 3 || !body.contains("layer") ||
                    !body.contains("expert") || !body.contains("expected_version"))
                    throw std::invalid_argument("expected layer, expert and expected_version only");
                const auto integer = [&](const char * key, uint64_t maximum) {
                    const auto & value = body.at(key);
                    if (!value.is_number_integer() || (value.is_number_integer() &&
                        !value.is_number_unsigned() && value.get<int64_t>() < 0))
                        throw std::invalid_argument(std::string("invalid ") + key);
                    const auto number = value.get<uint64_t>();
                    if (number > maximum) throw std::invalid_argument(std::string("invalid ") + key);
                    return number;
                };
                const int layer = int(integer("layer", INT_MAX));
                const int expert = int(integer("expert", INT_MAX));
                const auto version = integer("expected_version", UINT64_MAX);
                const auto status = backend_.request_expert_rollback(layer, expert, version);
                const bool stale = status.state == deepseek4::RollbackState::stale;
                if (!stale) {
                    maintenance_requested_.store(true);
                    queue_cv_.notify_one();
                }
                send_response(fd, stale ? 409 : 202, "application/json", rollback_status_json(status).dump() + "\n");
            } else if (hr.method == "GET" && hr.path.rfind("/admin/experts/rollback/", 0) == 0) {
                const auto operation = admin_decimal(std::string_view(hr.path).substr(24));
                if (!operation) throw std::invalid_argument("operation must be nonzero");
                const auto status = backend_.expert_rollback_status(operation);
                if (status) send_response(fd, 200, "application/json", rollback_status_json(*status).dump() + "\n");
                else send_error(fd, 404, "unknown rollback operation");
            } else if (hr.method == "GET") {
                const auto suffix = std::string_view(hr.path).substr(std::min(hr.path.size(), size_t(15)));
                const auto separator = suffix.find('/');
                if (separator == std::string_view::npos) throw std::invalid_argument("expected /admin/experts/{layer}/{expert}");
                const auto layer = admin_decimal(suffix.substr(0, separator));
                const auto expert = admin_decimal(suffix.substr(separator + 1));
                if (layer > INT_MAX || expert > INT_MAX) throw std::invalid_argument("expert index overflow");
                const auto info = backend_.expert_rollback_info(int(layer), int(expert));
                json body = {{"layer", layer}, {"expert", expert}, {"version", info.version},
                    {"rollback_available", info.rollback_available}, {"current_id", info.current_id},
                    {"previous_id", info.previous_id}};
                if (info.promotion_policy) {
                    const auto &policy = *info.promotion_policy;
                    body["promotion_policy"] = {{"frequency", policy.frequency},
                        {"score", policy.score}, {"last_window", policy.last_window},
                        {"error_version", policy.error_version},
                        {"compact_error", policy.compact_error ? json(*policy.compact_error) : json(nullptr)},
                        {"native_load_ns", policy.load_ns}, {"native_load_bytes", policy.load_bytes},
                        {"error_reference", policy.error_reference},
                        {"load_reference_ns", policy.load_reference_ns}};
                } else body["promotion_policy"] = nullptr;
                if (info.rollback_recovery) {
                    const auto &recovery = *info.rollback_recovery;
                    body["rollback_recovery"] = {{"source_identity", recovery.source_identity},
                        {"selected_id", recovery.selected_id}, {"quarantined_id", recovery.quarantined_id},
                        {"committed", recovery.committed},
                        {"selected_matches_current", recovery.selected_matches_current},
                        {"selected_was_current_at_discovery", recovery.selected_was_current_at_discovery},
                        {"observed_version", recovery.observed_version},
                        {"discovery_skips", recovery.discovery_skips}};
                } else {
                    body["rollback_recovery"] = nullptr;
                }
                send_response(fd, 200, "application/json", body.dump() + "\n");
            } else send_error(fd, 405, "unsupported expert administration method");
        } catch (const ExpertRollbackUnsupported & error) { send_error(fd, 501, error.what()); }
          catch (const deepseek4::RollbackQueueFull & error) { send_error(fd, 429, error.what()); }
          catch (const json::exception & error) { send_error(fd, 400, error.what()); }
          catch (const std::invalid_argument & error) { send_error(fd, 400, error.what()); }
          catch (const std::logic_error & error) { send_error(fd, 503, error.what()); }
          catch (const std::exception & error) { send_error(fd, 500, error.what()); }
        return true;
    }

    return false;
}
} // namespace luce::common
