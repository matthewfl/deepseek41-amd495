#pragma once

#include "socket_handle.h"
#include <atomic>
#include <chrono>
#include <cstddef>
#include <string>

namespace luce::common::http_transport {
struct Request {
    std::string method, path, query, body;
};
enum class ReadResult { Ok, Invalid, Disconnected, Stopping, TimedOut, IoError };
// Limits are transport policy, independent of model/prefill duration. Tests
// may supply short deadlines without sleeping through production timeouts.
ReadResult read_request(SocketHandle, Request &, const std::atomic<bool> &stopping,
    std::chrono::milliseconds timeout = std::chrono::seconds(60));
bool write_all(SocketHandle, const void *, size_t,
    std::chrono::milliseconds timeout = std::chrono::seconds(30));
} // namespace luce::common::http_transport
