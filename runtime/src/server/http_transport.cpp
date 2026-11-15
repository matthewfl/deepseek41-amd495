#include "http_transport.h"
#include "http_framing.h"

#include <algorithm>
#include <cerrno>
#include <limits>
#if defined(_WIN32)
#include <winsock2.h>
#define poll WSAPoll
#else
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#endif

namespace luce::common::http_transport {
namespace {
bool nonblocking(SocketHandle fd) {
#if defined(_WIN32)
    u_long mode = 1;
    return ioctlsocket(fd, FIONBIO, &mode) == 0;
#else
    const int flags = fcntl(fd, F_GETFL, 0);
    return flags >= 0 && fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
#endif
}
bool transient_error() {
#if defined(_WIN32)
    const auto error = WSAGetLastError();
    return error == WSAEWOULDBLOCK || error == WSAEINTR;
#else
    return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR;
#endif
}
int wait_ms(std::chrono::steady_clock::time_point deadline) {
    const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
        deadline - std::chrono::steady_clock::now()).count();
    return int(std::clamp<int64_t>(left, 0, 50));
}
}

ReadResult read_request(SocketHandle fd, Request &out, const std::atomic<bool> &stopping,
                        std::chrono::milliseconds timeout) {
    if (!nonblocking(fd)) return ReadResult::IoError;
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    ReadResult result = ReadResult::IoError;
    auto receive = [&](char *data, size_t size) -> int {
        while (!stopping.load(std::memory_order_relaxed)) {
            const int wait = wait_ms(deadline);
            if (!wait) { result = ReadResult::TimedOut; return -1; }
            pollfd pfd{fd, POLLIN, 0};
            const int ready = poll(&pfd, 1, wait);
            if (ready < 0) { if (transient_error()) continue; return -1; }
            if (pfd.revents & (POLLERR | POLLNVAL)) return -1;
            if (!ready) continue;
            const auto n = recv(fd, data, int(size), 0);
            if (n < 0) { if (transient_error()) continue; return -1; }
            if (n == 0) result = ReadResult::Disconnected;
            return int(n);
        }
        result = ReadResult::Stopping;
        return -1;
    };
    std::string bytes;
    bytes.reserve(8192);
    char chunk[4096];
    size_t header_end = std::string::npos;
    while (header_end == std::string::npos && bytes.size() < 65536) {
        const int count = receive(chunk, sizeof(chunk));
        if (count <= 0) return result;
        const size_t previous = bytes.size();
        bytes.append(chunk, size_t(count));
        // Only scan the newly received range plus a delimiter's overlap.
        for (size_t i = previous > 3 ? previous - 3 : 0; i + 1 < bytes.size(); ++i) {
            if (bytes.compare(i, 2, "\n\n") == 0) { header_end = i + 2; break; }
            if (i + 3 < bytes.size() && bytes.compare(i, 4, "\r\n\r\n") == 0) {
                header_end = i + 4; break;
            }
        }
    }
    if (header_end == std::string::npos || header_end > 65536) return ReadResult::Invalid;
    const auto line_end = bytes.find('\n');
    const auto first_space = bytes.find(' ');
    const auto second_space = first_space == std::string::npos ? first_space : bytes.find(' ', first_space + 1);
    if (line_end == std::string::npos || first_space >= line_end || second_space >= line_end ||
        first_space == 0 || second_space == first_space + 1) return ReadResult::Invalid;
    out.method = bytes.substr(0, first_space);
    out.path = bytes.substr(first_space + 1, second_space - first_space - 1);
    out.query.clear();
    const auto query = out.path.find('?');
    if (query != std::string::npos) { out.query = out.path.substr(query + 1); out.path.resize(query); }
    size_t content_length = 0;
    if (!http_detail::request_content_length(std::string_view(bytes.data(), header_end), content_length))
        return ReadResult::Invalid;
    while (bytes.size() < header_end + content_length) {
        const int count = receive(chunk, sizeof(chunk));
        if (count <= 0) return result;
        bytes.append(chunk, size_t(count));
    }
    out.body = bytes.substr(header_end, content_length);
    return ReadResult::Ok;
}

bool write_all(SocketHandle fd, const void *data, size_t size, std::chrono::milliseconds timeout) {
    if (!nonblocking(fd)) return false;
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    const auto *bytes = static_cast<const char *>(data);
    size_t sent = 0;
    while (sent < size) {
        const int wait = wait_ms(deadline);
        if (!wait) return false;
        pollfd pfd{fd, POLLOUT, 0};
        const int ready = poll(&pfd, 1, wait);
        if (ready < 0) { if (transient_error()) continue; return false; }
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return false;
        if (!ready) continue;
        const int chunk = int(std::min(size - sent, size_t(std::numeric_limits<int>::max())));
#if defined(MSG_NOSIGNAL)
        const auto count = send(fd, bytes + sent, chunk, MSG_NOSIGNAL);
#else
        const auto count = send(fd, bytes + sent, chunk, 0);
#endif
        if (count < 0) { if (transient_error()) continue; return false; }
        if (!count) return false;
        sent += size_t(count);
    }
    return true;
}
} // namespace luce::common::http_transport
