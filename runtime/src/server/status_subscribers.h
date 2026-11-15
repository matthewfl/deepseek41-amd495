#pragma once

#include "client_send_buffer.h"
#include <mutex>
#include <vector>
#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace luce::common {

// Owns dashboard sockets after the HTTP handler transfers them. Publishing
// never waits for a reader: bounded buffers preserve frame boundaries, and a
// stalled or over-budget subscriber is closed. Generation responses use their
// own request transport and are independent of these best-effort observers.
class StatusSubscribers {
public:
    ~StatusSubscribers() { clear(); }
    StatusSubscribers() = default;
    StatusSubscribers(const StatusSubscribers &) = delete;
    StatusSubscribers & operator=(const StatusSubscribers &) = delete;

    bool empty() const {
        std::lock_guard<std::mutex> lock(mu_);
        return clients_.empty();
    }
    void adopt(SocketHandle fd) {
        std::lock_guard<std::mutex> lock(mu_);
        if (clients_.size() >= 32) { close_socket(fd); return; }
        clients_.push_back({fd, {}});
        clients_.back().pending.mark_progress(std::chrono::steady_clock::now());
    }
    void publish(std::string_view event) {
        std::lock_guard<std::mutex> lock(mu_);
        const auto now = std::chrono::steady_clock::now();
        for (auto it = clients_.begin(); it != clients_.end();) {
            if (it->pending.pending() + event.size() > kPendingLimit) {
                close_socket(it->fd);
                it = clients_.erase(it);
                continue;
            }
            it->pending.append(event);
            if (!it->pending.flush(it->fd) ||
                it->pending.should_drop(now, std::chrono::seconds(30), kPendingLimit)) {
                close_socket(it->fd);
                it = clients_.erase(it);
            } else ++it;
        }
    }
    void clear() {
        std::lock_guard<std::mutex> lock(mu_);
        for (const auto &client : clients_) close_socket(client.fd);
        clients_.clear();
    }
private:
    static void close_socket(SocketHandle fd) {
#if defined(_WIN32)
        closesocket(fd);
#else
        ::close(fd);
#endif
    }
    static constexpr size_t kPendingLimit = 256u << 10;
    struct Client { SocketHandle fd; ClientSendBuffer pending; };
    mutable std::mutex mu_;
    std::vector<Client> clients_;
};

} // namespace luce::common
