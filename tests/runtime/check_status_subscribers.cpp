#include "server/status_subscribers.h"
#include <cassert>
#include <chrono>
#include <fcntl.h>
#include <string>
#include <sys/socket.h>
#include <unistd.h>

using luce::common::StatusSubscribers;

int main() {
    int pair[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
    for (int fd : pair) assert(fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) | O_NONBLOCK) == 0);
    int tiny = 4096;
    assert(setsockopt(pair[0], SOL_SOCKET, SO_SNDBUF, &tiny, sizeof(tiny)) == 0);
    StatusSubscribers clients;
    clients.adopt(pair[0]);
    const std::string event(64 * 1024, 'a');
    const auto started = std::chrono::steady_clock::now();
    clients.publish(event); // Reader has not consumed anything: must not wait.
    assert(std::chrono::steady_clock::now() - started < std::chrono::seconds(1));
    assert(!clients.empty());
    std::string received;
    for (int i = 0; i < 100 && received.size() < event.size(); ++i) {
        char bytes[8192];
        for (ssize_t n; (n = recv(pair[1], bytes, sizeof(bytes), 0)) > 0;)
            received.append(bytes, size_t(n));
        clients.publish("");
    }
    assert(received == event); // No truncated/interleaved SSE frame.
    clients.publish(std::string(300 * 1024, 'b'));
    assert(clients.empty()); // Bounded retained output.
    close(pair[1]);

    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
    assert(fcntl(pair[0], F_SETFL, O_NONBLOCK) == 0);
    clients.adopt(pair[0]);
    close(pair[1]);
    clients.publish(":heartbeat\n\n");
    assert(clients.empty());
}
