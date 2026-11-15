#include "server/http_transport.h"
#include <cassert>
#include <future>
#include <sys/socket.h>
#include <unistd.h>

using namespace luce::common::http_transport;
using namespace std::chrono_literals;

int main() {
    std::atomic<bool> stopping{false};
    int pair[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
    Request request;
    // Fragment every delimiter byte. Reading must preserve overlap without
    // repeatedly scanning all earlier headers.
    auto reader = std::async(std::launch::async, [&] { return read_request(pair[0], request, stopping, 1s); });
    const std::string wire = "POST /test?x=1 HTTP/1.1\r\nContent-Length: 4\r\nX-Large: " +
        std::string(20000, 'a') + "\r\n\r\nbody";
    for (char c : wire) assert(send(pair[1], &c, 1, MSG_NOSIGNAL) == 1);
    assert(reader.get() == ReadResult::Ok);
    assert(request.method == "POST" && request.path == "/test" && request.query == "x=1" && request.body == "body");
    close(pair[0]); close(pair[1]);

    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
    const auto before = std::chrono::steady_clock::now();
    assert(read_request(pair[0], request, stopping, 30ms) == ReadResult::TimedOut);
    assert(std::chrono::steady_clock::now() - before < 1s);
    stopping = true;
    assert(read_request(pair[0], request, stopping, 1s) == ReadResult::Stopping);
    stopping = false;
    close(pair[1]);
    assert(read_request(pair[0], request, stopping, 1s) == ReadResult::Disconnected);
    close(pair[0]);

    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
    const std::string invalid = "POST / HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 1\r\n\r\nx";
    assert(send(pair[1], invalid.data(), invalid.size(), MSG_NOSIGNAL) == ssize_t(invalid.size()));
    assert(read_request(pair[0], request, stopping, 1s) == ReadResult::Invalid);
    close(pair[0]); close(pair[1]);

    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, pair) == 0);
    int tiny = 4096;
    assert(setsockopt(pair[0], SOL_SOCKET, SO_SNDBUF, &tiny, sizeof(tiny)) == 0);
    const std::string output(1024 * 1024, 'x');
    const auto started = std::chrono::steady_clock::now();
    assert(!write_all(pair[0], output.data(), output.size(), 30ms));
    assert(std::chrono::steady_clock::now() - started < 1s);
    close(pair[0]); close(pair[1]);
}
