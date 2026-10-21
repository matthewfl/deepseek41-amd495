#include "server/http_framing.h"
#include <cassert>
#include <string>

int main() {
    using luce::common::http_detail::request_content_length;
    auto check = [](const std::string & fields, bool expected, size_t bytes = 0) {
        size_t length = 777;
        assert(request_content_length("POST /v1/completions HTTP/1.1\r\n" +
               fields + "\r\n", length) == expected);
        if (expected) assert(length == bytes);
    };
    check("Host: localhost\r\n", true);
    check("cOnTeNt-LeNgTh:\t 12 \t\r\n", true, 12);
    check("Content-Length: 0\r\n", true);
    check("Content-Length: 67108864\r\n", true, 67108864);
    for (const auto * value : {"", "-1", "+1", "12junk", "1, 1", "67108865",
                              "999999999999999999999999999999"}) {
        check(std::string("Content-Length: ") + value + "\r\n", false);
    }
    check("Content-Length: 1\r\nContent-Length: 1\r\n", false);
    check("Content-Length: 1\r\nContent-Length: 2\r\n", false);
    check("Transfer-Encoding: chunked\r\n", false);
    check("Transfer-Encoding: identity\r\nContent-Length: 1\r\n", false);
    check("X-Foo: content-length: 100\r\n", true);
    check(" Content-Length: 1\r\n", false);
    check("Content-Length : 1\r\n", false);
    check("HeaderWithoutColon\r\n", false);
}
