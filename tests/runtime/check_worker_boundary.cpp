#include "server/worker_boundary.h"
#include "server/response_error.h"

#include <atomic>
#include <cassert>
#include <cstring>
#include <new>
#include <stdexcept>
#include <thread>

using namespace luce::common;

int main() {
    // A disk-reader failure must publish completion rather than terminate its
    // thread or strand a waiter. Exercise both typed and foreign exceptions.
    for (int mode = 0; mode < 3; ++mode) {
        std::atomic<bool> done{false};
        bool succeeded = true;
        std::thread reader([&] {
            succeeded = run_worker_task("injected reader", [&] {
                if (mode == 0) throw std::runtime_error("read failed");
                if (mode == 1) throw std::bad_alloc();
                throw 7;
            });
            done.store(true, std::memory_order_release);
        });
        reader.join();
        assert(done.load(std::memory_order_acquire));
        assert(!succeeded);
    }
    // Failure of one queued write/preparation must not prevent the next job.
    int executed = 0;
    for (int job = 0; job < 4; ++job) {
        run_worker_task("injected queue", [&] {
            if (job % 2 == 0) throw std::runtime_error("job failed");
            ++executed;
        });
    }
    assert(executed == 2);
    assert(std::strcmp(http_error_type(400), "invalid_request_error") == 0);
    assert(std::strcmp(http_error_type(500), "server_error") == 0);
    assert(std::strcmp(http_error_type(503), "service_unavailable") == 0);
}
