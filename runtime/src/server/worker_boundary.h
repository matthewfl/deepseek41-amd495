#pragma once

#include <cstdio>
#include <exception>

namespace luce::common {

// A failed background operation must still return to its owner so completion,
// accounting and waiter notifications follow the same path as a successful task.
// Logging deliberately avoids allocation, including for std::bad_alloc.
template <typename Work>
bool run_worker_task(const char * name, Work && work) noexcept {
    try {
        work();
        return true;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "[server] %s failed: %s\n", name, error.what());
    } catch (...) {
        std::fprintf(stderr, "[server] %s failed: unknown exception\n", name);
    }
    return false;
}


} // namespace luce::common
