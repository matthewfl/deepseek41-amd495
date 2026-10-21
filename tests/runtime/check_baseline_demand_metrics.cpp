#include "common/baseline_catalog.h"
#include <cassert>
#include <future>
#include <iostream>
using namespace luce::common;
struct Group {
    bool resident() const { return true; }
    size_t charged_bytes() const { return 64; }
    std::shared_ptr<std::atomic<bool>> health_probe() const {
        return std::make_shared<std::atomic<bool>>(true);
    }
};
template <class F> void await(F predicate) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!predicate()) {
        assert(std::chrono::steady_clock::now() < end);
        std::this_thread::yield();
    }
}
int main() {
    std::mutex mutex;
    std::condition_variable cv;
    size_t entered = 0, released = 0;
    auto load = [&](int, size_t group) {
        std::unique_lock<std::mutex> lock(mutex);
        entered = group;
        cv.notify_all();
        cv.wait(lock, [&] { return released >= group; });
        return std::make_shared<Group>();
    };
    auto catalog = BaselineCatalog<Group>::create_pinned(PinnedOwnerPool::create(), load);
    catalog->adopt(0, 0, std::make_shared<Group>());
    for (size_t i = 1; i <= 3; ++i)
        catalog->adopt_missing(0, i, 64);
    catalog->start();
    auto resident = catalog->acquire_groups({{0, 0}, {0, 0}});
    assert(resident[0] == resident[1]);
    assert(catalog->poll_status().demand_wait_count == 0);
    auto waiter = std::async(std::launch::async, [&] { return catalog->acquire_groups({{0, 1}}); });
    await([&] { return catalog->poll_status().demand_wait_count == 1; });
    {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] { return entered == 1; });
        released = 1;
    }
    cv.notify_all();
    assert(waiter.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
    auto leases = waiter.get();
    auto status = catalog->poll_status();
    assert(status.demand_wait_ns > 0 && status.demand_loaded_groups == 1 &&
           status.demand_loaded_bytes == 64);
    const auto first_ns = status.demand_wait_ns;
    auto same = catalog->acquire_groups({{0, 1}});
    assert(catalog->poll_status().demand_wait_count == 1);
    std::atomic<bool> cancel{false};
    auto cancelled = std::async(std::launch::async, [&] {
        try {
            catalog->acquire_groups({{0, 2}}, [&] { return cancel.load(); });
        } catch (const std::runtime_error &) {
            return true;
        }
        return false;
    });
    await([&] { return catalog->poll_status().demand_wait_count == 2; });
    {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] { return entered == 2; });
    }
    cancel = true;
    assert(cancelled.wait_for(std::chrono::seconds(3)) == std::future_status::ready);
    assert(cancelled.get());
    assert(catalog->poll_status().demand_wait_ns > first_ns);
    {
        std::lock_guard<std::mutex> lock(mutex);
        released = 3;
    }
    cv.notify_all();
    await([&] { return catalog->poll_status().demand_loaded_groups == 2; });
    catalog->set_recovery_allowed(true);
    await([&] { return catalog->poll_status().missing_groups == 0; });
    status = catalog->poll_status();
    assert(status.reloaded_bytes == 192); // Includes quiet background group3.
    assert(status.demand_loaded_groups == 2 && status.demand_loaded_bytes == 128);
    assert(status.demand_wait_count == 2);
    catalog->shutdown();
    std::cout << "PASS catalog demand waits, resident fast path, cancelled wait and background "
                 "distinction\n";
}
