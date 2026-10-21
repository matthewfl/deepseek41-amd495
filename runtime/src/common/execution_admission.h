// Temporary execution-scope admission, shared by nested restore/generate calls.
// This is not sequence state: the weak lease expires when the outermost call
// finishes. A pressure wait must never hold a foreground drain-blocking lease.
#pragma once
#include <memory>
#include <stdexcept>
#include <thread>

namespace luce::common {
class ExecutionAdmission {
    std::weak_ptr<void> active_;
    std::thread::id owner_;
public:
    // Called by the serialized execution owner only, never HTTP reader threads.
    template<class Wait, class Guard, class Ready>
    std::shared_ptr<void> acquire(Wait &&wait, Guard &&guard, Ready &&ready) {
        if (auto active = active_.lock()) {
            if (owner_ != std::this_thread::get_id())
                throw std::logic_error("concurrent execution admission owner");
            return active;
        }
        for (;;) {
            wait();
            auto activity = guard();
            if (!ready())
                continue; // activity is destroyed before the next wait.
            owner_ = std::this_thread::get_id();
            active_ = activity;
            return activity;
        }
    }
};
} // namespace luce::common
