#pragma once
#include <memory>
#include <stdexcept>
#include <utility>
namespace luce::common {
// One activity generation spans an entire nonempty paged cohort. Slot
// admission/retirement does not repeatedly invalidate calibration snapshots.
// The execution owner supplies the actual idle check and GPU completion fence.
class AdaptivePagedActivity {
    std::shared_ptr<void> lease_;

  public:
    template <class Acquire> void ensure(Acquire &&acquire) {
        if (lease_)
            return;
        auto lease = acquire();
        if (!lease)
            throw std::logic_error("adaptive paged foreground activity unavailable");
        lease_ = std::move(lease);
    }
    template <class Fence> void release_if_idle(bool any_active, Fence &&fence) {
        if (!lease_ || any_active)
            return;
        fence(); // Dropping idle exclusion before GPU completion is forbidden.
        lease_.reset();
    }
    bool held() const noexcept { return bool(lease_); }
};
} // namespace luce::common
