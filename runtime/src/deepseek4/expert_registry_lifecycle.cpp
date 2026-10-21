// Expert registry implementation: lifecycle.
#include "adaptive_mixed_registry.h"

namespace luce::deepseek4 {

void AdaptiveMixedRegistry::shutdown_maintenance() noexcept {
    std::lock_guard<std::mutex> shutdown_lock(shutdown_mutex_);
    if (shutdown_complete_)
        return;
    maintenance_state_->stopping.store(true, std::memory_order_release);
    maintenance_state_->generation.fetch_add(1, std::memory_order_acq_rel);
    if (monitor_)
        monitor_->stop();
    auto sampler =
        std::atomic_exchange(&sample_worker_, std::shared_ptr<maintenance::SampleWorker>{});
    if (sampler)
        sampler->shutdown();
    sampler.reset();
    if (coverage_worker_.joinable())
        coverage_worker_.join();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
    }
    wake_.notify_all();
    if (worker_.joinable())
        worker_.join();
    // Callback owners retain sampled/source metadata. Retire them while the
    // admitted workspace provider still exists, after both workers have joined.
    decltype(rollback_loader_) retired_rollback_loader;
    decltype(rollback_writer_) retired_rollback_writer;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        retired_rollback_loader = std::move(rollback_loader_);
        retired_rollback_writer = std::move(rollback_writer_);
        for (auto &op : rollback_operations_)
            if (op.status.operation && op.status.state != RollbackState::published &&
                op.status.state != RollbackState::stale && op.status.state != RollbackState::failed)
                op.status.state = RollbackState::cancelled;
    }
    retired_rollback_loader = {};
    retired_rollback_writer = {};
    (void)hipEventSynchronize(last_use_);
    (void)hipEventSynchronize(sampled_);
    for (auto &retired : retired_)
        (void)hipEventSynchronize(retired.event);
    // This also covers prefill/snapshot streams absent from q1's last_use_.
    int previous = device_;
    (void)hipGetDevice(&previous);
    (void)hipSetDevice(device_);
    (void)hipDeviceSynchronize();
    (void)hipSetDevice(previous);
    if (owner_freeze_)
        release_owner_freeze(owner_freeze_);
    global_quality_previous_ = {};
    global_quality_canonical_lease_.reset();
    global_quality_retained_bytes_ = 0;
    global_quality_pending_ = {};
    if (auto catalog = std::atomic_load(&baseline_catalog_))
        catalog->shutdown();
    shutdown_complete_ = true;
}

AdaptiveMixedRegistry::~AdaptiveMixedRegistry() {
    shutdown_maintenance();
    for (auto &retired : retired_) {
        (void)hipEventSynchronize(retired.event);
        (void)hipEventDestroy(retired.event);
    }
    (void)hipEventDestroy(last_use_);
    (void)hipEventDestroy(sampled_);
    if (snapshot_)
        (void)hipHostFree(snapshot_);
    // Shutdown may synchronously destroy active storage; inference has retired.
}

} // namespace luce::deepseek4
