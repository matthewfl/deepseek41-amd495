#include "deepseek4_cpu_roctx.h"
// Expert registry implementation: worker.
// Behavior moved from adaptive_mixed_registry.h without changing execution order.
#include "adaptive_mixed_registry.h"
#include "../common/native_payload_admission.h"

namespace luce::deepseek4 {

void AdaptiveMixedRegistry::release_on_worker(std::shared_ptr<Storage> value) {
    if (!value)
        return;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        releases_.push_back(std::move(value));
    }
    wake_.notify_one();
}

// Caller holds mutex_. READY payloads have never been exposed to GPU users;
// moving their ownership to the release queue avoids any HIP free under lock.
// A popped/in-flight load is deliberately absent from requests_: its worker
// keeps its reservation and retires the payload itself if pressure remains.
void AdaptiveMixedRegistry::cancel_pending_upgrades_locked(bool preserve_compact) {
    for(auto it=requests_.begin();it!=requests_.end();) {
        const auto key=it->key;
        if(preserve_compact && native_replacement_valid_locked(key,it->replacement)) {++it;continue;}
        retry_pending_.insert(key);
        it=requests_.erase(it);
        pending_reserved_-=version_bytes_;outstanding_.erase(key);
    }
    for (auto it = ready_.begin(); it != ready_.end();) {
        if (preserve_compact && (it->version.format == 16 ||
            native_replacement_valid_locked(it->key,it->native_replacement,true))) {
            ++it;
            continue;
        }
        const auto key = it->key;
        if (it->rollback_operation)
            for (auto &op : rollback_operations_)
                if (op.status.operation == it->rollback_operation) {
                    op.status.state = RollbackState::cancelled;
                    op.status.error = "pressure cancelled unpublished rollback";
                    if (op.intent) {
                        op.abort = true;
                        op.completion = RollbackState::cancelled;
                        op.status.state = RollbackState::persisting;
                    }
                }
        retry_pending_.insert(key);
        releases_.emplace_back();
        releases_.back() = std::move(it->version.storage);
        it = ready_.erase(it);
        outstanding_.erase(key);
    }
    if (!preserve_compact)
        compact_capacity_.clear();
}

void AdaptiveMixedRegistry::work() {
    worker_tid_.store(uint64_t(::syscall(SYS_gettid)), std::memory_order_relaxed);
    if (hipSetDevice(device_) != hipSuccess) {
        std::lock_guard<std::mutex> lock(mutex_);
        ++failures_;
        paused_ = true;
        return;
    }
    for (;;) {
        if(process_rollback_worker())continue;
        if(process_fast_worker())continue;
        Key key{};
        std::shared_ptr<Storage> release;
        bool do_load = false;
        uint64_t replacement_id=0;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            wake_.wait_for(lock, std::chrono::milliseconds(100), [&] {
                return stopping_ || !releases_.empty() || fast_work_due_locked() || (!requests_.empty() && (!paused_ || native_replacement_valid_locked(requests_.front().key,requests_.front().replacement)));
            });
            if (!releases_.empty()) {
                release = std::move(releases_.front());
                releases_.pop_front();
            } else if (stopping_)
                return;
            else if(!requests_.empty() && (!paused_ || native_replacement_valid_locked(requests_.front().key,requests_.front().replacement))) {
                key = requests_.front().key;
                replacement_id=requests_.front().replacement;
                requests_.pop_front();
                do_load = true;
                promotion_loading_.store(true);
            }
        }
        if (release) {
            const auto before = budget_.stats()[0];
            {
                common::DeepSeek4CpuRoctxRange range("ds4.expert.reclaim",
                    common::deepseek4_cpu_roctx_metadata(-1, -1, int64_t(release->charged_bytes())));
                release.reset();
            }
            const auto after = budget_.stats()[0];
            std::lock_guard<std::mutex> lock(mutex_);
            if (before > after)
                reclaimed_bytes_ += before - after;
            continue;
        } // Pinned unregistration never on inference owner.
        if (!do_load)
            continue;
        struct LoadingGuard {
            std::atomic<bool> &active;
            ~LoadingGuard() { active.store(false); }
        } loading_guard{promotion_loading_};
        bool reservation_held = true;
        try {
            const auto workspace_before = unallocated_execution_reserve();
            const auto sample = common::LinuxPressureProbe{}.sample();
            const uint64_t available = std::min(sample.available, sample.cgroup_headroom);
            const uint64_t reserve = host_reserve + future_resource_reserve() +
                std::max(workspace_before, unallocated_execution_reserve());
            const uint64_t room = available > reserve ? available - reserve : 0;
            {
                // Match notify_pressure/consume_pressure: registry -> budget.
                // Sampling can be slow; never restore an old limit after a
                // newer decision has installed its physical-only ceiling.
                std::lock_guard<std::mutex> lock(mutex_);
                const bool replacement=replacement_id && native_replacement_valid_locked(key,replacement_id) &&
                    pressure_sample_valid_ && common::native_replacement_sample_allowed(sample,pressure_sample_,host_reserve);
                // The freed victim pays this allocation. Never subtract the
                // mandatory reserve or treat sampled spare limits as credit.
                const uint64_t latest_reserve=host_reserve+future_resource_reserve()+
                    workspace_before;
                const uint64_t guarded_room=available>std::max(reserve,latest_reserve)
                    ?available-std::max(reserve,latest_reserve):0;
                const auto limit = common::native_request_payload_limit(replacement_id,
                    replacement, paused_, stopping_, hot_cap_.load(), budget_.stats()[0],
                    guarded_room, native_replacement_.ceiling());
                if (!limit)
                    throw CapacityDeferred("native admission paused after physical sample");
                budget_.set_limit(size_t(*limit));
                const auto admitted = budget_.stats();
                if (admitted[0] > admitted[1] || version_bytes_ > admitted[1] - admitted[0])
                    throw CapacityDeferred("native capacity deferred before opening source");
            }
            // No policy mutex is held across HIP allocation or file reads.
            // The actual admission point is Storage's budget.reserve(): a
            // pressure decision before it can still lower/deny the limit;
            // reservations admitted earlier remain charged until actual free.
            Version version;
            const auto load_started = std::chrono::steady_clock::now();
            {
                common::DeepSeek4CpuRoctxRange range("ds4.expert.native_load",
                    common::deepseek4_cpu_roctx_metadata(key.layer, key.expert, int64_t(version_bytes_)));
                version.storage = load_(key.layer, key.expert, budget_);
            }
            version.format = 4;
            for (int j = 0; j < 6; ++j)
                version.pointers[j] = reinterpret_cast<uintptr_t>(version.storage->projection(j));
            validate(version);
            const auto load_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - load_started).count());
            std::lock_guard<std::mutex> lock(mutex_);
            pending_reserved_ -= version_bytes_;
            reservation_held = false;
            loaded_bytes_ += version.storage->charged_bytes();
            layers_.at(key.layer)->usage[key.expert].promotion.loaded(
                load_ns, version.storage->charged_bytes());
            promotion_references_.observe_load(load_ns);
            retry_attempts_.erase(key);
            retry_until_.erase(key);
            const bool replacement_ready=replacement_id &&
                native_replacement_valid_locked(key,replacement_id) &&
                native_replacement_.loaded(replacement_id,reserve_only_replacement_.generation(),budget_.stats()[0],true,true,compact_capacity_.bytes!=0);
            if (!stopping_ && (replacement_id ? replacement_ready : !paused_) && ready_.size() < 8) {
                // Allocate before moving ownership: exhaustion must not destroy a
                // pinned storage temporary while the registry mutex is held.
                ready_.emplace_back();
                ready_.back().key = key;
                ready_.back().native_replacement=replacement_id;
                ready_.back().version = std::move(version);
            } else {
                if(replacement_id==native_replacement_.id())native_replacement_.cancel();
                outstanding_.erase(key);
                releases_.push_back(std::move(version.storage));
            }
        } catch (const std::bad_alloc &) {
            // Never retry through more metadata allocations after pool exhaustion.
            std::lock_guard<std::mutex> lock(mutex_);
            if(replacement_id==native_replacement_.id())native_replacement_.cancel();
            if (reservation_held)
                pending_reserved_ -= version_bytes_;
            outstanding_.erase(key);
            ++failures_;
            paused_ = true;
            metadata_failed_.store(true, std::memory_order_relaxed);
            std::fprintf(stderr, "[ds41-adaptive-worker] pinned owner metadata "
                                 "exhausted; baseline retained; restart runtime\n");
        } catch (const std::exception &error) {
            const bool capacity =
                dynamic_cast<const CapacityDeferred *>(&error) != nullptr ||
                dynamic_cast<const common::PinnedExpertBudget::CapacityDeferred *>(&error) !=
                    nullptr;
            if (!capacity)
                std::fprintf(stderr,
                             "[ds41-adaptive-worker] layer=%d expert=%d retained "
                             "baseline: %s\n",
                             key.layer, key.expert, error.what());
            std::lock_guard<std::mutex> lock(mutex_);
            if(replacement_id==native_replacement_.id())native_replacement_.cancel();
            if (reservation_held)
                pending_reserved_ -= version_bytes_;
            if (capacity)
                ++capacity_deferrals_;
            else
                ++failures_;
            outstanding_.erase(key);
            try {
                const unsigned attempt = ++retry_attempts_[key];
                const unsigned delay = std::min(60u, 2u << std::min(attempt - 1, 5u));
                retry_until_[key] = std::chrono::steady_clock::now() +
                                    (capacity ? std::chrono::milliseconds(10)
                                              : std::chrono::milliseconds(1000 * delay));
                retry_pending_.insert(key);
            } catch (const std::bad_alloc &) {
                paused_ = true;
                metadata_failed_.store(true, std::memory_order_relaxed);
                std::fprintf(stderr, "[ds41-adaptive-worker] pinned retry metadata "
                                     "exhausted; baseline retained; restart runtime\n");
            }
        }
    }
}

} // namespace luce::deepseek4
