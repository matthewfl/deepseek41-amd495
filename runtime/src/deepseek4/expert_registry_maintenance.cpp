// Expert registry implementation: maintenance.
#include "adaptive_mixed_registry.h"

namespace luce::deepseek4 {

AdaptiveMixedRegistry::MaintenanceSnapshot AdaptiveMixedRegistry::maintenance_snapshot() const {
    MaintenanceSnapshot result;
    {
        std::lock_guard<std::mutex> lock(metrics_mutex_);
        result = metrics_;
    }
    // Copy the already sampled monitor state; /metrics never performs proc IO.
    std::shared_ptr<common::MandatoryWorkspaceBank> bank;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        bank = mandatory_workspace_bank_;
        // Fast-only traffic deliberately leaves full observation cadence alone.
        // Its worker counters must not depend on a later full-model stats tick.
        result.owner.fast=fast_counters_;
        result.owner.fast.queued=fast_requests_.size();
        result.owner.fast.ready=fast_ready_.size();
        result.owner.fast.cached=fast_versions_.size();
        result.owner.fast.cached_bytes=fast_cached_bytes_;
        result.memory_sample = pressure_sample_;
        result.memory_sample_valid = pressure_sample_valid_;
        result.memory_decision = pressure_;
        if (pressure_sample_valid_)
            result.memory_sample_age_ms =
                uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - pressure_sample_at_)
                             .count());
        result.future_mtp_reserved = future_mtp_bytes_.load();
        result.future_workspace_reserved = baseline_growth_->future_workspace.load();
        result.future_resource_reserved = future_resource_reserve();
    }
    result.maintenance_paused = maintenance_state_->pressure.load();
    if (bank) {
        const auto state = bank->snapshot();
        result.workspace_bound = true;
        result.workspace_capacity = state.capacity;
        result.workspace_physical = state.physical;
        result.workspace_unallocated =
            common::unallocated_workspace_bytes(state.capacity, state.physical);
    }
    result.stopping = maintenance_state_->stopping.load();
    result.poisoned = failed_.load();
    result.severe_cancel = severe_cancel_.load();
    if (auto sampler = std::atomic_load(&sample_worker_)) {
        result.sampler_present = true;
        result.samples_offered = sampler->offered();
        result.samples_dropped = sampler->dropped();
        result.idle_evaluated = sampler->evaluated();
        result.sampler_failed = sampler->failed();
        result.idle_cancelled = sampler->cancelled_evaluations();
        result.idle_errors = sampler->evaluation_errors();
        result.idle_dwell_resets = sampler->dwell_resets();
        result.sample_train_request_transitions = sampler->train_request_transitions();
        result.sample_validation_request_transitions = sampler->validation_request_transitions();
        result.sample_records_processed = sampler->records_processed();
        result.sample_request_transitions = sampler->request_transitions();
        result.sample_focus_dropped = sampler->focus_dropped();
        result.sample_focus_replaced = sampler->focus_replaced();
        result.sample_duplicate_dropped = sampler->duplicate_dropped();
        result.sample_request_cap_dropped = sampler->request_cap_dropped();
    }
    if (auto catalog = std::atomic_load(&baseline_catalog_))
        result.baseline = catalog->poll_status();
    else {
        result.baseline.ready = true;
        result.baseline.reason = common::VmmBaselineCatalog::Reason::ready;
    }
    return result;
}

bool AdaptiveMixedRegistry::record_compact_error(int layer, int expert,
                                                 uint64_t expected_version, double error) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto &owner = *layers_.at(layer);
    auto &evidence = owner.usage.at(size_t(expert)).promotion;
    if (!evidence.observe_error(expected_version, owner.versions.at(size_t(expert)), error))
        return false;
    promotion_references_.observe_error(error);
    return true;
}

void AdaptiveMixedRegistry::record_maintenance_verdict(int layer, int expert, const char *outcome,
                                                       double current_incumbent,
                                                       double current_candidate,
                                                       double older_incumbent,
                                                       double older_candidate) {
    std::lock_guard<std::mutex> lock(metrics_mutex_);
    auto &value = metrics_.quality;
    ++value.sequence;
    value.layer = layer;
    value.expert = expert;
    std::snprintf(value.outcome, sizeof(value.outcome), "%s", outcome ? outcome : "unknown");
    value.current_incumbent = current_incumbent;
    value.current_candidate = current_candidate;
    value.older_incumbent = older_incumbent;
    value.older_candidate = older_candidate;
}

void AdaptiveMixedRegistry::wake_maintenance() noexcept {
    wake_.notify_all();
    if (auto sampler = std::atomic_load(&sample_worker_))
        sampler->wake();
}

bool AdaptiveMixedRegistry::request_compact_capacity(int layer, int expert, uint64_t expected,
                                                     size_t bytes) {
    if (!bytes || bytes > hot_cap_)
        throw CapacityDeferred("compact candidate exceeds optional payload capacity");
    std::lock_guard<std::mutex> lock(mutex_);
    auto &target = *layers_.at(layer);
    if (expert < 0 || expert >= experts_ || !compact_incumbent_version_matches(
            expected, target.versions.at(size_t(expert)), target.preferred.at(size_t(expert)).format))
        throw CapacityDeferred("stale compact incumbent version");
    if (!compact_replacement_allowed_locked())
        return false;
    if (!compact_capacity_.request({layer, expert}, expected, bytes,
                                   std::chrono::steady_clock::now()))
        return false;
    const auto stats = budget_.stats();
    return stats[0] <= stats[1] && bytes <= stats[1] - stats[0] &&
           pending_reserved_ <= stats[1] - stats[0] - bytes;
}

void AdaptiveMixedRegistry::complete_compact_capacity(int layer, int expert,
                                                      uint64_t expected) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    compact_capacity_.complete({layer, expert}, expected);
}

AdaptiveMixedRegistry::IncumbentSnapshot AdaptiveMixedRegistry::incumbent_snapshot(int layer,
                                                                                   int expert) {
    if (maintenance_state_->stopping.load())
        throw CapacityDeferred("maintenance has stopped");
    std::lock_guard<std::mutex> lock(mutex_);
    const auto &selected = layers_.at(layer)->preferred.at(size_t(expert));
    if (selected.format != 16)
        throw CapacityDeferred("incumbent tier is not IQ2_XXS/Q2_K; compact evaluation deferred");
    IncumbentSnapshot result;
    for (int j = 0; j < 3; ++j) {
        result.pointers[j] = selected.pointers[j];
        result.bytes[j] = size_t(dim_) * inter_ * (j < 2 ? 66 : 84) / 256;
    }
    result.owner = selected.storage;
    result.cpu_readable = bool(selected.storage);
    if (!result.owner && canonical_file_) {
        try {
            canonical_file_->validate_geometry(layer, size_t(expert), result.bytes);
        } catch (const std::invalid_argument &) {
            // The canonical source can now be IQ1 after bootstrap conversion.
            // Never read those bytes using the IQ2/Q2 maintenance codec.
            throw CapacityDeferred("canonical source does not match IQ2_XXS/Q2_K incumbent");
        }
        result.canonical_file = canonical_file_;
        result.owner = canonical_file_;
        result.pointers = {}; // File-backed canonical tensors are never CPU/GPU dereferenced.
    }
    if (!result.owner)
        if (auto catalog = std::atomic_load(&baseline_catalog_)) {
            result.owner = catalog->group_lease(layer, size_t(expert) / baseline_group_experts_);
            if (!result.owner)
                throw CapacityDeferred("baseline group absent during maintenance admission");
        }
    if (!result.cpu_readable && !result.canonical_file)
        result.pointers = {}; // A coverage lease is not a CPU-readable mapping.
    result.version = layers_.at(layer)->versions.at(size_t(expert));
    return result;
}

bool AdaptiveMixedRegistry::submit_compact_candidate(int layer, int expert,
                                                     std::shared_ptr<Storage> storage,
                                                     uint64_t expected_version,
                                                     std::string_view evidence_id,
                                                     std::optional<double> compact_error) {
    if (!storage)
        throw std::invalid_argument("null compact candidate storage");
    Version version;
    version.format = 16;
    if (compact_error && (!std::isfinite(*compact_error) || *compact_error < 0))
        throw std::invalid_argument("invalid compact error measurement");
    if (compact_error && expected_version == UINT64_MAX)
        throw std::invalid_argument("compact error requires an exact incumbent version");
    version.compact_error = compact_error;
    version.storage = std::move(storage);
    if (!evidence_id.empty()) {
        auto evidence = sequence_quality::bind_evidence_payload(
            owner_pool_, version.storage, sequence_quality::content_id(evidence_id));
        version.evidence_id = evidence.identity;
        version.storage = std::move(evidence.payload);
    }
    for (int j = 0; j < 3; ++j)
        version.pointers[j] = reinterpret_cast<uintptr_t>(version.storage->projection(j));
    validate(version);
    if (layers_.find(layer) == layers_.end() || expert < 0 || expert >= experts_)
        throw std::invalid_argument("candidate expert out of range");
    std::lock_guard<std::mutex> lock(mutex_);
    Key key{layer, expert};
    if (!compact_replacement_allowed_locked() || ready_.size() >= 8 || outstanding_.count(key))
        return false;
    outstanding_.insert(key);
    try {
        ready_.emplace_back();
        ready_.back().key = key;
        ready_.back().version = std::move(version);
        ready_.back().expected_version = expected_version;
    } catch (...) {
        outstanding_.erase(key);
        throw;
    }
    return true;
}

void AdaptiveMixedRegistry::set_maintenance_evaluator(
    maintenance::SampleWorker::Evaluator evaluator) {
    auto sampler = std::atomic_load(&sample_worker_);
    if (!sampler)
        throw std::logic_error("activation sampling was not admitted");
    sampler->set_evaluator(std::move(evaluator));
}

void AdaptiveMixedRegistry::begin_sample_request(uint64_t request_hash, uint64_t start_position) {
    maintenance_request_hash_ = request_hash;
    maintenance_start_position_ = start_position;
}

void AdaptiveMixedRegistry::finish_sample_request(hipStream_t stream) noexcept {
    if (!journal_ || !capture_request_ || capture_request_ != maintenance_request_hash_)
        return;
    try {
        owner(stream);
        // Retire an earlier readback before reusing its pinned destination.
        // Query only: no synchronization or wait on the inference path.
        consume_journal();
        if (sampling_ || owner_freeze_)
            return;
        check(hipMemcpyAsync(snapshot_, journal_, journal_count_ * sizeof(uint64_t),
                             hipMemcpyDeviceToHost, stream));
        check(hipEventRecord(sampled_, stream));
        sampling_ = true;
        snapshot_sequence_ = sequence_;
        snapshot_request_ = capture_request_;
        snapshot_generation_ = capture_generation_;
    } catch (const std::exception & error) {
        failed_ = true;
        std::fprintf(stderr, "[ds41-maintenance] final sample readback failed: %s\n", error.what());
    } catch (...) {
        failed_ = true;
    }
}

void AdaptiveMixedRegistry::bind_journal(void *device_counts, int layer_count,
                                         bool activation_samples) {
    if (owner_ != std::thread::id{} || !device_counts || layer_count < 1 || layer_count > 128 ||
        journal_)
        throw std::invalid_argument("invalid usage journal");
    for (const auto &entry : layers_)
        if (entry.first >= layer_count)
            throw std::invalid_argument("usage journal misses a layer");
    if (activation_samples)
        std::atomic_store(&sample_worker_, common::pinned_shared_owner<maintenance::SampleWorker>(
                                               owner_pool_, maintenance_state_));
    journal_ = device_counts;
    journal_stride_ =
        size_t(experts_) * 2 + (activation_samples ? sizeof(ds41_sample_tail) / 8 : 0);
    journal_count_ = size_t(layer_count) * journal_stride_;
    check(hipHostMalloc((void **)&snapshot_, journal_count_ * sizeof(uint64_t),
                        hipHostMallocDefault));
}

AdaptiveMixedRegistry::PhaseTimings AdaptiveMixedRegistry::phase_timings() {
    if (owner_ != std::this_thread::get_id())
        throw std::logic_error("owner-only phase timings");
    return phases_;
}

AdaptiveMixedRegistry::Stats AdaptiveMixedRegistry::stats() {
    if (owner_ != std::thread::id{} && owner_ != std::this_thread::get_id())
        throw std::logic_error("owner-only adaptive stats");
    std::lock_guard<std::mutex> lock(mutex_);
    return publish_owner_stats_locked();
}

AdaptiveMixedRegistry::Stats AdaptiveMixedRegistry::publish_owner_stats_locked() {
    // Caller owns mutex_: install commits and idle boundaries share one coherent
    // host snapshot. HTTP readers never touch owner state or the GPU.
    auto sampler = std::atomic_load(&sample_worker_);
    Stats result{sequence_,
                 published_,
                 demoted_,
                 failures_,
                 loaded_bytes_,
                 published_bytes_,
                 reclaimed_bytes_,
                 worker_tid_.load(std::memory_order_relaxed),
                 owner_tid_,
                 requests_.size(),
                 ready_.size(),
                 retired_.size(),
                 budget_.stats()[0],
                 active_hot_,
                 routed_total_,
                 hot_total_,
                 window_routes_,
                 window_hot_,
                 capacity_deferrals_,
                 compact_published_,
                 sampler ? sampler->offered() : 0,
                 sampler ? sampler->dropped() : 0,
                 sampler ? sampler->evaluated() : 0,
                 sampler ? sampler->failed() : false, 0, {}};
    result.native_resident_bytes = active_hot_ * version_bytes_;
    result.resident_owned_bytes = active_owned_bytes_;
    if (cold_transition_pool_) result.transition_pool = cold_transition_pool_->stats();
    result.optional_physical_bytes = budget_.physical_bytes();
    result.baseline_reclaim = baseline_reclaim_evidence_;
    result.native_replacement = native_replacement_.stats();
    result.test_churn = test_churn_;
    result.fast=fast_counters_;
    result.pressure_demotions=pressure_demotions_.size();
    result.fast.queued=fast_requests_.size();result.fast.ready=fast_ready_.size();
    result.fast.cached=fast_versions_.size();result.fast.cached_bytes=fast_cached_bytes_;
    {
        std::lock_guard<std::mutex> publish(metrics_mutex_);
        metrics_.owner = result;
        metrics_.owner_valid = true;
    }
    return result;
}

} // namespace luce::deepseek4
