#include "deepseek4_cpu_roctx.h"
// Expert registry implementation: publication.
// Behavior moved from adaptive_mixed_registry.h without changing execution order.
#include "adaptive_mixed_registry.h"

namespace luce::deepseek4 {

void AdaptiveMixedRegistry::owner(hipStream_t stream) {
    if (failed_)
        throw std::runtime_error("typed adaptive registry failed; restart runtime");
    if (owner_ == std::thread::id{}) {
        owner_ = std::this_thread::get_id();
        owner_tid_ = uint64_t(::syscall(SYS_gettid));
    }
    int device = -1;
    check(hipGetDevice(&device));
    if (owner_ != std::this_thread::get_id() || !stream || device != device_ ||
        (stream_ && stream_ != stream))
        throw std::logic_error(
            "typed adaptive registry requires one inference owner/device/stream");
    stream_ = stream;
}

void AdaptiveMixedRegistry::release_owner_freeze(OwnerFreezeState *state) noexcept {
    if (owner_freeze_ != state)
        return;
    int previous = device_;
    (void)hipGetDevice(&previous);
    (void)hipSetDevice(device_);
    const bool wrong_thread =
        owner_ != std::this_thread::get_id() && !maintenance_state_->stopping.load();
    hipError_t result = hipSuccess;
    if (!state->keep_journal && state->bytes)
        result =
            hipMemcpyAsync(journal_, state->backup, state->bytes, hipMemcpyHostToDevice, stream_);
    if (!state->keep_journal && state->purpose == TransactionPurpose::speculation &&
        result == hipSuccess)
        result = refresh_journal_epochs(stream_);
    const auto fence = hipStreamSynchronize(stream_);
    if (result != hipSuccess || fence != hipSuccess || wrong_thread)
        failed_ = true;
    owner_freeze_ = nullptr;
    state->leases.clear();
    (void)hipSetDevice(previous);
}

void AdaptiveMixedRegistry::validate(const Version &v) const {
    if (!v.storage)
        throw std::invalid_argument("owned expert version required");
    if (v.format == 16) {
        for (int j = 0; j < 3; ++j) {
            const size_t expected = size_t(dim_) * inter_ * (j < 2 ? 66 : 84) / 256;
            if (!v.pointers[j] || v.storage->payload_bytes(j) != expected)
                throw std::invalid_argument("compact candidate geometry mismatch");
        }
        for (int j = 3; j < 6; ++j)
            if (v.pointers[j])
                throw std::invalid_argument("compact candidate has unexpected scales");
        return;
    }
    if (v.format != 4)
        throw std::invalid_argument("unsupported owned expert codec");
    for (int j = 0; j < 6; ++j)
        if (!v.pointers[j] || v.storage->payload_bytes(j) != expected_bytes(j))
            throw std::invalid_argument("native FP4 expert payload geometry mismatch");
}

bool AdaptiveMixedRegistry::layer_has_owned_version(const Key &key) const {
    return bool(layers_.at(key.layer)->active[key.expert].storage);
}

bool AdaptiveMixedRegistry::install(const Key &key, Version version, bool demotion,
                                    bool preferred_restore, uint64_t native_replacement) {
    // Replacement publication linearizes with pressure/cancellation. Only this
    // rare path holds the policy lock across the existing small descriptor copies.
    std::unique_lock<std::mutex> replacement_lock(mutex_,std::defer_lock);
    if(native_replacement) {
        const auto sample=common::LinuxPressureProbe{}.sample();
        replacement_lock.lock();
        if(version.format!=4 || !native_replacement_valid_locked(key,native_replacement,true) ||
           !pressure_sample_valid_ || !common::native_replacement_sample_allowed(sample,pressure_sample_,host_reserve)) {
            if(native_replacement==native_replacement_.id())native_replacement_.cancel();
            return false;
        }
    }
    common::DeepSeek4CpuRoctxRange range("ds4.expert.publication_attempt",
        common::deepseek4_cpu_roctx_metadata(key.layer, key.expert,
            version.storage ? int64_t(version.storage->charged_bytes()) : -1));
    auto &layer = *layers_.at(key.layer);
    if (version.storage)
        validate(version);
    else if (version.format != 16)
        throw std::invalid_argument("unsupported mixed version");
    const auto pending = hipEventQuery(layer.copied);
    if (pending == hipErrorNotReady)
        return false;
    check(pending);
    const bool compact_publication =
        version.format == 16 && version.storage && !demotion && !preferred_restore;
    const bool preferred_change = compact_publication || preferred_restore ||
                                  (demotion && layer.active[key.expert].format == 16);
    if (global_quality_enabled_ && compact_publication &&
        (!global_quality_baseline_ready_ || global_quality_pending_))
        return false;
    if (global_quality_pending_ && global_quality_pending_.layer == key.layer &&
        global_quality_pending_.expert == key.expert && preferred_change && !preferred_restore)
        return false;
    RollbackArtifactId published_id{};
    if (compact_publication && version.evidence_id) {
        static constexpr char hex[] = "0123456789abcdef";
        for (size_t i = 0; i < 32; ++i) {
            published_id[2 * i] = hex[(*version.evidence_id)[i] >> 4];
            published_id[2 * i + 1] = hex[(*version.evidence_id)[i] & 15];
        }
        if (published_id == layer.rollback_history[key.expert].quarantined)
            throw std::invalid_argument("quarantined compact candidate");
    }
    Version retained_previous;
    std::shared_ptr<const void> retained_canonical;
    if (global_quality_enabled_ && compact_publication) {
        retained_previous = layer.preferred[key.expert];
        if (!retained_previous.storage)
            if (auto catalog = std::atomic_load(&baseline_catalog_)) {
                retained_canonical =
                    catalog->group_lease(key.layer, size_t(key.expert) / baseline_group_experts_);
                if (!retained_canonical)
                    throw CapacityDeferred("global quality previous baseline absent");
            }
    }
    const bool fallback_only =
        (compact_publication || preferred_restore) && layer.active[key.expert].format == 4;
    const Version &chosen = fallback_only ? layer.active[key.expert] : version;
    retired_.reserve(retired_.size() + 1); // no allocation after mutating device tables
    hipEvent_t done = nullptr;
    check(hipEventCreateWithFlags(&done, hipEventDisableTiming));
    auto *pointers = static_cast<uintptr_t *>(layer.staging);
    auto *formats = reinterpret_cast<uint8_t *>(pointers + 6 * experts_);
    for (int expert = 0; expert < experts_; ++expert) {
        const auto &selected = expert == key.expert ? chosen : layer.active[expert];
        for (int slot = 0; slot < 6; ++slot)
            pointers[slot * experts_ + expert] = selected.pointers[slot];
        formats[expert] = selected.format;
    }
    // Publish full and compact banks in the same owner-stream transaction.
    // Fast1 starts with the resident IQ2/Q2 fallback until an IQ1 payload is
    // prepared; neither compact bank inherits a native FP4 promotion.
    const size_t bank_experts = size_t(3) * experts_;
    auto *bank_pointers = static_cast<uintptr_t *>(layer.profile_staging);
    auto *bank_formats = reinterpret_cast<uint8_t *>(bank_pointers + 6*bank_experts);
    for (int expert=0; expert<experts_; ++expert) {
        const auto &full = expert==key.expert ? chosen : layer.active[expert];
        const auto &compact = expert==key.expert && preferred_change
            ? ((compact_publication || preferred_restore) ? version : layer.baseline[expert])
            : layer.preferred[expert];
        for (size_t bank=0; bank<3; ++bank) {
            const auto fast=fast_versions_.find({key.layer,expert});
            const auto &selected = bank==0 ? full : bank==1 && fast!=fast_versions_.end()
                ? fast->second.version : compact;
            for (size_t projection=0; projection<6; ++projection)
                bank_pointers[projection*bank_experts + bank*experts_ + expert] = selected.pointers[projection];
            bank_formats[bank*experts_ + expert] = selected.format;
        }
    }
    if (preferred_change && layer.prefill_publish) {
        auto *stage = static_cast<uintptr_t *>(layer.prefill_staging);
        for (int expert = 0; expert < experts_; ++expert) {
            const auto &source = expert == key.expert ? ((compact_publication || preferred_restore)
                                                             ? version
                                                             : layer.baseline[expert])
                                                      : layer.preferred[expert];
            for (int slot = 0; slot < 3; ++slot) {
                if (!source.pointers[slot]) {
                    (void)hipEventDestroy(done);
                    throw std::logic_error("preferred prefill descriptor missing");
                }
                stage[slot * experts_ + expert] = source.pointers[slot];
            }
        }
    }
    try {
        // Both copies are ordered before the next whole graph. Background
        // workers never mutate a live descriptor or format byte.
        check(hipMemcpyAsync(layer.pointers, pointers, size_t(6) * experts_ * sizeof(uintptr_t),
                             hipMemcpyHostToDevice, stream_));
        check(hipMemcpyAsync(layer.formats, formats, experts_, hipMemcpyHostToDevice, stream_));
        check(hipMemcpyAsync(layer.profile_pointers,bank_pointers,
                             6*bank_experts*sizeof(uintptr_t),hipMemcpyHostToDevice,stream_));
        check(hipMemcpyAsync(layer.profile_formats,bank_formats,bank_experts,
                             hipMemcpyHostToDevice,stream_));
        if (preferred_change && layer.prefill_publish) {
            check(hipMemcpyAsync(layer.prefill_device, layer.prefill_staging,
                                 size_t(3) * experts_ * sizeof(uintptr_t), hipMemcpyHostToDevice,
                                 stream_));
            if (!layer.prefill_publish(layer.prefill_device, layer.prefill_epoch, stream_))
                throw std::runtime_error("preferred prefill table publication rejected");
        }
        if (journal_stride_ > size_t(2 * experts_)) {
            const size_t epoch_offset =
                (size_t(6) * experts_ * sizeof(uintptr_t) + experts_ + 7) / 8 * 8;
            auto *staged_epoch =
                reinterpret_cast<uint64_t *>(static_cast<char *>(layer.staging) + epoch_offset);
            *staged_epoch = layer.epoch + 1;
            auto *tail = reinterpret_cast<ds41_sample_tail *>(static_cast<uint64_t *>(journal_) +
                                                              size_t(key.layer) * journal_stride_ +
                                                              2 * experts_);
            check(hipMemcpyAsync(&tail->epoch, staged_epoch, sizeof(uint64_t),
                                 hipMemcpyHostToDevice, stream_));
        }
        check(hipEventRecord(done, stream_));
        check(hipEventRecord(layer.copied, stream_));
    } catch (...) {
        failed_ = true;
        (void)hipStreamSynchronize(stream_);
        (void)hipEventDestroy(done);
        throw;
    }
    std::unique_lock<std::mutex> commit_lock(mutex_,std::defer_lock);
    if(!replacement_lock.owns_lock())commit_lock.lock();
    auto &active = layer.active[key.expert];
    auto &preferred = layer.preferred[key.expert];
    auto charge = [](const Version &v) {
        return v.storage ? v.storage->charged_bytes() : size_t(0);
    };
    active_owned_bytes_ -= charge(active);
    if (preferred.storage && preferred.storage != active.storage)
        fallback_hidden_bytes_ -= charge(preferred);
    const bool was_hot = bool(active.storage);
    auto previous = fallback_only ? preferred.storage : active.storage;
    if (compact_publication && published_id[0])
        layer.rollback_history[key.expert].publication(published_id);
    if (compact_publication || preferred_restore) {
        preferred = version;
        ++layer.versions[key.expert];
    } else if (demotion && active.format == 16) {
        preferred = layer.baseline[key.expert];
        ++layer.versions[key.expert];
    }
    if (preferred_change) {
        auto &measurement = layer.usage[key.expert].promotion;
        measurement.publication(layer.versions[key.expert],
                                compact_publication ? version.compact_error : std::nullopt);
        if (measurement.compact_error)
            promotion_references_.observe_error(*measurement.compact_error);
    }
    if (global_quality_enabled_ && compact_publication) {
        global_quality_pending_ = {++global_quality_next_id_, key.layer, key.expert,
                                   layer.versions[key.expert] - 1, layer.versions[key.expert]};
        global_quality_previous_ = std::move(retained_previous);
        global_quality_canonical_lease_ = std::move(retained_canonical);
        global_quality_retained_bytes_ = global_quality_previous_.storage
                                             ? global_quality_previous_.storage->charged_bytes()
                                             : 0;
        publish_global_quality_metrics();
    }
    if (!fallback_only)
        active = std::move(version);
    active_owned_bytes_ += charge(active);
    if (preferred.storage && preferred.storage != active.storage)
        fallback_hidden_bytes_ += charge(preferred);
    const bool is_hot = bool(active.storage);
    if (is_hot && !was_hot) {
        ++active_hot_;
        active_hot_keys_.push_back(key);
    } else if (was_hot && !is_hot) {
        --active_hot_;
        active_hot_keys_.erase(std::remove(active_hot_keys_.begin(), active_hot_keys_.end(), key),
                               active_hot_keys_.end());
    }
    ++layer.epoch;
    ++layer.profile_epoch;
    if (preferred_change && layer.prefill_publish)
        ++layer.prefill_epoch;
    // Native demotion leaves preferred version unchanged, so bind its actual
    // original Storage identity rather than interpreting preferred epoch alone.
    if(demotion && native_replacement_.id() && key==native_victim_) {
        if(previous==native_victim_storage_.lock() && active.format!=4 &&
           layer.versions[key.expert]==native_victim_version_)
            native_victim_demoted_=native_replacement_.demoted(native_replacement_.id(),true,true);
        else native_replacement_.cancel();
    }
    retired_.push_back({std::move(previous), done});
    if(native_replacement)(void)native_replacement_.published(native_replacement);
    if (preferred_restore) {
        // Rollback is a version transition, not a newly learned publication.
    } else if (demotion)
        ++demoted_;
    else {
        ++published_;
        if (compact_publication)
            ++compact_published_;
        published_bytes_ += fallback_only ? preferred.storage->charged_bytes()
                                          : layer.active[key.expert].storage->charged_bytes();
    }
    (void)publish_owner_stats_locked();
    return true;
}

void AdaptiveMixedRegistry::collect() {
    for (auto it = retired_.begin(); it != retired_.end();) {
        const auto state = hipEventQuery(it->event);
        // Multiple generations may retire the same shared payload. Count
        // those internal references together; otherwise each retirement would
        // wait forever for the other. External invocation owners still defer
        // release so final pinned teardown stays on the worker.
        size_t retirement_owners = 0;
        if (it->storage)
            for (const auto &entry : retired_)
                retirement_owners += entry.storage == it->storage;
        if (state == hipErrorNotReady ||
            (it->storage && size_t(it->storage.use_count()) > retirement_owners)) {
            ++it;
            continue;
        }
        check(state);
        check(hipEventDestroy(it->event));
        release_on_worker(std::move(it->storage));
        it = retired_.erase(it);
    }
}

void AdaptiveMixedRegistry::publish_ready_versions() {
    const auto publish_begin = std::chrono::steady_clock::now();
    size_t published = 0;
    for (;;) {
        if (published >= 2)
            break;
        Ready item;
        bool have = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!ready_.empty()) {
                const bool compact_allowed = compact_replacement_allowed_locked();
                const bool compact_quality_blocked = global_quality_enabled_ &&
                    (!global_quality_baseline_ready_ || global_quality_pending_);
                auto selected = std::find_if(ready_.begin(), ready_.end(), [&](const Ready &r) {
                    return r.native_replacement || common::ready_publication_allowed(
                        r.version.format, paused_, compact_allowed, compact_quality_blocked);
                });
                if (selected != ready_.end()) {
                    item = std::move(*selected);
                    ready_.erase(selected);
                    have = true;
                }
            }
        }
        if (!have)
            break;
        if (item.version.format == 16 && item.version.storage &&
            (item.expected_version == UINT64_MAX
                 ? layer_has_owned_version(item.key)
                 : (layers_.at(item.key.layer)->versions[item.key.expert] !=
                        item.expected_version ||
                    layers_.at(item.key.layer)->preferred[item.key.expert].format != 16))) {
            release_on_worker(std::move(item.version.storage));
            if (item.rollback_operation)
                set_rollback_failure(item.rollback_operation, RollbackState::stale,
                                     "incumbent changed before owner restore");
            std::lock_guard<std::mutex> lock(mutex_);
            outstanding_.erase(item.key);
            continue;
        }
        if (install(item.key, item.version, false, item.rollback_operation != 0, item.native_replacement)) {
            std::lock_guard<std::mutex> lock(mutex_);
            outstanding_.erase(item.key);
            if (item.rollback_operation) {
                auto &history = layers_.at(item.key.layer)->rollback_history[item.key.expert];
                for (auto &op : rollback_operations_)
                    if (op.status.operation == item.rollback_operation) {
                        history.restore(rollback_artifact_id(op.status.target_id));
                        op.commit = true;
                        op.status.state = RollbackState::persisting;
                    }
                wake_.notify_one();
            }
            ++published;
        } else {
            std::lock_guard<std::mutex> lock(mutex_);
            if(item.native_replacement && !native_replacement_valid_locked(item.key,item.native_replacement,true)) {
                outstanding_.erase(item.key);
                releases_.push_back(std::move(item.version.storage));
                if(item.native_replacement==native_replacement_.id())native_replacement_.cancel();
                wake_.notify_one();
                continue;
            }
            ready_.push_front(std::move(item));
            break;
        }
    }
    phases_.publish_ns += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                       std::chrono::steady_clock::now() - publish_begin)
                                       .count());
}

} // namespace luce::deepseek4
