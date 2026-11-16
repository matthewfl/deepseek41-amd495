// Expert registry implementation: memory.
#include "adaptive_mixed_registry.h"
#include "mtp_memory_admission.h"
#include "optional_materialization_policy.h"
#include "expert_quantizer_policy.h"
#include "../common/host_heap.h"

namespace luce::deepseek4 {

namespace {
class ExpertDemandProvider final : public ggml_cuda_expert_demand_provider {
    std::shared_ptr<AdaptiveMixedRegistry> registry_;
    std::shared_ptr<common::VmmBaselineCatalog> catalog_;
public:
    ExpertDemandProvider(std::shared_ptr<AdaptiveMixedRegistry> registry,
                         std::shared_ptr<common::VmmBaselineCatalog> catalog)
        : registry_(std::move(registry)), catalog_(std::move(catalog)) {}
    std::shared_ptr<void> acquire(const void *weights, const ggml_tensor *ids,
                                 void *stream) override {
        if (!catalog_->has_missing_groups())
            return {}; // No mutex, route readback, allocation or GPU fence.
        return registry_->acquire_expert_routes(weights, ids,
                                                reinterpret_cast<hipStream_t>(stream));
    }
};
}

void AdaptiveMixedRegistry::bind_demand_backend(ggml_backend_t backend) {
    auto catalog = std::atomic_load(&baseline_catalog_);
    if (!catalog)
        return;
    auto provider = common::pinned_shared_owner<ExpertDemandProvider>(
        owner_pool_, shared_from_this(), catalog);
    if (!ggml_backend_cuda_set_expert_demand_provider(backend, std::move(provider)))
        throw std::runtime_error("cannot bind expert demand service to backend");
    demand_bound_.store(true, std::memory_order_release);
}

std::shared_ptr<const AdaptiveMixedRegistry::ResidentGraphLease>
AdaptiveMixedRegistry::try_resident_graph_lease(
    hipStream_t stream, const std::function<bool()> &cancelled) noexcept {
    try {
        if (!stream || owner_ != std::this_thread::get_id() || stream_ != stream ||
            (owner_freeze_ && (owner_freeze_->purpose == TransactionPurpose::inspection ||
                               owner_freeze_->keep_journal)) || inference_poisoned() || mtp_transition_.load() ||
            maintenance_state_->stopping.load() || !maintenance_state_->foreground.load() ||
            (cancelled && cancelled())) return {};
        owner(stream); // Validate the ordinary owner/device/stream contract.
        std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
        // Reserve-only promotion hysteresis must not deny a proof over
        // already resident, already admitted owners. Actual/severe pressure
        // keeps the ordinary fail-eager policy.
        if (!lock || common::blocks_admitted_maintenance(pressure_)) return {};
        const auto catalog = std::atomic_load(&baseline_catalog_);
        if (!catalog || layers_.empty()) return {}; // No unproved non-VMM shortcut.
        const size_t groups_per_layer = (size_t(experts_)+baseline_group_experts_-1)/baseline_group_experts_;
        auto baseline = catalog->try_resident_snapshot(cancelled,
            [&](int layer,size_t group) { return layers_.count(layer) && group < groups_per_layer; });
        if (!baseline || baseline->groups.size()+baseline->replacements.size() != layers_.size()*groups_per_layer) return {};
        auto result = common::pinned_shared_owner<ResidentGraphLease>(
            owner_pool_, shared_from_this(), owner_pool_->resource());
        result->baseline = std::move(baseline);
        size_t owned = 0;
        for (const auto &entry : layers_) {
            const auto &layer=*entry.second;
            for (size_t e=0;e<layer.active.size();++e) {
                owned+=bool(layer.active[e].storage);
                owned+=layer.preferred[e].storage && layer.preferred[e].storage!=layer.active[e].storage;
            }
        }
        owned+=fast_versions_.size();
        result->owned.reserve(owned);
        result->epochs.reserve(layers_.size());
        for (const auto &entry : layers_) {
            const auto &layer = *entry.second;
            if (!result->add_layer(entry.first,layer.epoch,layer.pointers,layer.formats,
                                   layer.active,[&] { return cancelled && cancelled(); })) return {};
            if (!result->retain_alternates(layer.active,layer.preferred,
                    [&] { return cancelled && cancelled(); })) return {};
        }
        for(const auto &fast:fast_versions_) {
            if(cancelled && cancelled())return {};
            result->owned.emplace_back(fast.second.version.storage);
        }
        if (cancelled && cancelled()) return {};
        return result;
    } catch (...) { return {}; }
}

bool AdaptiveMixedRegistry::execution_ready() const noexcept {
    if (inference_poisoned() || maintenance_state_->stopping.load() || mtp_transition_.load())
        return false;
    auto catalog = std::atomic_load(&baseline_catalog_);
    if (!catalog)
        return true;
    const auto status = catalog->poll_status();
    using Reason = common::VmmBaselineCatalog::Reason;
    if (status.reason == Reason::pressure_drain || status.reason == Reason::source_failure ||
        status.reason == Reason::metadata_failure || status.reason == Reason::stopped)
        return false;
    return demand_bound_.load(std::memory_order_acquire) || status.ready;
}

void AdaptiveMixedRegistry::wait_for_execution_ready(const std::function<bool()> &cancelled) const {
    while (!execution_ready()) {
        if (inference_poisoned() || maintenance_state_->stopping.load())
            throw std::runtime_error("expert execution stopped or failed");
        if (cancelled && cancelled())
            throw std::runtime_error("expert admission cancelled");
        if (auto catalog = std::atomic_load(&baseline_catalog_)) {
            const auto reason = catalog->poll_status().reason;
            using Reason = common::VmmBaselineCatalog::Reason;
            if (reason == Reason::source_failure || reason == Reason::metadata_failure ||
                reason == Reason::stopped)
                throw std::runtime_error("expert checkpoint source failed or stopped");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
}

void AdaptiveMixedRegistry::require_execution_ready() const {
    if (execution_ready()) return;
    // An admitted request keeps its foreground lease through completion. A new
    // pressure signal must not cancel it; physical reclamation waits for that
    // lease to drain. New admissions perform wait + guard + recheck instead.
    if (demand_bound_.load() && !inference_poisoned() && !mtp_transition_.load() &&
        !maintenance_state_->stopping.load() && maintenance_state_->foreground.load() != 0)
        if (auto catalog = std::atomic_load(&baseline_catalog_))
            if (catalog->poll_status().reason == common::VmmBaselineCatalog::Reason::pressure_drain)
                return;
    throw CapacityDeferred("expert execution admission is draining or stopped");
}

std::shared_ptr<void> AdaptiveMixedRegistry::acquire_expert_routes(
    const void *weights, const ggml_tensor *ids, hipStream_t stream) {
    auto catalog = std::atomic_load(&baseline_catalog_);
    if (!catalog || !catalog->has_missing_groups())
        return {};
    int layer_id = -1;
    bool typed = false, profiled = false;
    for (const auto &entry : layers_) {
        const auto &layer = *entry.second;
        bool matches = layer.pointers == weights || layer.profile_pointers == weights;
        for (int slot = 0; slot < 3; ++slot)
            matches = matches || reinterpret_cast<const void *>(layer.baseline[0].pointers[slot]) == weights;
        if (matches) {
            layer_id = entry.first;
            typed = layer.pointers == weights;
            profiled = layer.profile_pointers == weights;
            break;
        }
    }
    if (layer_id < 0)
        return {}; // Nonexpert/group-independent matrices need no baseline lease.
    if (!ids || ids->type != GGML_TYPE_I32 || ggml_nbytes(ids) > (4u << 20))
        throw std::invalid_argument("invalid bounded expert routing tensor");
    std::pmr::vector<unsigned char> routing(owner_pool_->resource());
    routing.resize(ggml_nbytes(ids));
    check(hipMemcpyAsync(routing.data(), ids->data, routing.size(), hipMemcpyDeviceToHost, stream));
    check(hipStreamSynchronize(stream)); // IDs are produced on this exact stream.
    std::array<bool,4096> seen{};
    std::vector<std::pair<int,size_t>> groups;
    for (int64_t i3=0; i3<ids->ne[3]; ++i3)
      for (int64_t i2=0; i2<ids->ne[2]; ++i2)
       for (int64_t i1=0; i1<ids->ne[1]; ++i1)
        for (int64_t i0=0; i0<ids->ne[0]; ++i0) {
            int32_t expert;
            std::memcpy(&expert, routing.data()+i0*ids->nb[0]+i1*ids->nb[1]+
                                i2*ids->nb[2]+i3*ids->nb[3], sizeof(expert));
            if (expert < 0 || expert >= experts_)
                continue; // Padded/zero-weight route IDs are ignored by kernels.
            // The typed operator consumes its published per-expert table;
            // an owned ready FP4/learned compact version needs no cold baseline.
            // Generic static matrix readers still require their baseline group.
            if (typed && layers_.at(layer_id)->active[expert].storage)
                continue;
            // A banked invocation may use active OR preferred versions. Only
            // skip the baseline when both alternatives own resident storage.
            // The router IDs remain logical; never interpret bank IDs here.
            if (profiled && layers_.at(layer_id)->active[expert].storage &&
                layers_.at(layer_id)->preferred[expert].storage)
                continue;
            const size_t group = size_t(expert)/baseline_group_experts_;
            if (!seen[group]) { seen[group]=true; groups.emplace_back(layer_id,group); }
        }
    if (groups.empty())
        return {};
    auto state = common::pinned_shared_owner<PrefillLeaseState>(
        owner_pool_, shared_from_this(), owner_pool_->resource());
    for (auto &lease : catalog->acquire_coverage_groups(groups, [this] {
             return maintenance_state_->stopping.load() || inference_poisoned(); }))
        state->leases.emplace_back(std::move(lease));
    return state;
}

void AdaptiveMixedRegistry::publish_baseline_replacements() {
    const auto catalog = std::atomic_load(&baseline_catalog_);
    if (!catalog || owner_freeze_ || maintenance_state_->stopping.load()) return;
    for (auto &entry : layers_) {
        auto &layer = *entry.second;
        // Host active[] changes after enqueueing descriptor copies. It cannot
        // authorize unmapping the original until those copies have completed.
        const auto copied = hipEventQuery(layer.copied);
        if (copied == hipErrorNotReady) continue;
        check(copied);
        for (size_t group = 0; group < layer.baseline_coverage.size(); ++group) {
            // A pending quality candidate can still restore the canonical
            // incumbent. Preserve its whole physical group until resolution.
            if (global_quality_pending_ && global_quality_pending_.layer == entry.first &&
                size_t(global_quality_pending_.expert)/baseline_group_experts_ == group) continue;
            const size_t first = group*baseline_group_experts_;
            const size_t end = std::min(size_t(experts_), first+baseline_group_experts_);
            bool owned = true, unchanged = bool(layer.baseline_coverage[group]);
            const auto previous = layer.baseline_coverage[group];
            for (size_t expert = first; expert < end; ++expert) {
                const auto &active = layer.active[expert];
                const auto &preferred = layer.preferred[expert];
                // Every member must use independently owned current payloads.
                // A still-canonical member keeps the whole physical group live.
                if (!active.storage || active.storage != preferred.storage ||
                    active.pointers != preferred.pointers || active.format != preferred.format) {
                    owned = false;
                    break;
                }
                const size_t member = expert-first;
                unchanged = unchanged && previous->versions.size() == end-first &&
                    previous->versions[member].storage == active.storage &&
                    previous->versions[member].pointers == active.pointers &&
                    previous->versions[member].format == active.format;
            }
            if (!owned || unchanged) continue;
            auto coverage = common::pinned_shared_owner<BaselineGroupCoverage>(
                owner_pool_, owner_pool_->resource());
            coverage->versions.reserve(end-first);
            for (size_t expert = first; expert < end; ++expert)
                coverage->versions.push_back(layer.active[expert]);
            // False preserves the previous token. Active[] still owns the new
            // payloads, and the next owner collect retries without source IO.
            if (catalog->set_group_replacement(entry.first, group, coverage))
                layer.baseline_coverage[group] = std::move(coverage);
        }
    }
    std::lock_guard<std::mutex> lock(mutex_);
    refresh_cold_transition_admission_locked(true);
}

uint64_t AdaptiveMixedRegistry::unallocated_execution_reserve() {
    std::shared_ptr<common::MandatoryWorkspaceBank> bank;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        bank = mandatory_workspace_bank_;
    }
    if (!bank)
        return 16ull << 30; // Conservative until the admitted bank is bound.
    const auto snapshot = bank->snapshot();
    return common::unallocated_workspace_bytes(snapshot.capacity,snapshot.physical);
}

void AdaptiveMixedRegistry::bind_baseline_catalog(
    std::shared_ptr<common::VmmBaselineCatalog> catalog, size_t group_experts,
    std::shared_ptr<const common::CanonicalExpertFile> canonical_file) {
    if (!catalog || !group_experts || coverage_worker_.joinable() || owner_ != std::thread::id{})
        throw std::invalid_argument("invalid baseline coverage binding");
    const auto accounting = baseline_growth_;
    const auto maintenance = maintenance_state_;
    catalog->set_growth_probe([accounting, maintenance]() -> uint64_t {
        if (maintenance->stopping.load())
            return 0;
        return accounting->physical_headroom();
    });
    canonical_file_ = std::move(canonical_file);
    baseline_group_experts_ = group_experts;
    for (auto &entry : layers_)
        entry.second->baseline_coverage.resize((size_t(experts_)+group_experts-1)/group_experts);
    std::atomic_store(&baseline_catalog_, std::move(catalog));
    coverage_worker_ = std::thread([this, group_experts] {
        try {
            if (hipSetDevice(device_) != hipSuccess) {
                failed_ = true;
                severe_cancel_ = true;
                return;
            }
            struct GroupPriority {int layer;size_t group;double frequency;uint64_t last;};
            std::pmr::vector<GroupPriority> priorities(owner_pool_->resource());
            priorities.reserve(layers_.size()*((size_t(experts_)+group_experts-1)/group_experts));
            while (!maintenance_state_->stopping.load(std::memory_order_acquire)) {
                auto baseline = std::atomic_load(&baseline_catalog_);
                const auto status = baseline->poll_status();
                if (status.reason == common::VmmBaselineCatalog::Reason::pressure_drain &&
                    maintenance_state_->foreground.load(std::memory_order_acquire) == 0) {
                    // Admission is already closed. All model operations hold a foreground
                    // guard, including prefill and snapshot work, so synchronize every
                    // device stream here on the background thread before physical unmap.
                    if (hipDeviceSynchronize() == hipSuccess &&
                        maintenance_state_->foreground.load(std::memory_order_acquire) == 0) {
                        // IdleOwnerActivity can start while the foreground
                        // count is zero. Journal usage writes hold mutex_, so
                        // copy this bounded roster under the same lock, then
                        // release it before acquiring any catalog mutex.
                        priorities.clear();
                        {
                            std::lock_guard<std::mutex> lock(mutex_);
                            for (const auto &entry : layers_)
                                for (size_t first=0;first<size_t(experts_);first+=group_experts) {
                                    double frequency=0;uint64_t last=0;
                                    for (size_t expert=first;
                                         expert<std::min(size_t(experts_),first+group_experts);++expert) {
                                        frequency+=entry.second->usage[expert].frequency;
                                        last=std::max(last,entry.second->usage[expert].last_window);
                                    }
                                    priorities.push_back({entry.first,first/group_experts,frequency,last});
                                }
                        }
                        bool priorities_ready=true;
                        for (const auto &priority:priorities) {
                            if (!baseline->try_set_group_priority(priority.layer,priority.group,
                                    priority.frequency,priority.last)) {priorities_ready=false;break;}
                        }
                        if (priorities_ready) {
                            // Registry -> optional budget is the established
                            // admission order. Closing the empty budget also
                            // denies a worker that sampled before this signal
                            // but has not reached Storage::reserve yet.
                            std::lock_guard<std::mutex> lock(mutex_);
                            if (pressure_.severe &&
                                maintenance_state_->foreground.load(std::memory_order_acquire) == 0 &&
                                budget_.close_if_empty()) {
                                if (const auto grant = baseline->grant_reclaim_after_drain()) {
                                    if (baseline_reclaim_evidence_.sequence != UINT64_MAX)
                                        ++baseline_reclaim_evidence_.sequence;
                                    baseline_reclaim_evidence_.optional_booked = 0;
                                    baseline_reclaim_evidence_.optional_physical = 0;
                                    baseline_reclaim_evidence_.reclaimed_before = grant->reclaimed_before;
                                    baseline_reclaim_evidence_.requested_bytes = grant->requested_bytes;
                                }
                            }
                        }
                    }
                }
                if (baseline && baseline->ready() && !maintenance_state_->pressure.load())
                    severe_cancel_ = false;
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        } catch (const std::exception &error) {
            failed_ = true;
            severe_cancel_ = true;
            std::fprintf(stderr, "[ds41-coverage] worker failed closed: %s\n", error.what());
        }
    });
}

void AdaptiveMixedRegistry::configure_cold_transition_reservation(uint64_t bytes) {
    const size_t part=size_t(dim_)*inter_/256*ggml_type_size(GGML_TYPE_IQ1_S);
    const auto needed=common::cold_pair_transition_reserve(version_bytes_,
        Storage::charged_size(std::array<size_t,3>{part,part,part}),
        Storage::charged_size(std::array<size_t,1>{part+
            quantization::iq1_row_scratch_bytes(size_t(std::max(dim_,inter_)))}));
    if(bytes!=needed)throw std::invalid_argument("cold transition reservation requires exact startup admission");
    // The admitted overlap is materialized before any serving request. A later
    // loan therefore needs no new host allocation or promised reserve credit.
    auto pool=common::PinnedTransitionPool::create(
        {version_bytes_,Storage::charged_size(std::array<size_t,1>{part+
            quantization::iq1_row_scratch_bytes(size_t(std::max(dim_,inter_)))}),
         Storage::charged_size(std::array<size_t,3>{part,part,part})},device_);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (owner_!=std::thread::id{} || !std::atomic_load(&baseline_catalog_) || cold_transition_pool_)
            throw std::invalid_argument("cold transition reservation requires exact startup admission");
        cold_transition_.configure(bytes);
        cold_transition_pool_=std::move(pool);
        // Allocation succeeded: replace the future promise by its real owner.
        baseline_growth_->future_transition.store(0);
        refresh_cold_transition_admission_locked(true);
    }
    std::weak_ptr<AdaptiveMixedRegistry> weak=shared_from_this();
    budget_.set_before_allocation([weak]() -> common::PinnedExpertBudget::AllocationAdmission {
        auto self=weak.lock();
        if(!self)throw CapacityDeferred("expert registry unavailable during allocation");
        return self->begin_ordinary_allocation();
    });
    publish_future_resource_reserve();
}

void AdaptiveMixedRegistry::refresh_cold_transition_admission_locked(bool owner_boundary) {
    if(cold_transition_pool_)return; // Its physical bank replaces future-quota admission.
    const auto catalog=std::atomic_load(&baseline_catalog_);
    if (!catalog) return;
    const auto status=catalog->poll_status();
    const bool permitted=reserve_only_replacement_.active() && !stopping_ && !failed_.load() &&
        !metadata_failed_.load() && !mtp_transition_.load() &&
        pressure_.reserve_only && !common::blocks_admitted_maintenance(pressure_) &&
        status.reason!=common::VmmBaselineCatalog::Reason::source_failure &&
        status.reason!=common::VmmBaselineCatalog::Reason::metadata_failure &&
        status.reason!=common::VmmBaselineCatalog::Reason::stopped;
    const auto physical=budget_.physical_bytes();
    const auto steady=common::cold_transition_add(
        common::cold_transition_add(active_owned_bytes_,fallback_hidden_bytes_),
        common::cold_transition_add(fast_cached_bytes_,global_quality_retained_bytes_));
    // Only the execution owner inspects its retirement vector. The physical
    // equality also detects a release popped by the worker but not yet freed.
    const bool quiescent=owner_boundary && !promotion_loading_.load() && !fast_loading_.load() &&
        ready_.empty() && fast_ready_.empty() && releases_.empty() && retired_.empty() &&
        physical==steady && !status.replacement_pending_bytes && !status.pending_replacement_tokens;
    uint64_t cold=0;
    if (quiescent)
        for (const auto &entry:layers_)
            for (const auto &version:entry.second->active)
                if (version.format==1 && version.storage)
                    cold=common::cold_transition_add(cold,version.storage->charged_bytes());
    cold_transition_.observe(reserve_only_replacement_.generation(),permitted,quiescent,
        status.resident_bytes,physical,cold,status.replacement_reclaimed_bytes);
    if (cold_transition_allowed_locked())
        budget_.set_limit(size_t(std::max<uint64_t>(hot_cap_.load(),cold_transition_limit_locked())));
}

bool AdaptiveMixedRegistry::owner_control_cold_allowed_locked(const Key &key) const {
    if(!mtp_transition_.load() || !mtp_owner_control_tid_.load() ||
       key.layer!=owner_control_cold_key_.layer || key.expert!=owner_control_cold_key_.expert)return false;
    const auto intent=cold_demotions_.find(key);
    return intent!=cold_demotions_.end() && intent->second==owner_control_cold_version_ &&
        layers_.at(key.layer)->versions[key.expert]==owner_control_cold_version_;
}

void AdaptiveMixedRegistry::select_owner_control_cold(const Key &key) {
    std::lock_guard<std::mutex> lock(mutex_);
    if(!cold_transition_pool_)return;
    owner_control_cold_key_=key;
    owner_control_cold_version_=layers_.at(key.layer)->versions[key.expert];
    // Unpublished payloads have no graph readers. Return their scarce pool
    // loans on the worker; do not let unrelated READY consume both outputs.
    for(auto it=fast_ready_.begin();it!=fast_ready_.end();) {
        if(it->key.layer==key.layer && it->key.expert==key.expert){++it;continue;}
        releases_.push_back(std::move(it->version.storage));
        fast_outstanding_.erase(it->key);it=fast_ready_.erase(it);
    }
    wake_.notify_one();
}

bool AdaptiveMixedRegistry::cold_pool_allowed_locked() const {
    if(!cold_transition_pool_ || stopping_ || failed_.load() || metadata_failed_.load() ||
       (mtp_transition_.load() && !owner_control_cold_allowed_locked(owner_control_cold_key_)) ||
       common::blocks_admitted_maintenance(pressure_))return false;
    const auto catalog=std::atomic_load(&baseline_catalog_);
    if(!catalog)return false;
    using Reason=common::VmmBaselineCatalog::Reason;
    const auto reason=catalog->poll_status().reason;
    return reason!=Reason::source_failure && reason!=Reason::metadata_failure &&
        reason!=Reason::stopped && reason!=Reason::pressure_drain;
}

bool AdaptiveMixedRegistry::cold_transition_allowed_locked() const {
    if(cold_transition_pool_)return false;
    if (!cold_transition_.allowed() || stopping_ || failed_.load() || metadata_failed_.load() ||
        mtp_transition_.load() || !pressure_.reserve_only || common::blocks_admitted_maintenance(pressure_) ||
        !pressure_sample_valid_ ||
        std::chrono::steady_clock::now()-pressure_sample_at_>=std::chrono::seconds(2)) return false;
    const auto catalog=std::atomic_load(&baseline_catalog_);
    if (!catalog) return false;
    const auto status=catalog->poll_status();
    using Reason=common::VmmBaselineCatalog::Reason;
    return status.reason!=Reason::source_failure && status.reason!=Reason::metadata_failure &&
        status.reason!=Reason::stopped && status.reason!=Reason::pressure_drain;
}

uint64_t AdaptiveMixedRegistry::cold_transition_limit_locked() const {
    if (!cold_transition_allowed_locked()) return 0;
    const auto catalog=std::atomic_load(&baseline_catalog_);
    return cold_transition_.payload_limit(catalog->poll_status().resident_bytes);
}

void AdaptiveMixedRegistry::set_optional_workspace_loans(
    std::shared_ptr<common::OptionalWorkspaceLoans> loans) {
    std::lock_guard<std::mutex> transition_lock(mtp_transition_mutex_);
    auto previous = std::atomic_load(&optional_workspace_);
    if (previous && previous != loans && previous->outstanding_bytes())
        throw std::logic_error("cannot replace a booked workspace ledger");
    if (loans) {
        if (!shared_workspace_physical_)
            shared_workspace_physical_ = loans->shared_physical_ledger();
        else if (loans->shared_physical_ledger() != shared_workspace_physical_)
            loans->set_shared_physical_ledger(shared_workspace_physical_);
    }
    if (loans) {
        loans->set_fixed_unallocated_reserve(host_reserve + future_resource_reserve());
        loans->set_reserve_transition(mtp_transition_.load());
    }
    std::atomic_store(&optional_workspace_, std::move(loans));
}

void AdaptiveMixedRegistry::set_quality_workspace_loans(
    std::shared_ptr<common::OptionalWorkspaceLoans> loans) {
    std::lock_guard<std::mutex> transition_lock(mtp_transition_mutex_);
    auto previous = std::atomic_load(&quality_workspace_);
    if (previous && previous != loans && previous->outstanding_bytes())
        throw std::logic_error("cannot replace a booked workspace ledger");
    if (loans) {
        if (!shared_workspace_physical_)
            shared_workspace_physical_ = loans->shared_physical_ledger();
        else if (loans->shared_physical_ledger() != shared_workspace_physical_)
            loans->set_shared_physical_ledger(shared_workspace_physical_);
    }
    if (loans) {
        loans->set_fixed_unallocated_reserve(host_reserve + future_resource_reserve());
        loans->set_reserve_transition(mtp_transition_.load());
    }
    std::atomic_store(&quality_workspace_, std::move(loans));
}

void AdaptiveMixedRegistry::set_mtp_decode_workspace_loans(
    std::shared_ptr<common::OptionalWorkspaceLoans> loans) {
    std::lock_guard<std::mutex> transition_lock(mtp_transition_mutex_);
    auto previous = std::atomic_load(&mtp_decode_workspace_);
    if (previous && previous != loans && previous->outstanding_bytes())
        throw std::logic_error("cannot replace a booked workspace ledger");
    if (loans) {
        if (!shared_workspace_physical_)
            shared_workspace_physical_ = loans->shared_physical_ledger();
        else if (loans->shared_physical_ledger() != shared_workspace_physical_)
            loans->set_shared_physical_ledger(shared_workspace_physical_);
    }
    if (loans) {
        loans->set_fixed_unallocated_reserve(host_reserve + future_resource_reserve());
        loans->set_reserve_transition(mtp_transition_.load());
    }
    std::atomic_store(&mtp_decode_workspace_, std::move(loans));
}

void AdaptiveMixedRegistry::begin_mtp_reserve_transition() {
    std::lock_guard<std::mutex> transition_lock(mtp_transition_mutex_);
    if (mtp_transition_.exchange(true))
        throw std::logic_error("MTP transition already active");
    mtp_owner_control_tid_ = 0;
    if (!resident_mtp_bytes_.load() && !optional_owner_transition_)
        future_mtp_bytes_.store(mtp_reserve);
    ++mtp_epoch_;
    // Required vision/draft ownership outranks an optional future prompt.
    if (baseline_growth_->future_workspace.exchange(0))
        publish_future_resource_reserve();
    maintenance_state_->pressure.store(true);
    ++maintenance_state_->generation;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        paused_ = true;
        reserve_only_replacement_.reset();
        native_replacement_.cancel();
    }
    if (auto loans = std::atomic_load(&optional_workspace_))
        loans->set_reserve_transition(true);
    if (auto loans = std::atomic_load(&quality_workspace_))
        loans->set_reserve_transition(true);
    if (auto loans = std::atomic_load(&mtp_decode_workspace_))
        loans->set_reserve_transition(true);
    wake_maintenance();
}

void AdaptiveMixedRegistry::observe_transition_reclaim_credit() {
    if(!cold_transition_pool_)return;
    const auto catalog=std::atomic_load(&baseline_catalog_);
    cold_transition_pool_->credit_reclaimed(catalog?catalog->poll_status().replacement_reclaimed_bytes:0,
        budget_.successfully_freed_bytes());
}

common::PinnedExpertBudget::AllocationAdmission AdaptiveMixedRegistry::begin_ordinary_allocation() {
    struct Guard {
        std::shared_ptr<AdaptiveMixedRegistry> registry;
        std::unique_lock<std::mutex> funding;
        explicit Guard(std::shared_ptr<AdaptiveMixedRegistry> value)
            :registry(std::move(value)),funding(registry->transition_funding_mutex_) {}
    };
    auto guard=std::make_shared<Guard>(shared_from_this());
    // Observe at the OLD slot state, before any ordinary caller can spend
    // freshly released canonical/native storage. Excess history is discarded.
    observe_transition_reclaim_credit();
    const auto workspace_before=unallocated_execution_reserve();
    const auto sample=common::LinuxPressureProbe{}.sample();
    const auto workspace_after=unallocated_execution_reserve();
    const auto available=std::min(sample.available,sample.cgroup_headroom);
    std::lock_guard<std::mutex> lock(mutex_);
    if(stopping_ || common::blocks_admitted_maintenance(pressure_))
        throw CapacityDeferred("ordinary expert allocation cancelled by current pressure");
    const auto reserve=host_reserve+future_resource_reserve()+std::max(workspace_before,workspace_after);
    const auto room=available>reserve?available-reserve:0;
    const auto physical=budget_.physical_bytes();
    const auto cap=physical+std::min<uint64_t>(room,UINT64_MAX-physical);
    return {guard,cap}; // Held through actual ordinary Storage materialization.
}

void AdaptiveMixedRegistry::refresh_transition_pool_reserve(bool borrowing_output) {
    if(!cold_transition_pool_)return;
    const size_t part=size_t(dim_)*inter_/256*ggml_type_size(GGML_TYPE_IQ1_S);
    const auto output=Storage::charged_size(std::array<size_t,3>{part,part,part});
    const auto reserve=common::cold_output_refill_reserve(output,
        cold_transition_pool_->free_outputs(),borrowing_output);
    // Publish before a packed output can enter READY and before publication
    // releases originalC. Other allocators cannot spend this refill's room.
    baseline_growth_->future_transition.store(reserve);
    publish_future_resource_reserve();
}

void AdaptiveMixedRegistry::publish_future_resource_reserve() {
    std::lock_guard<std::mutex> publish_lock(future_reserve_publish_mutex_);
    const auto future = future_resource_reserve();
    if (monitor_)
        monitor_->set_future_reserve(future);
    for (const auto & loans : {std::atomic_load(&optional_workspace_),
                              std::atomic_load(&quality_workspace_),
                              std::atomic_load(&mtp_decode_workspace_)})
        if (loans)
            loans->set_fixed_unallocated_reserve(host_reserve + future);
}

bool AdaptiveMixedRegistry::reserve_workspace_forecast(uint64_t bytes) {
    if (!execution_owner_thread() || bytes > common::BaselineGrowthAdmission::workspace_forecast_max_bytes)
        throw std::logic_error("invalid workspace forecast owner or extent");
    if (bytes && (!baseline_ready() || severe_request_cancel()))
        return reserve_workspace_forecast(0);
    // Cancellation releases only a promise and must never wait behind disk IO.
    if (!bytes) {
        std::lock_guard<std::mutex> transition(mtp_transition_mutex_);
        if (baseline_growth_->future_workspace.exchange(0)) {
            ++mtp_epoch_; // Reject monitor samples from before cancellation.
            publish_future_resource_reserve();
        }
        return true;
    }
    if (baseline_growth_->future_workspace.load()==bytes) return true;
    // Ordinary allocation holds this guard through allocation/free. Never wait
    // for disk preparation on the inference owner merely to publish a hint.
    std::unique_lock<std::mutex> transition(mtp_transition_mutex_,std::try_to_lock);
    if (!transition.owns_lock() || mtp_transition_.load()) return false;
    std::unique_lock<std::mutex> funding(transition_funding_mutex_,std::try_to_lock);
    if (!funding.owns_lock()) return false;
    baseline_growth_->future_workspace.store(bytes);
    ++mtp_epoch_;
    publish_future_resource_reserve();
    return true;
}

bool AdaptiveMixedRegistry::commit_workspace_forecast(uint64_t target_capacity) {
    if (!execution_owner_thread() || !baseline_ready() || severe_request_cancel()) return false;
    std::unique_lock<std::mutex> transition(mtp_transition_mutex_,std::try_to_lock);
    if (!transition.owns_lock() || mtp_transition_.load()) return false;
    std::unique_lock<std::mutex> funding(transition_funding_mutex_,std::try_to_lock);
    if (!funding.owns_lock()) return false;
    const auto promised=baseline_growth_->future_workspace.load();
    std::shared_ptr<common::MandatoryWorkspaceBank> bank;
    {std::lock_guard<std::mutex> lock(baseline_growth_->bank_mutex);bank=baseline_growth_->bank;}
    if (!bank) return false;
    const auto current=bank->snapshot().capacity;
    if (!baseline_growth_->workspace_forecast_funded(current,target_capacity,
            baseline_growth_->physical_room().deficit)) return false;
    // Transfer the promise conservatively: increase bank reservation first,
    // then remove its duplicate future charge. No gap lets native growth spend
    // the same physical headroom. This allocates no payload or KV.
    if (!bank->resize_after_admission(target_capacity,promised)) return false;
    baseline_growth_->future_workspace.store(0);
    ++mtp_epoch_; // A monitor cannot publish the conservative double-charge window.
    publish_future_resource_reserve();
    return true;
}

// Fund a physical-owner migration without reopening inference between promise
// transfer and its final stream fence. The caller still owns finish/abort.
bool AdaptiveMixedRegistry::transfer_optional_workspace_to_bank(uint64_t capacity) {
    if(!execution_owner_thread() || !optional_owner_transition_ ||
        !mtp_transition_quiescent() || severe_request_cancel())return false;
    std::unique_lock<std::mutex> transition(mtp_transition_mutex_,std::try_to_lock);
    if(!transition.owns_lock())return false;
    std::unique_lock<std::mutex> funding(transition_funding_mutex_,std::try_to_lock);
    if(!funding.owns_lock())return false;
    std::shared_ptr<common::MandatoryWorkspaceBank> bank;
    {std::lock_guard<std::mutex> lock(baseline_growth_->bank_mutex);bank=baseline_growth_->bank;}
    if(!bank)return false;
    const auto current=bank->snapshot().capacity;
    const auto promised=baseline_growth_->future_optional.load();
    if(capacity<current || capacity-current!=promised)return false;
    const auto sample=common::LinuxPressureProbe{}.sample();
    if(mtp_materialization_deficit(std::min(sample.available,sample.cgroup_headroom),
        future_resource_reserve(),unallocated_execution_reserve(),host_reserve))return false;
    if(!bank->resize_after_admission(capacity,promised))return false;
    baseline_growth_->future_optional.store(0);
    ++mtp_epoch_;
    publish_future_resource_reserve();
    return true;
}

void AdaptiveMixedRegistry::begin_optional_owner_control_transition(uint64_t bytes) {
    // Reject before publishing optional state: an unrelated draft transition
    // must remain untouched, including its future reservation and owner token.
    if (bytes > (16ull << 30) || optional_owner_transition_ || mtp_transition_.load())
        throw std::logic_error("invalid optional model reservation");
    if (owner_ != std::thread::id{} && owner_ != std::this_thread::get_id() &&
        !maintenance_state_->stopping.load(std::memory_order_acquire))
        throw std::logic_error("optional control transition requires the execution owner");
    optional_owner_transition_ = true;
    baseline_growth_->future_optional.store(bytes);
    try {
        begin_mtp_owner_control_transition();
        publish_future_resource_reserve();
    } catch (...) {
        baseline_growth_->future_optional.store(0);
        optional_owner_transition_ = false;
        throw;
    }
}

void AdaptiveMixedRegistry::prepare_optional_materialization() {
    if (!optional_owner_transition_ || !mtp_transition_quiescent() ||
        mtp_owner_control_tid_.load() != long(syscall(SYS_gettid)) || owner_freeze_)
        throw std::logic_error("optional materialization requires its drained, unfrozen execution owner");
    const auto deficit_now = [&] {
        common::release_unused_host_heap();
        const auto sample = common::LinuxPressureProbe{}.sample();
        return mtp_materialization_deficit(std::min(sample.available, sample.cgroup_headroom),
            future_resource_reserve(), unallocated_execution_reserve(), host_reserve);
    };
    if (!deficit_now()) return; // Do not evict hot versions on the ordinary path.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    // No publication may race a retiring descriptor. This fence also makes
    // pre-existing retirement events collectible without binding a new owner.
    check(hipDeviceSynchronize());
    {
        std::lock_guard<std::mutex> lock(mutex_);
        cancel_pending_upgrades_locked(); // READY storage is freed on worker.
    }
    wake_.notify_one();
    struct Candidate { Key key; double frequency; uint64_t last; };
    std::pmr::vector<Candidate> candidates(owner_pool_->resource());
    for (const auto &entry : layers_)
        for (int expert = 0; expert < experts_; ++expert)
            if (entry.second->active[expert].storage) {
                const auto &use = entry.second->usage[expert];
                candidates.push_back({{entry.first, expert}, use.frequency, use.last_window});
            }
    std::sort(candidates.begin(), candidates.end(), [](const Candidate &a, const Candidate &b) {
        return a.frequency < b.frequency || (a.frequency == b.frequency && a.last < b.last);
    });
    // Ask the existing worker for a lower current tier. There is no hidden
    // compact/canonical fallback to install after group coverage is published.
    size_t next = 0;
    while (std::chrono::steady_clock::now() < deadline) {
        if (!mtp_transition_quiescent()) {
            // Only our selected prepaid cold preparation may temporarily
            // occupy the worker while this owner remains frozen.
            bool own_preparation;
            {std::lock_guard<std::mutex> lock(mutex_);
             own_preparation=fast_loading_.load() && owner_control_cold_allowed_locked(owner_control_cold_key_);}
            if(!own_preparation)throw std::runtime_error("optional materialization lost owner quiescence");
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }
        collect();
        const auto deficit = deficit_now();
        if (!deficit) return;
        bool candidate = false;
        Key key{};
        for (size_t inspected = 0; inspected < candidates.size(); ++inspected) {
            if (next == candidates.size()) next = 0;
            key = candidates[next++].key;
            const auto &active = layers_.at(key.layer)->active[key.expert];
            if (active.storage && active.format != 1) { candidate = true; break; }
        }
        if (candidate) {
            pressure_demotions_.erase(key); // Required materialization, not optional pressure work.
            select_owner_control_cold(key);
            if (lower_tier(key)) {
                check(hipStreamSynchronize(stream_));
                collect(); // Queue Storage, never unregister pinned payload here.
            } else {
                // Retain this transaction's key through queue/load/READY;
                // rotating would revoke the only worker permission we gave.
                --next;
            }
        } else {
            bool retiring = !retired_.empty();
            if (auto catalog = std::atomic_load(&baseline_catalog_)) {
                const auto status = catalog->poll_status();
                retiring = retiring || status.replacement_pending_bytes || status.pending_replacement_tokens;
            }
            // The last single-copy tier is mandatory residency, even though
            // its Storage uses the same accounting bank as former upgrades.
            if (!retiring) { prepare_mtp_materialization(); return; }
        }
        // A queued release or a retained graph/quality lease is not free RAM.
        // Wait boundedly for the worker, then take a fresh physical sample.
        const auto wait_until = std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(20));
        const auto before = budget_.physical_bytes();
        while (budget_.physical_bytes() >= before && std::chrono::steady_clock::now() < wait_until)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    throw std::runtime_error("optional model physical admission timed out after bounded payload retirement");
}

AdaptiveMixedRegistry::WorkspaceMaterialization AdaptiveMixedRegistry::prepare_workspace_materialization() {
    if (!optional_owner_transition_ || !mtp_transition_quiescent() || owner_freeze_ ||
        mtp_owner_control_tid_.load() != long(syscall(SYS_gettid)))
        return WorkspaceMaterialization::owner_draining;
    collect();
    const auto sample = common::LinuxPressureProbe{}.sample();
    const auto deficit = mtp_materialization_deficit(
        std::min(sample.available, sample.cgroup_headroom), future_resource_reserve(),
        unallocated_execution_reserve(), host_reserve);
    if (!deficit) return WorkspaceMaterialization::ready;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        cancel_pending_upgrades_locked();
    }
    // Retire at most one optional owner per scheduler slice. Never reclaim
    // the resident baseline and never wait for a loader or GPU event here.
    Key victim{};
    bool found = false;
    double frequency = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if(owner_control_cold_allowed_locked(owner_control_cold_key_)) {
            const auto &active=layers_.at(owner_control_cold_key_.layer)->active[owner_control_cold_key_.expert];
            if(active.storage && active.format!=1) {victim=owner_control_cold_key_;found=true;}
        }
    }
    const bool pinned=found;
    for (const auto &key : active_hot_keys_) {
        if(pinned)break;
        const auto &layer = *layers_.at(key.layer);
        if (!layer.active[key.expert].storage || layer.active[key.expert].format == 1) continue;
        if (!found || layer.usage[key.expert].frequency < frequency) {
            found = true; victim = key; frequency = layer.usage[key.expert].frequency;
        }
    }
    if (found) {
        pressure_demotions_.erase(victim);
        select_owner_control_cold(victim);
        (void)lower_tier(victim);
    }
    wake_.notify_one();
    bool retiring = !retired_.empty();
    if (auto catalog = std::atomic_load(&baseline_catalog_)) {
        const auto status = catalog->poll_status();
        retiring = retiring || status.replacement_pending_bytes || status.pending_replacement_tokens;
    }
    // An IQ1 resident is not an optional owner waiting to disappear. Defer
    // for a real lower-tier transition/retirement; otherwise report capacity.
    return found || retiring ? WorkspaceMaterialization::owner_draining :
        WorkspaceMaterialization::memory_pressure;
}

void AdaptiveMixedRegistry::finish_optional_owner_control_transition() {
    if (!optional_owner_transition_ || !mtp_transition_quiescent() ||
        mtp_owner_control_tid_.load() != long(syscall(SYS_gettid)))
        throw std::logic_error("optional model transition requires its drained execution owner");
    finish_mtp_reserve_transition();
    optional_owner_transition_ = false;
}

void AdaptiveMixedRegistry::begin_mtp_owner_control_transition() {
    if (owner_ != std::thread::id{} && owner_ != std::this_thread::get_id() &&
        !maintenance_state_->stopping.load(std::memory_order_acquire))
        throw std::logic_error("MTP control transition requires the execution owner");
    begin_mtp_reserve_transition();
    mtp_owner_control_tid_.store(long(syscall(SYS_gettid)), std::memory_order_release);
}

bool AdaptiveMixedRegistry::mtp_transition_quiescent() const noexcept {
    if (!mtp_transition_.load() || promotion_loading_.load() || fast_loading_.load() ||
        maintenance_state_->evaluators.load() != 0)
        return false;
    const bool owner_control =
        mtp_owner_control_tid_.load(std::memory_order_acquire) == long(syscall(SYS_gettid));
    if (!owner_control && maintenance_state_->foreground.load() != 0)
        return false;
    auto loans = std::atomic_load(&optional_workspace_);
    if (loans && loans->requires_workspace_drain() && loans->outstanding_bytes() != 0)
        return false;
    auto quality = std::atomic_load(&quality_workspace_);
    // A quality job must retire its GPU/private buffers on the same owner
    // before MTP control may repurpose memory, independent of quota category.
    if (quality && quality->outstanding_bytes() != 0)
        return false;
    auto mtp = std::atomic_load(&mtp_decode_workspace_);
    return !mtp || mtp->outstanding_bytes() == 0;
}

void AdaptiveMixedRegistry::prepare_mtp_materialization() {
    if (!mtp_transition_quiescent() || mtp_owner_control_tid_.load() != long(syscall(SYS_gettid)))
        throw std::logic_error("MTP materialization requires its quiescent control owner");
    // Source-index parsing and payload-free graph sizing have finished. Their
    // freed malloc pages are reclaimable host memory, not resident model state.
    if (common::release_unused_host_heap())
        std::fprintf(stderr, "[ds41-mtp-handoff] released unused host heap pages before physical admission\n");
    const auto sample = common::LinuxPressureProbe{}.sample();
    const auto deficit = mtp_materialization_deficit(
        std::min(sample.available, sample.cgroup_headroom), future_resource_reserve(),
        unallocated_execution_reserve(), host_reserve);
    if (deficit)
        throw std::runtime_error("MTP/optional materialization lacks physical headroom; resident expert fallback must be preserved");

}

void AdaptiveMixedRegistry::set_mtp_materialized_bytes(uint64_t actual) {
    std::lock_guard<std::mutex> transition_lock(mtp_transition_mutex_);
    if (!mtp_transition_quiescent() || actual > mtp_reserve)
        throw std::logic_error("invalid MTP materialization boundary");
    const uint64_t future = 0; // Unloaded MTP is not a permanent physical reservation.
    resident_mtp_bytes_.store(actual);
    future_mtp_bytes_.store(future);
    ++mtp_epoch_;
    publish_future_resource_reserve(); // Includes the independent cold-transition promise.

}

void AdaptiveMixedRegistry::finish_mtp_reserve_transition() {
    std::lock_guard<std::mutex> transition_lock(mtp_transition_mutex_);
    if (!mtp_transition_quiescent())
        throw std::logic_error("MTP transition not drained");
    // Optional owner transactions neither load nor unload the draft. Preserve
    // an existing startup draft promise even when its payload is not resident.
    baseline_growth_->finish_owner_reservation(optional_owner_transition_, resident_mtp_bytes_.load() != 0);
    publish_future_resource_reserve();
    ++mtp_epoch_; // Discard physical samples taken before complete allocation/free.
    {
        std::lock_guard<std::mutex> lock(mutex_);
        // An aborted transaction returns its extra reserved intent slot;
        // pending_demotions_ keeps the request for later ordinary scheduling.
        if(cold_demotions_.size()>32 && cold_demotions_.erase(owner_control_cold_key_)) {
            const auto key=owner_control_cold_key_;
            fast_requests_.erase(std::remove(fast_requests_.begin(),fast_requests_.end(),key),fast_requests_.end());
            for(auto it=fast_ready_.begin();it!=fast_ready_.end();) {
                if(it->key==key){releases_.push_back(std::move(it->version.storage));it=fast_ready_.erase(it);}
                else ++it;
            }
            fast_outstanding_.erase(key);
            wake_.notify_one();
        }
        owner_control_cold_key_={-1,-1};
        owner_control_cold_version_=UINT64_MAX;
        pressure_pending_ = false; // A queued pre-finish quiet decision is stale too.
        paused_ = true;
        maintenance_state_->pressure.store(true);
    }
    if (auto loans = std::atomic_load(&optional_workspace_))
        loans->set_reserve_transition(false);
    if (auto loans = std::atomic_load(&quality_workspace_))
        loans->set_reserve_transition(false);
    if (auto loans = std::atomic_load(&mtp_decode_workspace_))
        loans->set_reserve_transition(false);
    mtp_owner_control_tid_ = 0;
    mtp_transition_.store(false);
    // Retain pressure/pause until a fresh monitor sample authorizes recovery.
}

void AdaptiveMixedRegistry::bind_mandatory_workspace(
    std::shared_ptr<common::MandatoryWorkspaceBank> bank) {
    if (!bank)
        throw std::invalid_argument("null mandatory workspace bank");
    std::lock_guard<std::mutex> lock(mutex_);
    if (mandatory_workspace_bank_ && mandatory_workspace_bank_ != bank)
        throw std::logic_error("replace mandatory workspace only after model teardown");
    mandatory_workspace_bank_ = std::move(bank);
    std::atomic_store(&maintenance_state_->workspace, mandatory_workspace_bank_);
    baseline_growth_->bind_bank(mandatory_workspace_bank_);
    // The bank is the already-admitted inference promise, not optional cache
    // growth. Freezing it during promotion hysteresis deadlocks progress: even
    // tiny HC constants cannot allocate, while reclamation waits for this job.
    mandatory_workspace_bank_->pause(stopping_ || failed_.load() || metadata_failed_.load());
}

void AdaptiveMixedRegistry::notify_pressure(const common::LinuxPressureDecision &decision,
                                             const common::LinuxPressureSample *sample) {
    auto catalog = std::atomic_load(&baseline_catalog_);
    // Reclaim optional upgrades first. Baseline holes interrupt serving and
    // are justified only after optional owners have actually retired and a
    // subsequent physical sample still reports a host-reserve deficit.
    if (decision.severe && decision.reclaim_bytes && budget_.stats()[0] == 0 && catalog) {
        severe_cancel_.store(true, std::memory_order_release);
        // Preserve every last resident fallback. The scheduler defers model
        // work under severe pressure while optional owners are retired.
        wake_.notify_one();
    }
    if (catalog) {
        if (!decision.pause_promotions && !decision.severe)
            catalog->recover_with_headroom(decision.optional_headroom);
        catalog->set_recovery_allowed(!decision.pause_promotions && !decision.severe);
    } else if (!decision.pause_promotions && !decision.severe)
        severe_cancel_ = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        pressure_ = decision;
        reserve_only_replacement_.observe(budget_.physical_bytes(), decision, mtp_transition_.load());
        if (reserve_only_replacement_.active()) {
            hot_cap_.store(size_t(reserve_only_replacement_.ceiling()));
            budget_.set_limit(size_t(reserve_only_replacement_.ceiling()));
        }
        if(sample) {
            pressure_sample_=*sample;
            pressure_sample_valid_=true;
            pressure_sample_at_=std::chrono::steady_clock::now();
        }
        pressure_pending_ = true;
        maintenance_state_->pressure.store(common::blocks_admitted_maintenance(decision) ||
                                               mtp_transition_.load(),
                                           std::memory_order_seq_cst);
        if (common::blocks_admitted_maintenance(decision))
            maintenance_state_->generation.fetch_add(1, std::memory_order_acq_rel);
        paused_ = mtp_transition_.load() || decision.pause_promotions || decision.severe ||
                  metadata_failed_.load(std::memory_order_relaxed);
        if(native_replacement_.id() && !native_replacement_valid_locked(native_candidate_,native_replacement_.id()))native_replacement_.cancel();
        if (decision.pause_promotions || decision.severe)
            cancel_pending_upgrades_locked(reserve_only_replacement_.active());
        if (mandatory_workspace_bank_)
            mandatory_workspace_bank_->pause(stopping_ || failed_.load() ||
                                             metadata_failed_.load());
        refresh_cold_transition_admission_locked();
    }
    wake_.notify_one();
}

} // namespace luce::deepseek4
