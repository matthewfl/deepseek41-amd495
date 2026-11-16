#pragma once
#include "expert_churn_test_policy.h"
#include "pressure_demotion_policy.h"
#include "../common/serving_profile.h"
// Interface and owned state for the mixed-precision expert registry.
// The inference owner selects ready versions; source I/O and preparation run on
// workers. The expert_registry_*.cpp files separate policy, publication, memory,
// quality, maintenance and shutdown without introducing a second execution path.
#include "../common/linux_memory_pressure.h"
#include "../common/baseline_growth_admission.h"
#include "../common/cold_transition_admission.h"
#include "../common/mandatory_workspace_bank.h"
#include "../common/pinned_expert_storage.h"
#include "../common/pinned_owner_pool.h"
#include "../common/optional_workspace_loans.h"
#include "../common/pinned_shared_owner.h"
#include "../common/resident_published_roster.h"
#include "../common/vmm_baseline_catalog.h"
#include "../common/canonical_expert_file.h"
#include "adaptive_hot_policy.h"
#include "expert_promotion_policy.h"
#include "expert_route_frequency.h"
#include "../common/expert_usage_snapshot.h"
#include <cstdlib>
#include <cstring>
#include "../common/reserve_only_replacement.h"
#include "../common/cold_pair_queue.h"
#include "../common/native_replacement_receipt.h"
#include "mtp_memory_admission.h"
#include "ggml-cuda.h"
#include "sequence_evidence_identity.h"
#include "adaptive_compact_capacity.h"
#include "expert_maintenance.h"
#include "expert_rollback.h"
#include "expert_sample_worker.h"
#include "expert_sample_journal.h"
#include "../../deps/llama.cpp/ggml/src/ggml-cuda/ds41-sample-layout.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <functional>
#include <map>
#include <set>
#include <sys/syscall.h>
#include <thread>

namespace luce::common { struct PagedMtpCohortRows; }

namespace luce::deepseek4 {
class AdaptiveMixedRegistry : public std::enable_shared_from_this<AdaptiveMixedRegistry> {
  public:
    struct CapacityDeferred : std::runtime_error {
        using std::runtime_error::runtime_error;
    };
    struct SourceInvalid : std::runtime_error {
        using std::runtime_error::runtime_error;
    };
    using Storage = common::PinnedExpertStorage;
    using Loader = std::function<std::shared_ptr<Storage>(int, int, common::PinnedExpertBudget &)>;
    struct IncumbentSnapshot {
        std::array<uintptr_t, 3> pointers{};
        std::array<size_t, 3> bytes{};
        std::shared_ptr<const void> owner;
        uint64_t version = 0;
        bool cpu_readable = false;
        std::shared_ptr<const common::CanonicalExpertFile> canonical_file;
    };
    struct Usage {
        uint64_t count = 0, hot_count = 0, last_window = 0;
        // Published by the journal consumer, not read from owner-only tables
        // by HTTP telemetry threads.
        uint64_t observed_version = 0;
        int observed_format = 16;
        double frequency = 0;
        ExpertPromotionEvidence promotion;
    };
    struct PhaseTimings {
        uint64_t collect_ns = 0, pressure_ns = 0, journal_ns = 0, policy_ns = 0, publish_ns = 0,
                 after_ns = 0;
        size_t wanted = 0;
    };
    struct BaselineReclaimEvidence {
        uint64_t sequence = 0, reclaimed_before = 0;
        size_t optional_booked = 0, optional_physical = 0, requested_bytes = 0;
    };
    common::ExpertUsageSnapshot expert_usage_snapshot() const;
    struct FastStats {
        uint64_t prepared=0,published=0,evicted=0,deferrals=0,failures=0,dropped=0,hints=0;
        size_t queued=0,ready=0,cached=0,cached_bytes=0;
    };
    struct Stats {
        uint64_t steps = 0, published = 0, demoted = 0, load_failures = 0, loaded_bytes = 0,
                 published_bytes = 0, reclaimed_bytes = 0, worker_tid = 0, owner_tid = 0;
        size_t queued = 0, ready = 0, retired = 0, hot_bytes = 0, hot_versions = 0;
        uint64_t routed_total = 0, hot_total = 0, window_routes = 0, window_hot = 0,
                 capacity_deferrals = 0;
        uint64_t compact_published = 0, samples_offered = 0, samples_dropped = 0,
                 idle_evaluated = 0;
        bool maintenance_failed = false;
        // Materialized optional payload only; hot_bytes also includes booked admission.
        size_t optional_physical_bytes = 0;
        BaselineReclaimEvidence baseline_reclaim;
        common::NativeReplacementReceipt::Stats native_replacement{};
        ExpertChurnTestPolicy test_churn{};
        FastStats fast{};
        // Resident payloads only. Legacy hot_bytes is the charged allocation
        // budget (all tiers, preparation and retirement), not native residency.
        // Logical resident tier sizes; pool aliases are included here but their
        // backing is counted once, separately, by transition_pool.
        size_t native_resident_bytes = 0, resident_owned_bytes = 0;
        common::PinnedTransitionPool::Stats transition_pool{};
        size_t pressure_demotions = 0;
    };

    // Nonblocking demand hint. No source access, allocation of expert payloads
    // or GPU wait occurs here; missing IQ1 continues on resident IQ2 fallback.
    bool request_fast_expert(int layer,int expert);
    FastStats fast_stats() const;
    std::shared_ptr<const void> ready_fast_expert_owner(int layer,int expert) const;

    struct PendingGlobalQuality {
        uint64_t id = 0;
        int layer = -1, expert = -1;
        uint64_t previous_version = 0, published_version = 0;
        explicit operator bool() const noexcept { return id != 0; }
    };
    struct QualityVerdict {
        uint64_t sequence = 0;
        int layer = -1, expert = -1;
        char outcome[32]{};
        double current_incumbent = 0, current_candidate = 0, older_incumbent = 0,
               older_candidate = 0;
    };
    struct MaintenanceSnapshot {
        Stats owner{};
        QualityVerdict quality{};
        bool owner_valid = false, sampler_present = false, stopping = false, poisoned = false,
             severe_cancel = false;
        uint64_t samples_offered = 0, samples_dropped = 0, idle_evaluated = 0;
        bool sampler_failed = false;
        uint64_t idle_cancelled = 0, idle_errors = 0, idle_dwell_resets = 0;
        uint64_t sample_train_request_transitions = 0, sample_validation_request_transitions = 0;
        uint64_t sample_records_processed = 0, sample_request_transitions = 0,
                 sample_focus_dropped = 0, sample_focus_replaced = 0, sample_duplicate_dropped = 0,
                 sample_request_cap_dropped = 0;
        common::VmmBaselineCatalog::Status baseline{};
        bool sequence_quality_enabled = false, sequence_baseline_ready = false;
        uint64_t sequence_pending_id = 0, sequence_confirmed = 0, sequence_rolled_back = 0;
        size_t sequence_retained_bytes = 0;
        common::LinuxPressureSample memory_sample{};
        common::LinuxPressureDecision memory_decision{};
        bool memory_sample_valid=false,workspace_bound=false,maintenance_paused=true;
        uint64_t memory_sample_age_ms=0,workspace_capacity=0,workspace_physical=0,
                 workspace_unallocated=16ull<<30,future_mtp_reserved=0,host_reserved=8ull<<30,
                 future_workspace_reserved=0,future_resource_reserved=0;
    };

  private:
    std::shared_ptr<common::PinnedOwnerPool> owner_pool_;
    std::shared_ptr<maintenance::IdleState> maintenance_state_;
    std::shared_ptr<common::BaselineGrowthAdmission> baseline_growth_;
    uint64_t maintenance_request_hash_ = 0, maintenance_start_position_ = 0;
    uint64_t capture_request_ = 0, capture_generation_ = 0, compact_published_ = 0;
    std::shared_ptr<maintenance::SampleWorker> sample_worker_;
    std::shared_ptr<common::VmmBaselineCatalog> baseline_catalog_;
    std::shared_ptr<const common::CanonicalExpertFile> canonical_file_;
    std::atomic<bool> demand_bound_{false};
    std::shared_ptr<common::OptionalWorkspaceLoans> optional_workspace_;
    std::shared_ptr<common::OptionalWorkspaceLoans> quality_workspace_;
    std::shared_ptr<common::OptionalWorkspaceLoans> mtp_decode_workspace_;
    std::shared_ptr<common::OptionalWorkspaceLoans::SharedPhysicalLedger>
        shared_workspace_physical_;
    common::LinuxPressureSample monitor_sample_;
    std::mutex mtp_transition_mutex_;
    std::atomic<bool> mtp_transition_{false}, promotion_loading_{false}, fast_loading_{false};
    std::atomic<long> mtp_owner_control_tid_{0};
    std::atomic<uint64_t> &future_mtp_bytes_;
    std::mutex future_reserve_publish_mutex_;
    void publish_future_resource_reserve();
    void refresh_transition_pool_reserve(bool borrowing_output=false);
    std::mutex transition_funding_mutex_;
    void observe_transition_reclaim_credit();
    common::PinnedExpertBudget::AllocationAdmission begin_ordinary_allocation();
    bool optional_owner_transition_ = false; // serialized execution owner only
    uint64_t future_resource_reserve() const noexcept {
        return baseline_growth_->future_reserve();
    }
    std::atomic<uint64_t> resident_mtp_bytes_{0}, mtp_epoch_{0};
    uint64_t monitor_mtp_epoch_ = 0; // Only accessed on monitor thread.

    std::mutex shutdown_mutex_;
    bool shutdown_complete_ = false;
    Stats publish_owner_stats_locked(); // mutex_ held; owner thread only
    mutable std::mutex metrics_mutex_;
    MaintenanceSnapshot metrics_;
    std::atomic<bool> severe_cancel_{false};
    std::thread coverage_worker_;
    size_t baseline_group_experts_ = 2;
    struct Version {
        std::array<uintptr_t, 6> pointers{};
        std::shared_ptr<Storage> storage;
        uint8_t format = 16;
        std::optional<double> compact_error;
        const sequence_quality::ContentId *evidence_id =
            nullptr; // Coupled to aliasing storage owner.
    };
    bool global_quality_enabled_ = false, global_quality_baseline_ready_ = false;
    uint64_t global_quality_next_id_ = 0;
    PendingGlobalQuality global_quality_pending_;
    Version global_quality_previous_;
    std::shared_ptr<const void> global_quality_canonical_lease_;
    size_t global_quality_retained_bytes_ = 0;
    ExpertPromotionReferences promotion_references_;
    double promotion_score(const AdaptiveExpertKey &) const;
    double promotion_score_locked(const AdaptiveExpertKey &) const;
    void publish_global_quality_metrics(bool confirmed = false, bool rolled_back = false);
    // One immutable, whole-group ownership proof published only after the
    // layer descriptor copy is complete. Shared with the baseline catalog.
    struct BaselineGroupCoverage {
        std::pmr::vector<Version> versions;
        explicit BaselineGroupCoverage(std::pmr::memory_resource *r) : versions(r) {}
    };
    struct Layer {
        void *pointers = nullptr, *formats = nullptr;
        // Separate tables, never aliases of the full model's published roster.
        // Layout [3*experts,6], with logical IDs bank*experts+expert.
        void *profile_pointers = nullptr, *profile_formats = nullptr;
        void *profile_staging = nullptr;
        bool owns_profile_tables = false;
        std::pmr::vector<Version> baseline, preferred, active;
        std::pmr::vector<std::shared_ptr<const BaselineGroupCoverage>> baseline_coverage;
        std::pmr::vector<Usage> usage;
        std::pmr::vector<uint64_t> versions;
        std::pmr::vector<ExpertRollbackHistory> rollback_history;
        explicit Layer(std::pmr::memory_resource *r)
            : baseline(r), preferred(r), active(r), baseline_coverage(r), usage(r), versions(r), rollback_history(r) {}
        void *staging = nullptr;
        hipEvent_t copied = nullptr;
        uint64_t epoch = 0, profile_epoch = 0;
        std::array<uint64_t, 8> sample_control{};
        maintenance::SampleJournalCursor sample_cursor;
        uint64_t prefill_epoch = 0;
        void *prefill_device = nullptr, *prefill_staging = nullptr;
        std::function<bool(void *, uint64_t, hipStream_t)> prefill_publish;
        ~Layer() {
            if (copied) {
                (void)hipEventSynchronize(copied);
                (void)hipEventDestroy(copied);
            }
            if (profile_staging) (void)hipHostFree(profile_staging);
            if (owns_profile_tables && profile_pointers) (void)hipFree(profile_pointers);
            if (owns_profile_tables && profile_formats) (void)hipFree(profile_formats);
            if (staging)
                (void)hipHostFree(staging);
            if (prefill_staging)
                (void)hipHostFree(prefill_staging);
            if (prefill_device)
                (void)hipFree(prefill_device);
        }
    };
    using Key = AdaptiveExpertKey;
    struct PrefillLeaseState {
        std::shared_ptr<AdaptiveMixedRegistry> registry;
        std::pmr::vector<std::shared_ptr<const void>> leases;
        PrefillLeaseState(std::shared_ptr<AdaptiveMixedRegistry> r,
                          std::pmr::memory_resource *memory)
            : registry(std::move(r)), leases(memory) {}
    };
    enum class TransactionPurpose { inspection, speculation };
    struct OwnerFreezeState {
        TransactionPurpose purpose = TransactionPurpose::inspection;
        std::shared_ptr<AdaptiveMixedRegistry> registry;
        std::shared_ptr<void> backup_owner;
        void *backup = nullptr;
        size_t bytes = 0;
        uint64_t q1_forwards = 0, batch_forwards = 0;
        bool invalid_forward = false, keep_journal = false;
        bool cohort_evaluated = false;
        // rows, slots, then four (physical slot,generation,request,position,width).
        std::array<uint64_t,26> cohort_descriptor{};
        std::pmr::vector<std::shared_ptr<const void>> leases;
        OwnerFreezeState(std::shared_ptr<AdaptiveMixedRegistry> owner, std::shared_ptr<void> memory,
                         void *data, size_t size, std::pmr::memory_resource *resource)
            : registry(std::move(owner)), backup_owner(std::move(memory)), backup(data),
              bytes(size), leases(resource) {}
        ~OwnerFreezeState() { registry->release_owner_freeze(this); }
    };
    OwnerFreezeState *owner_freeze_ = nullptr;
    struct PagedJournalState {
        std::pmr::vector<uint64_t> backup;
        std::array<ds41_sample_row, DS41_SAMPLE_MAX_ROWS> rows{};
        explicit PagedJournalState(std::pmr::memory_resource *r, size_t words)
            : backup(words, 0, r) {}
    };
    std::shared_ptr<PagedJournalState> paged_journal_;
    bool paged_journal_mode_ = false;
    std::array<ds41_sample_row,DS41_SAMPLE_MAX_ROWS> verification_rows_{};

    struct Ready {
        Key key;
        Version version;
        uint64_t expected_version = UINT64_MAX;
        uint64_t rollback_operation = 0;
        uint64_t native_replacement = 0;
    };
    struct Retired {
        std::shared_ptr<Storage> storage;
        hipEvent_t event = nullptr;
    };
    struct RollbackOperation {
        RollbackStatus status;
        std::string current_id;
        bool intent = false, intent_durable = false, commit = false, abort = false;
        RollbackState completion = RollbackState::stale;
    };
    std::array<RollbackOperation, 8> rollback_operations_{};
    BaselineReclaimEvidence baseline_reclaim_evidence_;
    uint64_t rollback_serial_ = 0;
    // Last eight actual durable-discovery observations. No per-expert payload
    // history, and absence after rotation is explicitly not evidence.
    RollbackRecoveryHistory rollback_recovery_;
    std::function<std::shared_ptr<Storage>(int, int, const std::string &,
                                           const maintenance::IdleLease &)>
        rollback_loader_;
    std::function<void(const RollbackStatus &, const std::string &, bool, bool,
                       const maintenance::IdleLease &)>
        rollback_writer_;
    bool process_rollback_worker();
    void set_rollback_failure(uint64_t, RollbackState, const std::string &);
    int dim_, inter_, experts_, device_;
    std::atomic<size_t> hot_cap_;
    size_t active_hot_ = 0, active_owned_bytes_ = 0, fallback_hidden_bytes_ = 0, version_bytes_ = 0,
           pending_reserved_ = 0;
    std::pmr::vector<Key> active_hot_keys_;
    CompactCapacityIntent compact_capacity_;
    ExpertChurnTestPolicy test_churn_{std::getenv("LUCE_DS41_TEST_EXPERT_CHURN_SEED")};
    void inject_test_expert_churn();
    bool auto_promote_ = true;
    PhaseTimings phases_;
    template <class F> static void timed(uint64_t &counter, F &&fn) {
        const auto start = std::chrono::steady_clock::now();
        struct Guard {
            uint64_t &counter;
            std::chrono::steady_clock::time_point start;
            ~Guard() {
                counter += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        std::chrono::steady_clock::now() - start)
                                        .count());
            }
        } guard{counter, start};
        fn();
    }
    common::PinnedExpertBudget budget_;
    Loader load_;
    struct LayerDelete {
        std::pmr::memory_resource *r;
        void operator()(Layer *p) const {
            if (p) {
                p->~Layer();
                r->deallocate(p, sizeof(Layer), alignof(Layer));
            }
        }
    };
    std::pmr::map<int, std::unique_ptr<Layer, LayerDelete>> layers_;
    mutable std::mutex mutex_;
    std::condition_variable wake_;
    struct NativeRequest {Key key;uint64_t replacement=0;};
    std::pmr::deque<NativeRequest> requests_;
    std::pmr::deque<Ready> ready_;
    std::pmr::deque<std::shared_ptr<Storage>> releases_;
    struct FastEntry {Version version;uint64_t last_use=0,count=0;};
    std::pmr::deque<Key> fast_requests_;
    std::pmr::deque<Ready> fast_ready_;
    std::pmr::set<Key> fast_outstanding_;
    std::pmr::map<Key,std::chrono::steady_clock::time_point> fast_retry_until_;
    std::pmr::map<Key,FastEntry> fast_versions_;
    // Owner-requested resident demotions share IQ1 preparation, not its cache.
    std::pmr::map<Key,uint64_t> cold_demotions_;
    std::weak_ptr<common::VmmExpertArena::Group> cold_pair_original_;
    uint64_t cold_pair_reclaimed_before_=0;
    size_t cold_pair_bytes_=0;
    Key cold_pair_key_{-1,-1};
    std::shared_ptr<common::PinnedTransitionPool> cold_transition_pool_;
    // Published by the execution owner under mutex_; workers never inspect
    // optional_owner_transition_, which belongs exclusively to that owner.
    Key owner_control_cold_key_{-1,-1};
    uint64_t owner_control_cold_version_=UINT64_MAX;
    bool owner_control_cold_allowed_locked(const Key &) const;
    void select_owner_control_cold(const Key &);
    bool cold_pool_allowed_locked() const;
    FastStats fast_counters_;
    uint64_t fast_clock_=0;
    size_t fast_cached_bytes_=0,fast_capacity_need_=0;
    bool fast_work_allowed_locked() const {
        return !paused_ || cold_pool_allowed_locked() || cold_transition_allowed_locked() ||
            (reserve_only_replacement_.active() && compact_replacement_allowed_locked());
    }
    bool fast_work_due_locked() const {
        if(!fast_work_allowed_locked() || fast_requests_.empty() ||
           (!mtp_transition_.load() && fast_ready_.size()>=2))return false;
        auto index=common::cold_pair_queue_index(fast_requests_,cold_pair_key_.layer,cold_pair_key_.expert);
        if(mtp_transition_.load()) {
            index=0;
            while(index<fast_requests_.size() && !owner_control_cold_allowed_locked(fast_requests_[index]))++index;
            if(index==fast_requests_.size())return false;
        }
        const auto retry=fast_retry_until_.find(fast_requests_[index]);
        return retry==fast_retry_until_.end() || retry->second<=std::chrono::steady_clock::now();
    }
    size_t fast_preparation_bytes() const;
    bool process_fast_worker();
    bool lower_tier(const Key &);
    void schedule_cold_pairs();
    size_t maintain_fast_experts(size_t reclaim=0);
    bool publish_fast_version(const Key &,Version,bool evict=false);
    std::pmr::set<Key> outstanding_, pending_demotions_, retry_pending_;
    std::pmr::map<Key,uint64_t> pressure_demotions_;
    std::pmr::vector<PendingPressureRetirement> pressure_retirements_;
    void cancel_recovered_pressure_demotions_locked();
    void cancel_pressure_demotion_locked(const Key &);
    std::pmr::map<Key, std::chrono::steady_clock::time_point> retry_until_;
    std::pmr::map<Key, unsigned> retry_attempts_;
    std::pmr::map<Key, double> wanted_;
    std::pmr::vector<Retired> retired_;
    std::thread worker_;
    std::unique_ptr<common::LinuxPressureMonitor> monitor_;
    bool stopping_ = false, paused_ = false;
    const bool normalized_route_frequency_=[] {
        const char *value=std::getenv("LUCE_DS41_NORMALIZE_ROUTE_FREQUENCY");
        return value && std::strcmp(value,"1")==0;
    }();
    common::ReserveOnlyReplacement reserve_only_replacement_;
    common::ColdTransitionAdmission cold_transition_;
    void refresh_cold_transition_admission_locked(bool owner_boundary=false);
    bool cold_transition_allowed_locked() const;
    uint64_t cold_transition_limit_locked() const;
    common::NativeReplacementReceipt native_replacement_;
    Key native_candidate_{-1,-1}, native_victim_{-1,-1};
    uint64_t native_candidate_version_=0, native_victim_version_=0;
    std::weak_ptr<Storage> native_victim_storage_;
    bool native_victim_demoted_=false;
    std::chrono::steady_clock::time_point native_replacement_until_{};
    bool native_replacement_valid_locked(const Key &key,uint64_t id,bool ready=false) const {
        const auto target=layers_.find(key.layer);
        const bool current=target!=layers_.end() && key==native_candidate_ &&
            target->second->versions[key.expert]==native_candidate_version_ &&
            target->second->active[key.expert].format!=4;
        const auto victim=layers_.find(native_victim_.layer);
        const bool victim_current=victim!=layers_.end() &&
            victim->second->versions[native_victim_.expert]==native_victim_version_ &&
            (native_victim_demoted_ ? victim->second->active[native_victim_.expert].format!=4
                : victim->second->active[native_victim_.expert].format==4 &&
                  victim->second->active[native_victim_.expert].storage==native_victim_storage_.lock());
        const bool healthy=victim_current && reserve_only_replacement_.active() && compact_replacement_allowed_locked() && pressure_sample_valid_ &&
            std::chrono::steady_clock::now()-pressure_sample_at_<std::chrono::seconds(2) &&
            std::chrono::steady_clock::now()<native_replacement_until_;
        return ready ? native_replacement_.ready(id,reserve_only_replacement_.generation(),budget_.stats()[0],healthy,current,compact_capacity_.bytes!=0)
            : native_replacement_.valid(id,reserve_only_replacement_.generation(),budget_.stats()[0],healthy,current,compact_capacity_.bytes!=0);
    }
    void schedule_native_replacement();
    bool compact_replacement_allowed_locked() const {
        return reserve_only_replacement_.permits(budget_.stats()[0]) &&
               common::compact_replacement_allowed(
                   paused_, pressure_, stopping_, mtp_transition_.load(),
                   failed_.load() || metadata_failed_.load());
    }
    std::shared_ptr<common::MandatoryWorkspaceBank> mandatory_workspace_bank_;
    std::atomic<bool> failed_{false};
    common::LinuxPressureDecision pressure_{};
    common::LinuxPressureSample pressure_sample_{};
    bool pressure_sample_valid_=false;
    std::chrono::steady_clock::time_point pressure_sample_at_{};
    bool pressure_pending_ = false;
    uint64_t capacity_deferrals_ = 0;
    uint64_t failures_ = 0, published_ = 0, demoted_ = 0, sequence_ = 0, loaded_bytes_ = 0,
             published_bytes_ = 0, reclaimed_bytes_ = 0, owner_tid_ = 0;
    std::atomic<uint64_t> worker_tid_{0};
    std::atomic<bool> metadata_failed_{false};
    std::thread::id owner_{};
    hipStream_t stream_ = nullptr;
    hipEvent_t last_use_ = nullptr, sampled_ = nullptr;
    void *journal_ = nullptr;
    uint64_t *snapshot_ = nullptr;
    size_t journal_count_ = 0, journal_stride_ = 0;
    bool sampling_ = false;
    uint64_t snapshot_sequence_ = 0, snapshot_request_ = 0, snapshot_generation_ = 0;
    uint64_t usage_snapshot_sequence_ = 0; // mutex_ protects telemetry copy
    std::chrono::steady_clock::time_point usage_snapshot_at_{};
    uint64_t routed_total_ = 0, hot_total_ = 0, window_routes_ = 0, window_hot_ = 0;
    static constexpr uint64_t host_reserve = 8ull << 30;
    uint64_t mtp_reserve = 8ull << 30;
    static void check(hipError_t e) {
        if (e != hipSuccess)
            throw std::runtime_error(hipGetErrorString(e));
    }
    void owner(hipStream_t stream);
    void release_owner_freeze(OwnerFreezeState *state) noexcept;
    hipError_t refresh_journal_epochs(hipStream_t stream) noexcept;
    std::shared_ptr<void> acquire_transaction(hipStream_t stream,
        std::shared_ptr<void> backup_owner, void *backup, size_t bytes,
        TransactionPurpose purpose);
    size_t expected_bytes(int slot) const { return size_t(dim_) * inter_ / (slot < 3 ? 2 : 32); }
    void validate(const Version &v) const;
    void release_on_worker(std::shared_ptr<Storage> value);
    void cancel_pending_upgrades_locked(bool preserve_compact = false);
    void work();
    bool layer_has_owned_version(const Key &key) const;
    bool install(const Key &key, Version version, bool demotion, bool preferred_restore = false, uint64_t native_replacement = 0);
    void collect();
    void publish_baseline_replacements();
    void consume_journal();
    // Owner boundary only. A compact intent may displace a native overlay,
    // never a learned preferred fallback. Keep one demotion pending and wait
    // for actual event retirement/budget refund before asking for another.
    void schedule_compact_capacity();
    void schedule_wanted();

    void consume_pressure();
    uint64_t unallocated_execution_reserve();
    void apply_demotions();

    void publish_ready_versions();

  public:
    template <class... Args>
    static std::shared_ptr<AdaptiveMixedRegistry> create_pinned(Args &&...args) {
        auto arena = common::PinnedOwnerPool::create();
        auto *r = arena->resource();
        void *memory = r->allocate(sizeof(AdaptiveMixedRegistry), alignof(AdaptiveMixedRegistry));
        AdaptiveMixedRegistry *p;
        try {
            p = new (memory) AdaptiveMixedRegistry(std::forward<Args>(args)..., arena);
        } catch (...) {
            r->deallocate(memory, sizeof(AdaptiveMixedRegistry), alignof(AdaptiveMixedRegistry));
            throw;
        }
        return std::shared_ptr<AdaptiveMixedRegistry>(p, [arena](AdaptiveMixedRegistry *p) {
            p->~AdaptiveMixedRegistry();
            arena->resource()->deallocate(p, sizeof(AdaptiveMixedRegistry),
                                          alignof(AdaptiveMixedRegistry));
        });
    }
    size_t owner_metadata_capacity() const { return owner_pool_->capacity(); }
    size_t owner_metadata_used() const { return owner_pool_->upstream_used(); }
    AdaptiveMixedRegistry(int dim, int inter, int experts, size_t hot_cap, Loader load,
                          int device = 0, bool monitor_pressure = true, bool auto_promote = true,
                          std::shared_ptr<common::PinnedOwnerPool> owner_pool = {})
        : AdaptiveMixedRegistry(dim, inter, experts, hot_cap, std::move(load), device,
                                monitor_pressure, auto_promote, StartupMtpReservation{},
                                std::move(owner_pool)) {}
    AdaptiveMixedRegistry(int dim, int inter, int experts, size_t hot_cap, Loader load,
                          int device, bool monitor_pressure, bool auto_promote,
                          StartupMtpReservation startup,
                          std::shared_ptr<common::PinnedOwnerPool> owner_pool = {})
        : owner_pool_(owner_pool ? std::move(owner_pool) : common::PinnedOwnerPool::create()),
          maintenance_state_(common::pinned_shared_owner<maintenance::IdleState>(owner_pool_)),
          baseline_growth_(common::pinned_shared_owner<common::BaselineGrowthAdmission>(
              owner_pool_, startup.requested, startup.bytes ? startup.bytes : (8ull << 30))),
          future_mtp_bytes_(baseline_growth_->future_mtp),
          dim_(dim), inter_(inter), experts_(experts), device_(device), hot_cap_(hot_cap),
          active_hot_keys_(owner_pool_->resource()), auto_promote_(auto_promote), budget_(hot_cap),
          load_(std::move(load)), layers_(owner_pool_->resource()),
          requests_(owner_pool_->resource()), ready_(owner_pool_->resource()),
          releases_(owner_pool_->resource()), fast_requests_(owner_pool_->resource()),
          fast_ready_(owner_pool_->resource()),fast_outstanding_(owner_pool_->resource()),
          fast_retry_until_(owner_pool_->resource()),
          fast_versions_(owner_pool_->resource()),cold_demotions_(owner_pool_->resource()),outstanding_(owner_pool_->resource()),
          pending_demotions_(owner_pool_->resource()), retry_pending_(owner_pool_->resource()),
          pressure_demotions_(owner_pool_->resource()),pressure_retirements_(owner_pool_->resource()),
          retry_until_(owner_pool_->resource()), retry_attempts_(owner_pool_->resource()),
          wanted_(owner_pool_->resource()), retired_(owner_pool_->resource()) {
        if (startup.bytes) mtp_reserve=startup.bytes;
        if (const char *teacher = std::getenv("LUCE_DS41_SEQUENCE_QUALITY_TEACHER_DIR"))
            global_quality_enabled_ = teacher[0] != '\0';
        global_quality_baseline_ready_ = !global_quality_enabled_;
        publish_global_quality_metrics();
        if (dim < 256 || dim > 8192 || dim % 256 || inter < 256 || inter > 8192 || inter % 256 ||
            experts < 1 || experts > 4096 || !load_)
            throw std::invalid_argument("invalid bounded native expert registry");
        const size_t page = size_t(::sysconf(_SC_PAGESIZE));
        version_bytes_ = ((expected_bytes(0) * 3 + expected_bytes(3) * 3 + page - 1) / page) * page;
        active_hot_keys_.reserve(std::min<size_t>(size_t(experts_) * 64,
            hot_cap / (size_t(dim_) * inter_ * (66 * 2 + 84) / 256) + 2));
        // A bounded subset of the loader-admitted >=8GiB inference workspace.
        // Initially all256MiB are committed: no snapshot borrowing is possible
        // until the sole decode owner presents an actual trimmed-free receipt.
        set_mtp_decode_workspace_loans(common::pinned_shared_owner<common::OptionalWorkspaceLoans>(
            owner_pool_, owner_pool_, size_t(256u << 20), host_reserve + future_resource_reserve(),
            size_t(256u << 20)));
        try {
            check(hipEventCreateWithFlags(&last_use_, hipEventDisableTiming));
            check(hipEventCreateWithFlags(&sampled_, hipEventDisableTiming));
            if (monitor_pressure)
                monitor_ = std::make_unique<common::LinuxPressureMonitor>(
                    [this] {
                        monitor_mtp_epoch_ = mtp_epoch_.load();
                        const auto reserve_before = unallocated_execution_reserve();
                        monitor_sample_ = common::LinuxPressureProbe{}.sample();
                        monitor_sample_.additional_reserve = future_resource_reserve() +
                            std::max(reserve_before, unallocated_execution_reserve());
                        return monitor_sample_;
                    },
                    [this](const common::LinuxPressureDecision &decision) {
                        std::lock_guard<std::mutex> transition_lock(mtp_transition_mutex_);
                        if (monitor_mtp_epoch_ != mtp_epoch_.load())
                            return; // Never republish a pre-allocation sample.
                        auto current = decision;
                        if (std::min(monitor_sample_.available, monitor_sample_.cgroup_headroom) <
                            host_reserve + future_resource_reserve() + unallocated_execution_reserve()) {
                            current.pause_promotions = true;
                            if (!current.severe) {
                                current.reserve_only =
                                    current.reserve_only ||
                                    current.reason == common::PressureReason::quiet;
                                current.reason = common::PressureReason::moderate;
                            }
                        }
                        notify_pressure(current,&monitor_sample_);
                        if (auto loans = std::atomic_load(&optional_workspace_))
                            loans->publish(monitor_sample_, current);
                        if (auto loans = std::atomic_load(&quality_workspace_))
                            loans->publish(monitor_sample_, current);
                        if (auto loans = std::atomic_load(&mtp_decode_workspace_))
                            loans->publish(monitor_sample_, current);
                    },
                    common::LinuxPressurePolicy(host_reserve), std::chrono::seconds(1),
                    0);
            worker_ = std::thread([this] { work(); });
        } catch (...) {
            if (monitor_)
                monitor_->stop();
            {
                std::lock_guard<std::mutex> lock(mutex_);
                stopping_ = true;
            }
            wake_.notify_all();
            if (worker_.joinable())
                worker_.join();
            if (sampled_)
                (void)hipEventDestroy(sampled_);
            if (last_use_)
                (void)hipEventDestroy(last_use_);
            throw;
        }
    }
    void shutdown_maintenance() noexcept;
    ~AdaptiveMixedRegistry();
    void bind_layer(int id, void *pointers, void *formats, const std::vector<uintptr_t> &baseline,
                    void *profile_pointers=nullptr, void *profile_formats=nullptr) {
        if (owner_ != std::thread::id{} || id < 0 || layers_.count(id) || !pointers || !formats ||
            baseline.size() != size_t(6) * experts_ ||
            bool(profile_pointers) != bool(profile_formats) ||
            (journal_ && size_t(id) >= journal_count_ / journal_stride_))
            throw std::invalid_argument("bind complete mixed baseline before first decode");
        auto *resource = owner_pool_->resource();
        void *memory = resource->allocate(sizeof(Layer), alignof(Layer));
        std::unique_ptr<Layer, LayerDelete> layer(new (memory) Layer(resource),
                                                  LayerDelete{resource});
        layer->baseline.reserve(experts_);
        layer->active.reserve(experts_);
        layer->pointers = pointers;
        layer->formats = formats;
        for (int expert = 0; expert < experts_; ++expert) {
            Version version;
            for (int slot = 0; slot < 6; ++slot)
                version.pointers[slot] = baseline[slot * experts_ + expert];
            if (!version.pointers[0] || !version.pointers[1] || !version.pointers[2])
                throw std::invalid_argument("resident baseline coverage incomplete");
            layer->baseline.push_back(version);
            layer->preferred.push_back(version);
            layer->active.push_back(version);
        }
        layer->usage.resize(experts_);
        layer->versions.resize(experts_);
        layer->rollback_history.resize(experts_);
        check(hipHostMalloc(&layer->staging,
                            ((size_t(6) * experts_ * sizeof(uintptr_t) + experts_ + 7) / 8 + 1) * 8,
                            hipHostMallocDefault));
        check(hipEventCreateWithFlags(&layer->copied, hipEventDisableTiming));
        const size_t bank_experts = size_t(3) * experts_;
        layer->profile_pointers = profile_pointers;
        layer->profile_formats = profile_formats;
        if (!profile_pointers) {
            layer->owns_profile_tables = true;
            check(hipMalloc(&layer->profile_pointers,6*bank_experts*sizeof(uintptr_t)));
            check(hipMalloc(&layer->profile_formats,bank_experts));
        }
        check(hipHostMalloc(&layer->profile_staging,
                           6 * bank_experts * sizeof(uintptr_t) + bank_experts,
                           hipHostMallocDefault));
        auto *bank_pointers = static_cast<uintptr_t *>(layer->profile_staging);
        auto *bank_formats = reinterpret_cast<uint8_t *>(bank_pointers + 6 * bank_experts);
        for (size_t bank=0; bank<3; ++bank)
            for (int expert=0; expert<experts_; ++expert) {
                for (size_t projection=0; projection<6; ++projection)
                    bank_pointers[projection*bank_experts + bank*experts_ + expert] =
                        baseline[projection*experts_ + expert];
                bank_formats[bank*experts_ + expert] = 16;
            }
        check(hipMemcpy(layer->profile_pointers,bank_pointers,
                        6*bank_experts*sizeof(uintptr_t),hipMemcpyHostToDevice));
        check(hipMemcpy(layer->profile_formats,bank_formats,bank_experts,hipMemcpyHostToDevice));
        layers_.emplace(id, std::move(layer));
    }
    struct ProfileDescriptorView {
        const void *pointers = nullptr, *formats = nullptr;
        int logical_experts = 0, descriptor_experts = 0;
        uint64_t epoch = 0;
    };
    // Owner-only view. Callers still need invocation leases; a pointer view
    // alone never grants ownership of a replaceable expert payload.
    ProfileDescriptorView profile_descriptor_view(int layer) const {
        const auto &selected = *layers_.at(layer);
        return {selected.profile_pointers,selected.profile_formats,
                experts_,3*experts_,selected.profile_epoch};
    }
    void bind_prefill_publication(int layer,
                                  std::function<bool(void *, uint64_t, hipStream_t)> publish) {
        if (owner_ != std::thread::id{} || !publish)
            throw std::invalid_argument("invalid preferred prefill binding");
        auto &selected = *layers_.at(layer);
        if (selected.prefill_publish)
            throw std::logic_error("duplicate prefill binding");
        check(hipMalloc(&selected.prefill_device, size_t(3) * experts_ * sizeof(uintptr_t)));
        check(hipHostMalloc(&selected.prefill_staging, size_t(3) * experts_ * sizeof(uintptr_t),
                            hipHostMallocDefault));
        selected.prefill_publish = std::move(publish);
    }
    // HTTP/control readers see an immutable copy; no owner-only container walk.
    MaintenanceSnapshot maintenance_snapshot() const;
    bool record_compact_error(int layer, int expert, uint64_t expected_version, double error);
    void record_maintenance_verdict(int layer, int expert, const char *outcome,
                                    double current_incumbent = 0, double current_candidate = 0,
                                    double older_incumbent = 0, double older_candidate = 0);
    void poison_inference() noexcept {
        failed_.store(true, std::memory_order_release);
        severe_cancel_.store(true, std::memory_order_release);
    }
    bool inference_poisoned() const noexcept { return failed_.load(std::memory_order_acquire); }
    bool severe_request_cancel() const noexcept {
        return severe_cancel_.load(std::memory_order_acquire);
    }
    bool baseline_ready() const noexcept {
        if (mtp_transition_.load() ||
            maintenance_state_->stopping.load(std::memory_order_acquire) ||
            failed_.load(std::memory_order_acquire))
            return false;
        try {
            auto catalog = std::atomic_load(&baseline_catalog_);
            return !catalog || catalog->ready();
        } catch (...) {
            return false;
        }
    }
    void require_baseline_ready() const {
        if (inference_poisoned())
            throw std::runtime_error("GPU descriptor publication failed; model reload required");
        if (!baseline_ready() || severe_request_cancel())
            throw CapacityDeferred(
                "baseline readiness degraded by host memory pressure; recovery is asynchronous");
    }
    const ds41_sample_row *verification_rows(int64_t position,size_t count,
        common::ServingProfile profile=common::ServingProfile::full);
    bool execution_ready() const noexcept;
    void wait_for_execution_ready(const std::function<bool()> &cancelled = {}) const;
    std::shared_ptr<void> acquire_expert_routes(const void *weights, const ggml_tensor *ids,
                                              hipStream_t stream);
    void bind_demand_backend(ggml_backend_t backend);
    void require_execution_ready() const;
    void prepare_model_admission(hipStream_t stream) {
        require_execution_ready();
        before_graph(stream, false, -1); // ready-only owner publication before prefill too
        const auto status = hipStreamSynchronize(stream);
        if (status != hipSuccess) {
            failed_ = true;
            check(status);
        }
        require_execution_ready();
    }
    // Optional invocation-scoped ownership proof, not an inspection freeze.
    // Caller must retain through its completion event; destruction does not fence.
    struct ResidentGraphLease : common::ResidentPublishedRoster {
        std::shared_ptr<AdaptiveMixedRegistry> registry;
        std::shared_ptr<const common::VmmBaselineCatalog::ResidentSnapshot> baseline;
        ResidentGraphLease(std::shared_ptr<AdaptiveMixedRegistry> owner,
                           std::pmr::memory_resource *memory)
            : common::ResidentPublishedRoster(memory), registry(std::move(owner)) {}
        size_t metadata_payload_bytes() const noexcept {
            return sizeof(*this) + owned.capacity()*sizeof(std::shared_ptr<const void>) +
                epochs.capacity()*sizeof(LayerEpoch) +
                (baseline ? baseline->metadata_payload_bytes() : 0);
        }
    };
    // Call on the inference owner AFTER ordinary before_graph publication.
    // No source IO, GPU wait, journal copy or publication suppression. Returns
    // empty on contention, pressure, cancellation, missing groups or metadata denial.
    std::shared_ptr<const ResidentGraphLease> try_resident_graph_lease(
        hipStream_t stream, const std::function<bool()> &cancelled = {}) noexcept;
    struct PrefillLayerSnapshot {
        std::shared_ptr<const void> lease;
        uint64_t epoch = 0; // Zero is the valid original compact checkpoint epoch.
    };
    // Execution-owner only. Call prepare_model_admission(stream) at a safe slice
    // boundary first. No journal copy, route readback, source IO, wait-for-load or
    // owner freeze: current READY preferred compact versions are used as-is.
    PrefillLayerSnapshot prefill_layer_snapshot(int layer_id, hipStream_t stream) {
        owner(stream);
        require_execution_ready();
        if (maintenance_state_->foreground.load(std::memory_order_acquire) == 0)
            throw std::logic_error("prefill snapshot requires foreground activity");
        if (owner_freeze_)
            throw std::logic_error("prefill snapshot cannot overlap a frozen verifier");
        auto found = layers_.find(layer_id);
        if (found == layers_.end() || !found->second->prefill_publish)
            throw std::invalid_argument("preferred prefill layer table is not registered");
        const auto &layer = *found->second;
        auto state = common::pinned_shared_owner<PrefillLeaseState>(owner_pool_, shared_from_this(),
                                                                    owner_pool_->resource());
        state->leases.reserve(size_t(experts_) + size_t(experts_) / baseline_group_experts_ + 1);
        for (const auto &version : layer.preferred) {
            if (version.format != 1 && version.format != 4 && version.format != 16)
                throw std::logic_error("prefill snapshot requires a supported current expert tier");
            if (version.storage)
                state->leases.emplace_back(version.storage);
        }
        if (auto catalog = std::atomic_load(&baseline_catalog_)) {
            std::vector<std::pair<int, size_t>> groups;
            for (size_t first = 0; first < size_t(experts_); first += baseline_group_experts_)
                groups.emplace_back(layer_id, first / baseline_group_experts_);
            for (auto &group : catalog->acquire_coverage_groups(groups, [this] {
                     return maintenance_state_->stopping.load() || inference_poisoned(); }))
                state->leases.emplace_back(std::move(group));
        }
        return {std::static_pointer_cast<const void>(state), layer.prefill_epoch};
    }
    // Bulk FFN reads the ACTIVE mixed pointer/format tables, not the separate
    // preferred compact mmb hook. Hold every selected immutable version and
    // baseline group until the fenced layer/packed cohort finishes. Owner-only
    // publication boundaries must not occur within this snapshot's execution.
    PrefillLayerSnapshot active_prefill_layer_snapshot(int layer_id, hipStream_t stream) {
        owner(stream);
        require_execution_ready();
        if (maintenance_state_->foreground.load(std::memory_order_acquire) == 0 || owner_freeze_)
            throw std::logic_error("active prefill snapshot requires unfrozen foreground activity");
        const auto found = layers_.find(layer_id);
        if (found == layers_.end()) throw std::invalid_argument("active prefill layer is not registered");
        const auto &layer = *found->second;
        auto state = common::pinned_shared_owner<PrefillLeaseState>(owner_pool_, shared_from_this(),
                                                                    owner_pool_->resource());
        state->leases.reserve(size_t(experts_) + size_t(experts_) / baseline_group_experts_ + 1);
        for (const auto &version : layer.active) {
            if (version.format != 1 && version.format != 4 && version.format != 16)
                throw std::logic_error("unsupported active prefill expert format");
            for (int slot = 0; slot < (version.format == 4 ? 6 : 3); ++slot)
                if (!version.pointers[size_t(slot)])
                    throw std::logic_error("active prefill expert address missing");
            if (version.format != 16 && !version.storage)
                throw std::logic_error("active replacement prefill version has no immutable owner");
            if (version.storage) state->leases.emplace_back(version.storage);
        }
        if (auto catalog = std::atomic_load(&baseline_catalog_)) {
            std::vector<std::pair<int,size_t>> groups;
            for (size_t first=0; first<size_t(experts_); first+=baseline_group_experts_)
                groups.emplace_back(layer_id,first/baseline_group_experts_);
            for (auto &group : catalog->acquire_coverage_groups(groups,[this] {
                    return maintenance_state_->stopping.load() || inference_poisoned(); }))
                state->leases.emplace_back(std::move(group));
        }
        return {std::static_pointer_cast<const void>(state),layer.epoch};
    }
    // Profile banks may select active native weights, hidden preferred IQ2
    // fallback, or ready IQ1. Retain all alternatives for this layer until its
    // graph fences; no source read or wait for compact preparation is added.
    PrefillLayerSnapshot profiled_prefill_layer_snapshot(int layer_id, hipStream_t stream) {
        auto active=active_prefill_layer_snapshot(layer_id,stream);
        const auto &layer=*layers_.at(layer_id);
        auto state=common::pinned_shared_owner<PrefillLeaseState>(owner_pool_,shared_from_this(),
                                                                 owner_pool_->resource());
        state->leases.reserve(1+size_t(experts_)*2);
        state->leases.emplace_back(std::move(active.lease));
        for(const auto &version:layer.preferred) {
            if(version.format!=1&&version.format!=4&&version.format!=16)
                throw std::logic_error("profile prefill requires a supported current expert tier");
            if(version.storage)state->leases.emplace_back(version.storage);
        }
        for(const auto &entry:fast_versions_)
            if(entry.first.layer==layer_id)state->leases.emplace_back(entry.second.version.storage);
        // Full observations authenticate the full publication epoch. Optional
        // IQ1 publication has its own epoch and never advances full evidence.
        return {std::static_pointer_cast<const void>(state),active.epoch};
    }
    void bind_baseline_catalog(std::shared_ptr<common::VmmBaselineCatalog> catalog,
                               size_t group_experts = 2,
                               std::shared_ptr<const common::CanonicalExpertFile> canonical_file = {});
    // Startup-only, after the loader reserved these exact bytes before weight
    // allocation. This is a protected transition promise, never ordinary cap.
    void configure_cold_transition_reservation(uint64_t bytes);
    void set_optional_workspace_loans(std::shared_ptr<common::OptionalWorkspaceLoans> loans);
    void set_quality_workspace_loans(std::shared_ptr<common::OptionalWorkspaceLoans> loans);
    std::shared_ptr<common::OptionalWorkspaceLoans> quality_workspace_loans() const noexcept {
        return std::atomic_load(&quality_workspace_);
    }
    void set_mtp_decode_workspace_loans(std::shared_ptr<common::OptionalWorkspaceLoans> loans);
    std::shared_ptr<common::OptionalWorkspaceLoans> mtp_decode_workspace_loans() const noexcept {
        return std::atomic_load(&mtp_decode_workspace_);
    }
    // Control-thread transaction. Close admission BEFORE polling quiescence;
    // never allocate/free MTP until all maintenance/foreground leases drain.
    // Vision and draft allocation share the same drained GPU-owner gate.
    // Optional reservations are independent of draft residency/accounting.
    // Nonblocking execution-owner forecast: no MTP freeze or payload allocation.
    bool reserve_workspace_forecast(uint64_t bytes);
    bool commit_workspace_forecast(uint64_t target_capacity);
    void begin_optional_owner_control_transition(uint64_t bytes);
    bool transfer_optional_workspace_to_bank(uint64_t capacity);
    void prepare_optional_materialization();
    enum class WorkspaceMaterialization { ready, owner_draining, memory_pressure };
    WorkspaceMaterialization prepare_workspace_materialization();
    bool execution_owner_thread() const noexcept {
        return owner_==std::thread::id{} || owner_==std::this_thread::get_id();
    }
    auto workspace_growth_room() const { return baseline_growth_->physical_room(); }
    uint64_t workspace_growth_headroom() const { return workspace_growth_room().headroom; }
    size_t optional_physical_bytes() const { return budget_.physical_bytes(); }
    void finish_optional_owner_control_transition();
    void begin_mtp_reserve_transition();
    // Only the serialized backend/daemon execution owner may use this mode.
    // Caller synchronizes ALL backend streams first. HTTP/daemon queue guards
    // remain counted but cannot execute GPU work until this owner returns.
    // Do not establish the decode owner at startup or from an HTTP observer.
    void begin_mtp_owner_control_transition();
    bool mtp_transition_quiescent() const noexcept;
    void prepare_mtp_materialization();
    // For unload call with 0 BEFORE freeing; for load call AFTER successful
    // allocation with its actual pinned bytes. Abort passes previous actual.
    // Keep the transition closed until free/load is complete, then finish.
    void set_mtp_materialized_bytes(uint64_t actual);
    void finish_mtp_reserve_transition();
    uint64_t future_mtp_reserve_bytes() const noexcept { return future_mtp_bytes_.load(); }
    uint64_t resident_mtp_bytes() const noexcept { return resident_mtp_bytes_.load(); }

    std::shared_ptr<common::OptionalWorkspaceLoans> optional_workspace_loans() const noexcept {
        return std::atomic_load(&optional_workspace_);
    }
    std::shared_ptr<common::PinnedOwnerPool> owner_metadata_pool() const noexcept {
        return owner_pool_;
    }
    std::shared_ptr<maintenance::IdleState> maintenance_state() const noexcept {
        return maintenance_state_;
    }
    void wake_maintenance() noexcept;
    // Worker-only admission. Payload has already passed independent numerical
    // and source/sidecar gates; publication remains an owner-stream operation.
    common::PinnedExpertBudget &candidate_budget() noexcept { return budget_; }
    bool request_compact_capacity(int layer, int expert, uint64_t expected, size_t bytes);
    void complete_compact_capacity(int layer, int expert, uint64_t expected) noexcept;

    IncumbentSnapshot incumbent_snapshot(int layer, int expert);
    bool submit_compact_candidate(int layer, int expert, std::shared_ptr<Storage> storage,
                                  uint64_t expected_version = UINT64_MAX,
                                  std::string_view evidence_id = {},
                                  std::optional<double> compact_error = {});
    RollbackStatus request_expert_rollback(int layer, int expert, uint64_t expected_version);
    std::optional<RollbackStatus> expert_rollback_status(uint64_t operation) const;
    ExpertRollbackInfo expert_rollback_info(int layer, int expert) const;
    void record_rollback_recovery(int layer, int expert, const RollbackRecoveryInfo &);
    // Eight operation records; oldest terminal record is evicted on overflow.
    void configure_rollback_services(
        std::function<std::shared_ptr<Storage>(int, int, const std::string &,
                                               const maintenance::IdleLease &)>
            loader,
        std::function<void(const RollbackStatus &, const std::string &, bool, bool,
                           const maintenance::IdleLease &)>
            writer);
    void set_maintenance_evaluator(maintenance::SampleWorker::Evaluator evaluator);
    // Serialized inference-owner state, captured by a session before another request binds.
    std::array<uint64_t, 2> sample_request_identity() const noexcept {
        return {maintenance_request_hash_, maintenance_start_position_};
    }
    void begin_sample_request(uint64_t request_hash, uint64_t start_position);
    void finish_sample_request(hipStream_t stream) noexcept;
    void bind_journal(void *device_counts, int layer_count, bool activation_samples = false);
    // Configure on serialized backend startup before exposing new graph work.
    // Pressure callback and attachment share registry->bank lock order; the bank
    // never calls back into this registry and this path performs no IO/GPU wait.
    void bind_mandatory_workspace(std::shared_ptr<common::MandatoryWorkspaceBank> bank);
    void notify_pressure(const common::LinuxPressureDecision &decision,
                         const common::LinuxPressureSample *sample = nullptr);
    void request_demotion(int layer, int expert) {
        if (owner_ != std::this_thread::get_id())
            throw std::logic_error("demotion requires owner boundary");
        if (layers_.find(layer) == layers_.end() || expert < 0 || expert >= experts_)
            throw std::invalid_argument("demotion expert out of range");
        pressure_demotions_.erase({layer,expert}); // Explicit intent survives pressure recovery.
        pending_demotions_.insert({layer, expert});
    }
    void request_upgrade(int layer, int expert) {
        if (owner_ != std::this_thread::get_id())
            throw std::logic_error("upgrade request requires owner boundary");
        wanted_[{layer, expert}] = promotion_score({layer, expert});
    }
    void mark_global_quality_baseline_ready(bool ready = true);
    PendingGlobalQuality pending_global_quality() const;
    // A pending preferred fallback can be hidden beneath its native overlay.
    // Expose it before freezing a quality case so q1 checks exercise the actual
    // learned representation too. Ordinary promotion resumes after the case.
    bool expose_global_quality_candidate(hipStream_t stream, uint64_t id);
    // Call only while the owner freeze holds all payload/group leases. Fixed
    // size fields are already in admitted pinned Layer vectors. Map order is stable.
    std::string frozen_roster_fingerprint() const;
    void confirm_global_quality(uint64_t id);
    bool rollback_global_quality(hipStream_t stream, uint64_t id);
    // Caller supplies a pinned, admitted journal backup; no uncharged payload
    // allocation occurs here. Foreground lease must cover the whole frozen job.
    size_t owner_freeze_journal_bytes() const noexcept { return journal_count_ * sizeof(uint64_t); }
    std::shared_ptr<void> acquire_owner_freeze(hipStream_t stream,
        std::shared_ptr<void> backup_owner, void *backup, size_t bytes) {
        return acquire_transaction(stream, std::move(backup_owner), backup, bytes,
                                   TransactionPurpose::inspection);
    }
    // Only tentative learning observations are transactional. Expert selection
    // remains invocation-local; no full-model precision/residency roster is held.
    std::shared_ptr<void> begin_speculation_transaction(hipStream_t stream,
        std::shared_ptr<void> backup_owner, void *backup, size_t bytes) {
        return acquire_transaction(stream, std::move(backup_owner), backup, bytes,
                                   TransactionPurpose::speculation);
    }
    // Restore the pre-transaction route/capture state before the already
    // required accepted-prefix replay. No model replay is added for sampling.
    void rewind_owner_freeze_journal(hipStream_t stream) {
        owner(stream);
        auto *state = owner_freeze_;
        if (!state || state->keep_journal)
            throw std::logic_error("no rewindable owner transaction");
        try {
            if (state->bytes)
                check(hipMemcpyAsync(journal_, state->backup, state->bytes, hipMemcpyHostToDevice,
                                     stream));
            if (state->purpose == TransactionPurpose::speculation)
                check(refresh_journal_epochs(stream));
            check(hipStreamSynchronize(stream));
            state->q1_forwards = 0;
            state->batch_forwards = 0;
            state->invalid_forward = false;
        } catch (...) {
            failed_ = true;
            (void)hipStreamSynchronize(stream);
            throw;
        }
    }
    // Commit ONLY the successful target forwards now retained in KV. The
    // deferred bonus has not been forwarded and must not be included.
    // False drops sampling for an incomplete/unqualified fallback transaction;
    // its token destructor restores the old journal and serving may continue.
    bool commit_owner_freeze_journal(hipStream_t stream, uint64_t accepted_steps) {
        owner(stream);
        auto *state = owner_freeze_;
        if (!state || state->keep_journal)
            throw std::logic_error("no committable owner transaction");
        if (!accepted_steps || accepted_steps > 64 || state->invalid_forward ||
            state->q1_forwards + state->batch_forwards != accepted_steps)
            return false;
        if (accepted_steps > UINT64_MAX - sequence_)
            throw std::overflow_error("adaptive sequence overflow");
        const auto committed_sequence = sequence_ + accepted_steps;
        const bool snapshot = journal_ && !sampling_ && committed_sequence / 16 != sequence_ / 16;
        try {
            check(hipEventRecord(last_use_, stream));
            if (snapshot) {
                check(hipMemcpyAsync(snapshot_, journal_, journal_count_ * sizeof(uint64_t),
                                     hipMemcpyDeviceToHost, stream));
                check(hipEventRecord(sampled_, stream));
            }
        } catch (...) {
            failed_ = true;
            (void)hipStreamSynchronize(stream);
            throw;
        }
        sequence_ = committed_sequence;
        if (snapshot) {
            sampling_ = true;
            snapshot_sequence_ = committed_sequence;
            snapshot_request_ = capture_request_;
            snapshot_generation_ = capture_generation_;
        }
        state->keep_journal = true;
        return true;
    }
    // Allocate from the existing physically locked owner arena. This is a
    // bounded ~1.9MiB subdivision of its admitted 16MiB, not extra host memory.
    // Called at paged-engine construction; exhaustion fails configuration.
    void initialize_paged_journal() {
        if (paged_journal_mode_)
            return;
        if (!journal_ || (journal_stride_ != size_t(2 * experts_) &&
                          journal_stride_ != size_t(2 * experts_) + sizeof(ds41_sample_tail) / 8))
            throw std::invalid_argument("paged sampling requires a valid cumulative journal");
        if (!paged_journal_)
            paged_journal_ = common::pinned_shared_owner<PagedJournalState>(
                owner_pool_, owner_pool_->resource(), journal_count_);
        // Startup configuration, before ANY model graph. A staged prefix can
        // precede the first gathered row; initialize only magic/enabled so later
        // invalid chunk commits can leave EVERY committed byte untouched.
        try {
            if (journal_stride_ > size_t(2 * experts_))
                for (auto &entry : layers_) {
                    auto &control = entry.second->sample_control;
                    control[0] = DS41_SAMPLE_MAGIC;
                    control[1] = 1;
                    auto *tail = static_cast<uint64_t *>(journal_) +
                                 size_t(entry.first) * journal_stride_ + 2 * experts_;
                    check(hipMemcpy(tail, control.data(), 16, hipMemcpyHostToDevice));
                }
        } catch (...) {
            failed_ = true;
            throw;
        }
        paged_journal_mode_ = true;
    }
    // Stable pinned upload staging survives the entire stream transaction.
    const ds41_sample_row *paged_rows() const noexcept {
        return paged_journal_ ? paged_journal_->rows.data() : nullptr;
    }
    void prepare_paged_journal_transaction(hipStream_t stream) {
        before_graph(stream, false, -1);
        capture_generation_ = maintenance_state_->generation.load();
        // Preserve counters across requests/slot switches. Input controls supply
        // each row's independent identity and absolute position.
        if (journal_stride_ > size_t(2 * experts_))
            for (auto &entry : layers_) {
                auto &control = entry.second->sample_control;
                control = {DS41_SAMPLE_MAGIC, 1, 0, 0, 0, entry.second->epoch, 32, 0};
                auto *tail = static_cast<uint64_t *>(journal_) +
                             size_t(entry.first) * journal_stride_ + 2 * experts_;
                check(hipMemcpyAsync(tail, control.data(), 16, hipMemcpyHostToDevice, stream));
                check(hipMemcpyAsync(tail + 5, control.data() + 5, 16, hipMemcpyHostToDevice,
                                     stream));
            }
    }
    std::shared_ptr<void> begin_paged_batch(hipStream_t stream, const ds41_sample_row *rows,
                                            size_t count) {
        owner(stream);
        require_execution_ready();
        if (!paged_journal_ || !rows || count < 1 || count > DS41_SAMPLE_MAX_ROWS)
            throw std::invalid_argument("unconfigured adaptive paged journal");
        for (size_t i = 0; i < count; ++i) {
            if (rows[i].serving_profile > 2 || rows[i].valid > 1 ||
                (rows[i].valid && (!rows[i].request_hash || !rows[i].slot_generation)))
                throw std::invalid_argument("invalid adaptive paged row identity");
        }
        prepare_paged_journal_transaction(stream);
        paged_journal_->rows.fill({});
        std::copy_n(rows, count, paged_journal_->rows.begin());
        return begin_speculation_transaction(stream, std::static_pointer_cast<void>(paged_journal_),
                                    paged_journal_->backup.data(),
                                    paged_journal_->backup.size() * 8);
    }
    // Wider cohorts supply their own admitted rollback image and row tensor.
    // This entrypoint never copies into the legacy five-row upload array.
    std::shared_ptr<void> begin_paged_cohort(hipStream_t stream,
        const common::PagedMtpCohortRows &cohort, std::shared_ptr<void> backup_owner,
        void *backup, size_t backup_bytes);
    bool validate_paged_cohort_execution(hipStream_t stream,
        const common::PagedMtpCohortRows &cohort, const std::shared_ptr<void> &active_transaction);
    void after_paged_cohort_graph(hipStream_t stream, const common::PagedMtpCohortRows &cohort);
    // A gathered graph is one execution containing N retained target forwards;
    // never label it N q1 launches. Counts commit only after all readbacks pass.
    void restore_paged_journal_prefix(hipStream_t stream,const unsigned char *images,
        size_t layer_bytes,size_t layers,size_t prefixes,size_t retained) {
        owner(stream);
        if (!owner_freeze_ || owner_freeze_->keep_journal || !images ||
            !retained || retained>prefixes || layers!=layers_.size() ||
            layer_bytes!=journal_stride_*sizeof(uint64_t) || layers_.empty() ||
            size_t(layers_.rbegin()->first)+1!=layers ||
            journal_count_!=layers*journal_stride_)
            throw std::logic_error("invalid retained observation image");
        for (size_t layer=0;layer<layers;++layer)
            check(hipMemcpyAsync(static_cast<uint64_t *>(journal_)+layer*journal_stride_,
                images+(layer*prefixes+retained-1)*layer_bytes,layer_bytes,
                hipMemcpyHostToDevice,stream));
        check(hipStreamSynchronize(stream));
    }
    bool commit_paged_batch(hipStream_t stream, size_t valid_rows) {
        owner(stream);
        if (!owner_freeze_ || !paged_journal_mode_ || valid_rows < 1 ||
            valid_rows > DS41_SAMPLE_MAX_ROWS)
            throw std::logic_error("no adaptive paged transaction");
        size_t retained=0,observed=0;
        for(const auto &row:paged_journal_->rows) {
            if(retained==valid_rows)break;
            if(row.valid) {++retained;observed+=row.serving_profile==0;}
        }
        if(retained!=valid_rows)throw std::logic_error("paged commit exceeds admitted rows");
        // An all-fast transaction has no full-model observations. Leaving its
        // journal lease uncommitted restores the original image on release.
        if(!observed)return true;
        owner_freeze_->batch_forwards += observed;
        return commit_owner_freeze_journal(stream, observed);
    }
    // Future joint verification only: one existing speculation lease owns the
    // whole cohort. All post-row images and merge output must be admitted,
    // disjoint arena mappings kept alive by arena_owner. Existing <=5-row
    // staging/commit APIs and their bounds remain unchanged.
    bool commit_paged_cohort_journal(hipStream_t stream,
        const common::PagedMtpCohortRows &cohort, const uint32_t *retained_prefixes,
        size_t prefix_count, const uint64_t *images, size_t image_bytes,
        uint64_t *merged, size_t merged_bytes, std::shared_ptr<void> arena_owner);
    bool prefill_capture_available() const noexcept {
        return journal_ && journal_stride_ == size_t(2 * experts_) + sizeof(ds41_sample_tail) / 8;
    }
    // Merge an independently captured whole prefill chunk only after ALL layer
    // slices and cache writes succeeded. Merge validates the caller's retained
    // request/base/historical per-layer epoch manifest on GPU before mutating
    // any layer. Later publication does not invalidate already fenced evidence;
    // bulk callers capture active layer.epoch, compact-hook callers prefill_epoch.
    template <class Merge>
    bool commit_prefill_chunk(hipStream_t stream, uint64_t rows, Merge &&merge,
                              common::ServingProfile profile=common::ServingProfile::full) {
        (void)common::serving_profile_desired_expert_bits(profile);
        owner(stream);
        require_execution_ready();
        if (owner_freeze_ || !paged_journal_mode_ || !journal_ || rows < 6 || rows > 16384 ||
            layers_.empty() || maintenance_state_->foreground.load(std::memory_order_acquire) == 0)
            throw std::logic_error("invalid adaptive prefill commit boundary");
        if (size_t(layers_.rbegin()->first) + 1 != layers_.size() ||
            journal_count_ != journal_stride_ * layers_.size())
            throw std::logic_error(
                "prefill commit requires complete local contiguous layer roster");
        if (rows > UINT64_MAX - sequence_)
            throw std::overflow_error("prefill committed sequence overflow");
        bool merged = false;
        try {
            merged = merge(journal_, journal_stride_, experts_, int(layers_.size()));
            if (!merged)
                return false; // Contract: invalid GPU manifest changes no byte.
            check(hipEventRecord(last_use_, stream));
            // Fast chunks still validate their zero-observation manifests, but
            // do not advance full-model sampling cadence or promotion windows.
            if(profile!=common::ServingProfile::full)return true;
            const uint64_t committed = sequence_ + rows;
            if (!sampling_) {
                capture_generation_ =
                    maintenance_state_->generation.load(std::memory_order_acquire);
                check(hipMemcpyAsync(snapshot_, journal_, journal_count_ * sizeof(uint64_t),
                                     hipMemcpyDeviceToHost, stream));
                check(hipEventRecord(sampled_, stream));
                sampling_ = true;
                snapshot_sequence_ = committed;
                snapshot_request_ = capture_request_;
                snapshot_generation_ = capture_generation_;
            }
            sequence_ = committed;
        } catch (...) {
            failed_ = true;
            (void)hipStreamSynchronize(stream);
            throw;
        }
        return merged;
    }
    // Inference-owner idle work only. No synthetic graph, token, journal or
    // sampling event is created; the caller holds its sole foreground lease.
    bool has_owner_idle_work() {
        std::lock_guard<std::mutex> lock(mutex_);
        return sampling_ || compact_capacity_.bytes || !ready_.empty() || !fast_ready_.empty() || fast_capacity_need_ || !pending_demotions_.empty() ||
               !retired_.empty() || pressure_pending_;
    }
    // Called only by the sole idle execution owner. Routine usage sampling
    // and quiet pressure polls do not justify throwing away reusable graphs.
    bool idle_graph_retirement_needed() {
        std::lock_guard<std::mutex> lock(mutex_);
        return !ready_.empty() || !fast_ready_.empty() ||
               !pending_demotions_.empty() || !retired_.empty();
    }
    bool pump_owner_idle(hipStream_t stream) {
        owner(stream);
        if (owner_freeze_ || failed_.load(std::memory_order_acquire) ||
            maintenance_state_->stopping.load(std::memory_order_acquire) ||
            maintenance_state_->foreground.load() != 1 ||
            maintenance_state_->evaluators.load() != 0)
            return false;
        if (metadata_failed_.load())
            throw std::runtime_error("pinned owner metadata exhausted");
        // A quiet pressure poll is not a new workload epoch. Invalidate sampled
        // cohorts only if this owner boundary actually changes selected versions.
        struct RosterEpoch {
            maintenance::IdleState &state;
            const uint64_t &published, &demoted;
            uint64_t before_published, before_demoted;
            ~RosterEpoch() {
                if (published != before_published || demoted != before_demoted)
                    state.generation.fetch_add(1, std::memory_order_acq_rel);
            }
        } roster_epoch{*maintenance_state_, published_, demoted_, published_, demoted_};
        try {
            // Foreground ownership excludes new GPU inference. Event-aware collect
            // and install preserve existing upload/use completion and payload leases.
            collect();
            // Partial baseline coverage and severe pressure restrict optional
            // publication, but must not prevent optional-first reclamation. Only
            // the sole idle owner may retire these event-protected descriptors.
            const bool reclamation_only = !baseline_ready() || severe_request_cancel() ||
                maintenance_state_->pressure.load(std::memory_order_acquire);
            if (!reclamation_only)
                consume_journal();
            consume_pressure();
            apply_demotions();
            if (reclamation_only) {
                collect();
                (void)stats();
                return true;
            }
            schedule_compact_capacity();
            apply_demotions();
            if (auto_promote_)
                schedule_wanted();
            publish_ready_versions();
            collect();
            (void)stats(); // Refresh retired/queue state even without token progress.
            return true;
        } catch (const std::bad_alloc &) {
            std::lock_guard<std::mutex> lock(mutex_);
            paused_ = true;
            metadata_failed_.store(true);
            throw;
        }
    }
    void before_graph(hipStream_t stream, bool transaction = false, int64_t position = -1,
                      bool sequential_q1_verification = false) {
        owner(stream);
        if (transaction && sequential_q1_verification && active_hot_ && !owner_freeze_)
            throw std::logic_error("mixed sequential verification requires an owner freeze");
        if (owner_freeze_) {
            if (owner_freeze_->keep_journal)
                throw std::logic_error("release committed transaction before another graph");
            if (transaction && active_hot_ && !sequential_q1_verification &&
                owner_freeze_->purpose == TransactionPurpose::inspection)
                throw std::logic_error("diagnostic freeze does not admit mixed batched verification");
            if (owner_freeze_->purpose == TransactionPurpose::inspection)
                return; // Diagnostic model snapshot explicitly freezes its versions.
            // Speculation selects the best ready versions on every invocation.
            // Do not consume tentative routing/samples before accepted-row commit.
            collect();
            consume_pressure();
            apply_demotions();
            publish_ready_versions();
            return;
        }
        // A request header is staged once, never from transient stack storage.
        // This is a capture control transfer, not expert IO or a GPU route readback.
        if (!transaction && position >= 0 && journal_stride_ > size_t(2 * experts_) &&
            maintenance_request_hash_ &&
            (capture_request_ != maintenance_request_hash_ ||
             capture_generation_ != maintenance_state_->generation.load())) {
            if (hipEventQuery(last_use_) == hipSuccess) {
                for (auto &entry : layers_) {
                    auto &control = entry.second->sample_control;
                    control = {
                        DS41_SAMPLE_MAGIC,   1,  0, maintenance_request_hash_, uint64_t(position),
                        entry.second->epoch, 32, 0};
                    auto *tail = static_cast<uint64_t *>(journal_) +
                                 size_t(entry.first) * journal_stride_ + 2 * experts_;
                    check(hipMemcpyAsync(tail, control.data(), sizeof(control),
                                         hipMemcpyHostToDevice, stream));
                }
                capture_request_ = maintenance_request_hash_;
                capture_generation_ = maintenance_state_->generation.load();
            }
        }
        if (metadata_failed_.load(std::memory_order_relaxed))
            throw std::runtime_error("pinned owner metadata exhausted; baseline "
                                     "retained; restart runtime");
        try {
            timed(phases_.collect_ns, [&] { collect(); });
            if (transaction) {
                if (active_hot_ && !sequential_q1_verification)
                    throw std::logic_error("native mixed versions require q1; batched/MTP "
                                           "verification is not qualified");
                return;
            }
            timed(phases_.pressure_ns, [&] {
                consume_pressure();
                apply_demotions();
            });
            timed(phases_.journal_ns, [&] { consume_journal(); });
            timed(phases_.policy_ns, [&] {
                schedule_compact_capacity();
                if (auto_promote_)
                    schedule_wanted();
            });
            phases_.wanted = wanted_.size();
            publish_ready_versions();
        } catch (const std::bad_alloc &) {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                paused_ = true;
                metadata_failed_.store(true, std::memory_order_relaxed);
            }
            std::fprintf(stderr, "[ds41-adaptive-owner] pinned metadata exhausted; "
                                 "baseline retained; restart runtime\n");
            throw;
        }
    }
    void after_graph(hipStream_t stream, bool successful_q1 = true, size_t verified_rows = 0) {
        const auto after_begin = std::chrono::steady_clock::now();
        owner(stream);
        if (owner_freeze_) {
            if (owner_freeze_->keep_journal)
                throw std::logic_error("graph completed after transaction commit");
            if (successful_q1)
                ++owner_freeze_->q1_forwards;
            else if (verified_rows>0 && verified_rows<=DS41_SAMPLE_MAX_ROWS &&
                     owner_freeze_->purpose == TransactionPurpose::speculation)
                owner_freeze_->batch_forwards+=verified_rows;
            else
                owner_freeze_->invalid_forward = true;
            try {
                check(hipEventRecord(last_use_, stream));
            } catch (...) {
                failed_ = true;
                (void)hipStreamSynchronize(stream);
                throw;
            }
            return; // Diagnostic q1 work cannot become routing/calibration evidence.
        }
        if (successful_q1)
            ++sequence_;
        else if (std::atomic_load(&sample_worker_))
            capture_request_ = 0; // discard uncommitted attempt records
        try {
            check(hipEventRecord(last_use_, stream));
            if (successful_q1 && journal_ && !sampling_ && sequence_ % 16 == 0) {
                check(hipMemcpyAsync(snapshot_, journal_, journal_count_ * sizeof(uint64_t),
                                     hipMemcpyDeviceToHost, stream));
                check(hipEventRecord(sampled_, stream));
                sampling_ = true;
                snapshot_sequence_ = sequence_;
                snapshot_request_ = capture_request_;
                snapshot_generation_ = capture_generation_;
            }
        } catch (...) {
            failed_ = true;
            (void)hipStreamSynchronize(stream);
            throw;
        }
        phases_.after_ns += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         std::chrono::steady_clock::now() - after_begin)
                                         .count());
    }
    PhaseTimings phase_timings();
    Stats stats();
};
} // namespace luce::deepseek4
