#pragma once
// Same-process typed mixed-version scheduler. Inference only observes ready
// versions; all source IO, integrity checks and pinned-storage destruction run
// on the background worker. This stage retains every canonical cold baseline.
#include "../common/linux_memory_pressure.h"
#include "../common/mandatory_workspace_bank.h"
#include "../common/pinned_expert_storage.h"
#include "../common/pinned_owner_pool.h"
#include "../common/optional_workspace_loans.h"
#include "../common/pinned_shared_owner.h"
#include "../common/vmm_baseline_catalog.h"
#include "adaptive_hot_policy.h"
#include "sequence_evidence_identity.h"
#include "adaptive_compact_capacity.h"
#include "expert_maintenance.h"
#include "expert_sample_worker.h"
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
    };
    struct Usage {
        uint64_t count = 0, hot_count = 0, last_window = 0;
        double frequency = 0;
    };
    struct PhaseTimings {
        uint64_t collect_ns = 0, pressure_ns = 0, journal_ns = 0, policy_ns = 0, publish_ns = 0,
                 after_ns = 0;
        size_t wanted = 0;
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
    };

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
    };

  private:
    std::shared_ptr<common::PinnedOwnerPool> owner_pool_;
    std::shared_ptr<maintenance::IdleState> maintenance_state_;
    uint64_t maintenance_request_hash_ = 0, maintenance_start_position_ = 0;
    uint64_t capture_request_ = 0, capture_generation_ = 0, compact_published_ = 0;
    std::shared_ptr<maintenance::SampleWorker> sample_worker_;
    std::shared_ptr<common::VmmBaselineCatalog> baseline_catalog_;
    std::shared_ptr<common::OptionalWorkspaceLoans> optional_workspace_;
    std::shared_ptr<common::OptionalWorkspaceLoans> quality_workspace_;
    std::shared_ptr<common::OptionalWorkspaceLoans> mtp_decode_workspace_;
    std::shared_ptr<common::OptionalWorkspaceLoans::SharedPhysicalLedger>
        shared_workspace_physical_;
    common::LinuxPressureSample monitor_sample_;
    std::mutex mtp_transition_mutex_;
    std::atomic<bool> mtp_transition_{false}, promotion_loading_{false};
    std::atomic<long> mtp_owner_control_tid_{0};
    std::atomic<uint64_t> future_mtp_bytes_{8ull << 30}, resident_mtp_bytes_{0}, mtp_epoch_{0};
    uint64_t monitor_mtp_epoch_ = 0; // Only accessed on monitor thread.

    std::mutex shutdown_mutex_;
    bool shutdown_complete_ = false;
    mutable std::mutex metrics_mutex_;
    MaintenanceSnapshot metrics_;
    std::atomic<bool> severe_cancel_{false};
    std::thread coverage_worker_;
    size_t baseline_group_experts_ = 2;
    struct Version {
        std::array<uintptr_t, 6> pointers{};
        std::shared_ptr<Storage> storage;
        uint8_t format = 16;
        const sequence_quality::ContentId *evidence_id =
            nullptr; // Coupled to aliasing storage owner.
    };
    bool global_quality_enabled_ = false, global_quality_baseline_ready_ = false;
    uint64_t global_quality_next_id_ = 0;
    PendingGlobalQuality global_quality_pending_;
    Version global_quality_previous_;
    std::shared_ptr<const void> global_quality_canonical_lease_;
    size_t global_quality_retained_bytes_ = 0;
    void publish_global_quality_metrics(bool confirmed = false, bool rolled_back = false) {
        std::lock_guard<std::mutex> lock(metrics_mutex_);
        metrics_.sequence_quality_enabled = global_quality_enabled_;
        metrics_.sequence_baseline_ready = global_quality_baseline_ready_;
        metrics_.sequence_pending_id = global_quality_pending_.id;
        metrics_.sequence_retained_bytes = global_quality_retained_bytes_;
        metrics_.sequence_confirmed += confirmed;
        metrics_.sequence_rolled_back += rolled_back;
    }
    struct Layer {
        void *pointers = nullptr, *formats = nullptr;
        std::pmr::vector<Version> baseline, preferred, active;
        std::pmr::vector<Usage> usage;
        std::pmr::vector<uint64_t> versions;
        explicit Layer(std::pmr::memory_resource *r)
            : baseline(r), preferred(r), active(r), usage(r), versions(r) {}
        void *staging = nullptr;
        hipEvent_t copied = nullptr;
        uint64_t epoch = 0;
        std::array<uint64_t, 8> sample_control{};
        uint64_t last_capture_sequence = 0, prefill_epoch = 0;
        void *prefill_device = nullptr, *prefill_staging = nullptr;
        std::function<bool(void *, uint64_t, hipStream_t)> prefill_publish;
        ~Layer() {
            if (copied) {
                (void)hipEventSynchronize(copied);
                (void)hipEventDestroy(copied);
            }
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
    struct OwnerFreezeState {
        std::shared_ptr<AdaptiveMixedRegistry> registry;
        std::shared_ptr<void> backup_owner;
        void *backup = nullptr;
        size_t bytes = 0;
        uint64_t q1_forwards = 0, batch_forwards = 0;
        bool invalid_forward = false, keep_journal = false;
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

    struct Ready {
        Key key;
        Version version;
        uint64_t expected_version = UINT64_MAX;
    };
    struct Retired {
        std::shared_ptr<Storage> storage;
        hipEvent_t event = nullptr;
    };
    int dim_, inter_, experts_, device_;
    size_t hot_cap_, active_hot_ = 0, active_owned_bytes_ = 0, fallback_hidden_bytes_ = 0,
                     version_bytes_ = 0, pending_reserved_ = 0;
    std::pmr::vector<Key> active_hot_keys_;
    CompactCapacityIntent compact_capacity_;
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
    std::mutex mutex_;
    std::condition_variable wake_;
    std::pmr::deque<Key> requests_;
    std::pmr::deque<Ready> ready_;
    std::pmr::deque<std::shared_ptr<Storage>> releases_;
    std::pmr::set<Key> outstanding_, pending_demotions_, retry_pending_;
    std::pmr::map<Key, std::chrono::steady_clock::time_point> retry_until_;
    std::pmr::map<Key, unsigned> retry_attempts_;
    std::pmr::map<Key, double> wanted_;
    std::pmr::vector<Retired> retired_;
    std::thread worker_;
    std::unique_ptr<common::LinuxPressureMonitor> monitor_;
    bool stopping_ = false, paused_ = false;
    std::shared_ptr<common::MandatoryWorkspaceBank> mandatory_workspace_bank_;
    std::atomic<bool> failed_{false};
    common::LinuxPressureDecision pressure_{};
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
    uint64_t snapshot_sequence_ = 0;
    uint64_t routed_total_ = 0, hot_total_ = 0, window_routes_ = 0, window_hot_ = 0;
    static constexpr uint64_t host_reserve = 8ull << 30, mtp_reserve = 8ull << 30;
    static void check(hipError_t e) {
        if (e != hipSuccess)
            throw std::runtime_error(hipGetErrorString(e));
    }
    void owner(hipStream_t stream);
    void release_owner_freeze(OwnerFreezeState *state) noexcept;
    size_t expected_bytes(int slot) const { return size_t(dim_) * inter_ / (slot < 3 ? 2 : 32); }
    void validate(const Version &v) const;
    void release_on_worker(std::shared_ptr<Storage> value);
    void work();
    bool layer_has_owned_version(const Key &key) const;
    bool install(const Key &key, Version version, bool demotion, bool preferred_restore = false);
    void collect();
    void consume_journal();
    // Owner boundary only. A compact intent may displace a native overlay,
    // never a learned preferred fallback. Keep one demotion pending and wait
    // for actual event retirement/budget refund before asking for another.
    void schedule_compact_capacity();
    void schedule_wanted();

    void consume_pressure();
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
        : owner_pool_(owner_pool ? std::move(owner_pool) : common::PinnedOwnerPool::create()),
          maintenance_state_(common::pinned_shared_owner<maintenance::IdleState>(owner_pool_)),
          dim_(dim), inter_(inter), experts_(experts), device_(device), hot_cap_(hot_cap),
          active_hot_keys_(owner_pool_->resource()), auto_promote_(auto_promote), budget_(hot_cap),
          load_(std::move(load)), layers_(owner_pool_->resource()),
          requests_(owner_pool_->resource()), ready_(owner_pool_->resource()),
          releases_(owner_pool_->resource()), outstanding_(owner_pool_->resource()),
          pending_demotions_(owner_pool_->resource()), retry_pending_(owner_pool_->resource()),
          retry_until_(owner_pool_->resource()), retry_attempts_(owner_pool_->resource()),
          wanted_(owner_pool_->resource()), retired_(owner_pool_->resource()) {
        if (const char *teacher = std::getenv("LUCE_DS41_SEQUENCE_QUALITY_TEACHER_DIR"))
            global_quality_enabled_ = teacher[0] != '\0';
        global_quality_baseline_ready_ = !global_quality_enabled_;
        publish_global_quality_metrics();
        if (dim < 256 || dim > 8192 || dim % 256 || inter < 256 || inter > 8192 || inter % 256 ||
            experts < 1 || experts > 4096 || !load_ || hot_cap > 2ull << 30)
            throw std::invalid_argument("invalid bounded native expert registry");
        const size_t page = size_t(::sysconf(_SC_PAGESIZE));
        version_bytes_ = ((expected_bytes(0) * 3 + expected_bytes(3) * 3 + page - 1) / page) * page;
        active_hot_keys_.reserve(hot_cap_ / (size_t(dim_) * inter_ * (66 * 2 + 84) / 256) + 2);
        // A bounded subset of the loader-admitted >=8GiB inference workspace.
        // Initially all256MiB are committed: no snapshot borrowing is possible
        // until the sole decode owner presents an actual trimmed-free receipt.
        set_mtp_decode_workspace_loans(common::pinned_shared_owner<common::OptionalWorkspaceLoans>(
            owner_pool_, owner_pool_, size_t(256u << 20), host_reserve + future_mtp_bytes_.load(),
            size_t(256u << 20)));
        try {
            check(hipEventCreateWithFlags(&last_use_, hipEventDisableTiming));
            check(hipEventCreateWithFlags(&sampled_, hipEventDisableTiming));
            if (monitor_pressure)
                monitor_ = std::make_unique<common::LinuxPressureMonitor>(
                    [this] {
                        monitor_mtp_epoch_ = mtp_epoch_.load();
                        monitor_sample_ = common::LinuxPressureProbe{}.sample();
                        return monitor_sample_;
                    },
                    [this](const common::LinuxPressureDecision &decision) {
                        std::lock_guard<std::mutex> transition_lock(mtp_transition_mutex_);
                        if (monitor_mtp_epoch_ != mtp_epoch_.load())
                            return; // Never republish a pre-allocation sample.
                        auto current = decision;
                        if (std::min(monitor_sample_.available, monitor_sample_.cgroup_headroom) <
                            host_reserve + future_mtp_bytes_.load()) {
                            current.pause_promotions = true;
                            if (!current.severe)
                                current.reason = common::PressureReason::moderate;
                        }
                        notify_pressure(current);
                        if (auto loans = std::atomic_load(&optional_workspace_))
                            loans->publish(monitor_sample_, current);
                        if (auto loans = std::atomic_load(&quality_workspace_))
                            loans->publish(monitor_sample_, current);
                        if (auto loans = std::atomic_load(&mtp_decode_workspace_))
                            loans->publish(monitor_sample_, current);
                    },
                    common::LinuxPressurePolicy(host_reserve), std::chrono::seconds(1),
                    mtp_reserve);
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
    void shutdown_maintenance() noexcept {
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
    ~AdaptiveMixedRegistry() {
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
    void bind_layer(int id, void *pointers, void *formats, const std::vector<uintptr_t> &baseline) {
        if (owner_ != std::thread::id{} || id < 0 || layers_.count(id) || !pointers || !formats ||
            baseline.size() != size_t(6) * experts_ ||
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
        check(hipHostMalloc(&layer->staging,
                            ((size_t(6) * experts_ * sizeof(uintptr_t) + experts_ + 7) / 8 + 1) * 8,
                            hipHostMallocDefault));
        check(hipEventCreateWithFlags(&layer->copied, hipEventDisableTiming));
        layers_.emplace(id, std::move(layer));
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
    MaintenanceSnapshot maintenance_snapshot() const {
        MaintenanceSnapshot result;
        {
            std::lock_guard<std::mutex> lock(metrics_mutex_);
            result = metrics_;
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
            result.sample_validation_request_transitions =
                sampler->validation_request_transitions();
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
    void record_maintenance_verdict(int layer, int expert, const char *outcome,
                                    double current_incumbent = 0, double current_candidate = 0,
                                    double older_incumbent = 0, double older_candidate = 0) {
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
    void prepare_model_admission(hipStream_t stream) {
        require_baseline_ready();
        before_graph(stream, false, -1); // ready-only owner publication before prefill too
        const auto status = hipStreamSynchronize(stream);
        if (status != hipSuccess) {
            failed_ = true;
            check(status);
        }
        require_baseline_ready();
    }
    struct PrefillLayerSnapshot {
        std::shared_ptr<const void> lease;
        uint64_t epoch = 0; // Zero is the valid original compact checkpoint epoch.
    };
    // Execution-owner only. Call prepare_model_admission(stream) at a safe slice
    // boundary first. No journal copy, route readback, source IO, wait-for-load or
    // owner freeze: current READY preferred compact versions are used as-is.
    PrefillLayerSnapshot prefill_layer_snapshot(int layer_id, hipStream_t stream) {
        owner(stream);
        require_baseline_ready();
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
            if (version.format != 16)
                throw std::logic_error("prefill snapshot requires IQ2/IQ2/Q2 preferred versions");
            if (version.storage)
                state->leases.emplace_back(version.storage);
        }
        if (auto catalog = std::atomic_load(&baseline_catalog_))
            for (size_t first = 0; first < size_t(experts_); first += baseline_group_experts_) {
                auto group = catalog->group_lease(layer_id, first / baseline_group_experts_);
                if (!group)
                    throw CapacityDeferred("preferred prefill baseline group unavailable");
                state->leases.emplace_back(std::move(group));
            }
        return {std::static_pointer_cast<const void>(state), layer.prefill_epoch};
    }
    void bind_baseline_catalog(std::shared_ptr<common::VmmBaselineCatalog> catalog,
                               size_t group_experts = 2) {
        if (!catalog || !group_experts || coverage_worker_.joinable() ||
            owner_ != std::thread::id{})
            throw std::invalid_argument("invalid baseline coverage binding");
        baseline_group_experts_ = group_experts;
        std::atomic_store(&baseline_catalog_, std::move(catalog));
        coverage_worker_ = std::thread([this, group_experts] {
            try {
                if (hipSetDevice(device_) != hipSuccess) {
                    failed_ = true;
                    severe_cancel_ = true;
                    return;
                }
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
                            bool priorities_ready = true;
                            for (const auto &entry : layers_)
                                for (size_t first = 0; first < size_t(experts_);
                                     first += group_experts) {
                                    if (!priorities_ready)
                                        break;
                                    double frequency = 0;
                                    uint64_t last = 0;
                                    for (size_t expert = first;
                                         expert < std::min(size_t(experts_), first + group_experts);
                                         ++expert) {
                                        frequency += entry.second->usage[expert].frequency;
                                        last =
                                            std::max(last, entry.second->usage[expert].last_window);
                                    }
                                    priorities_ready = baseline->try_set_group_priority(
                                        entry.first, first / group_experts, frequency, last);
                                }
                            if (priorities_ready)
                                baseline->grant_reclaim_after_drain();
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
    void set_optional_workspace_loans(std::shared_ptr<common::OptionalWorkspaceLoans> loans) {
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
            loans->set_fixed_unallocated_reserve(host_reserve + future_mtp_bytes_.load());
            loans->set_reserve_transition(mtp_transition_.load());
        }
        std::atomic_store(&optional_workspace_, std::move(loans));
    }
    void set_quality_workspace_loans(std::shared_ptr<common::OptionalWorkspaceLoans> loans) {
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
            loans->set_fixed_unallocated_reserve(host_reserve + future_mtp_bytes_.load());
            loans->set_reserve_transition(mtp_transition_.load());
        }
        std::atomic_store(&quality_workspace_, std::move(loans));
    }
    std::shared_ptr<common::OptionalWorkspaceLoans> quality_workspace_loans() const noexcept {
        return std::atomic_load(&quality_workspace_);
    }
    void set_mtp_decode_workspace_loans(std::shared_ptr<common::OptionalWorkspaceLoans> loans) {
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
            loans->set_fixed_unallocated_reserve(host_reserve + future_mtp_bytes_.load());
            loans->set_reserve_transition(mtp_transition_.load());
        }
        std::atomic_store(&mtp_decode_workspace_, std::move(loans));
    }
    std::shared_ptr<common::OptionalWorkspaceLoans> mtp_decode_workspace_loans() const noexcept {
        return std::atomic_load(&mtp_decode_workspace_);
    }
    // Control-thread transaction. Close admission BEFORE polling quiescence;
    // never allocate/free MTP until all maintenance/foreground leases drain.
    void begin_mtp_reserve_transition() {
        std::lock_guard<std::mutex> transition_lock(mtp_transition_mutex_);
        if (mtp_transition_.exchange(true))
            throw std::logic_error("MTP transition already active");
        mtp_owner_control_tid_ = 0;
        ++mtp_epoch_;
        maintenance_state_->pressure.store(true);
        ++maintenance_state_->generation;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            paused_ = true;
        }
        if (auto loans = std::atomic_load(&optional_workspace_))
            loans->set_reserve_transition(true);
        if (auto loans = std::atomic_load(&quality_workspace_))
            loans->set_reserve_transition(true);
        if (auto loans = std::atomic_load(&mtp_decode_workspace_))
            loans->set_reserve_transition(true);
        wake_maintenance();
    }
    // Only the serialized backend/daemon execution owner may use this mode.
    // Caller synchronizes ALL backend streams first. HTTP/daemon queue guards
    // remain counted but cannot execute GPU work until this owner returns.
    // Do not establish the decode owner at startup or from an HTTP observer.
    void begin_mtp_owner_control_transition() {
        if (owner_ != std::thread::id{} && owner_ != std::this_thread::get_id() &&
            !maintenance_state_->stopping.load(std::memory_order_acquire))
            throw std::logic_error("MTP control transition requires the execution owner");
        begin_mtp_reserve_transition();
        mtp_owner_control_tid_.store(long(syscall(SYS_gettid)), std::memory_order_release);
    }
    bool mtp_transition_quiescent() const noexcept {
        if (!mtp_transition_.load() || promotion_loading_.load() ||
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
    // For unload call with 0 BEFORE freeing; for load call AFTER successful
    // allocation with its actual pinned bytes. Abort passes previous actual.
    // Keep the transition closed until free/load is complete, then finish.
    void set_mtp_materialized_bytes(uint64_t actual) {
        std::lock_guard<std::mutex> transition_lock(mtp_transition_mutex_);
        if (!mtp_transition_quiescent() || actual > mtp_reserve)
            throw std::logic_error("invalid MTP materialization boundary");
        const uint64_t future = actual ? 0 : mtp_reserve;
        resident_mtp_bytes_.store(actual);
        future_mtp_bytes_.store(future);
        ++mtp_epoch_;
        if (monitor_)
            monitor_->set_future_reserve(future);
        if (auto loans = std::atomic_load(&optional_workspace_))
            loans->set_fixed_unallocated_reserve(host_reserve + future);
        if (auto loans = std::atomic_load(&quality_workspace_))
            loans->set_fixed_unallocated_reserve(host_reserve + future);
        if (auto loans = std::atomic_load(&mtp_decode_workspace_))
            loans->set_fixed_unallocated_reserve(host_reserve + future);
    }
    void finish_mtp_reserve_transition() {
        std::lock_guard<std::mutex> transition_lock(mtp_transition_mutex_);
        if (!mtp_transition_quiescent())
            throw std::logic_error("MTP transition not drained");
        ++mtp_epoch_; // Discard physical samples taken before complete allocation/free.
        {
            std::lock_guard<std::mutex> lock(mutex_);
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
    void wake_maintenance() noexcept {
        wake_.notify_all();
        if (auto sampler = std::atomic_load(&sample_worker_))
            sampler->wake();
    }
    // Worker-only admission. Payload has already passed independent numerical
    // and source/sidecar gates; publication remains an owner-stream operation.
    common::PinnedExpertBudget &candidate_budget() noexcept { return budget_; }
    bool request_compact_capacity(int layer, int expert, uint64_t expected, size_t bytes) {
        if (!bytes || bytes > hot_cap_)
            throw CapacityDeferred("compact candidate exceeds optional payload capacity");
        std::lock_guard<std::mutex> lock(mutex_);
        auto &target = *layers_.at(layer);
        if (expert < 0 || expert >= experts_ || target.versions.at(size_t(expert)) != expected)
            throw CapacityDeferred("stale compact incumbent version");
        if (stopping_ || paused_)
            return false;
        if (!compact_capacity_.request({layer, expert}, expected, bytes,
                                       std::chrono::steady_clock::now()))
            return false;
        const auto stats = budget_.stats();
        return stats[0] <= stats[1] && bytes <= stats[1] - stats[0] &&
               pending_reserved_ <= stats[1] - stats[0] - bytes;
    }
    void complete_compact_capacity(int layer, int expert, uint64_t expected) noexcept {
        std::lock_guard<std::mutex> lock(mutex_);
        compact_capacity_.complete({layer, expert}, expected);
    }

    IncumbentSnapshot incumbent_snapshot(int layer, int expert) {
        if (maintenance_state_->stopping.load())
            throw CapacityDeferred("maintenance has stopped");
        std::lock_guard<std::mutex> lock(mutex_);
        const auto &selected = layers_.at(layer)->preferred.at(size_t(expert));
        if (selected.format != 16)
            throw CapacityDeferred("native hot version selected; compact evaluation deferred");
        IncumbentSnapshot result;
        for (int j = 0; j < 3; ++j) {
            result.pointers[j] = selected.pointers[j];
            result.bytes[j] = size_t(dim_) * inter_ * (j < 2 ? 66 : 84) / 256;
        }
        result.owner = selected.storage;
        result.cpu_readable = bool(selected.storage);
        if (!result.owner)
            if (auto catalog = std::atomic_load(&baseline_catalog_)) {
                result.owner =
                    catalog->group_lease(layer, size_t(expert) / baseline_group_experts_);
                if (!result.owner)
                    throw CapacityDeferred("baseline group absent during maintenance admission");
            }
        result.version = layers_.at(layer)->versions.at(size_t(expert));
        return result;
    }
    bool submit_compact_candidate(int layer, int expert, std::shared_ptr<Storage> storage,
                                  uint64_t expected_version = UINT64_MAX,
                                  std::string_view evidence_id = {}) {
        if (!storage)
            throw std::invalid_argument("null compact candidate storage");
        Version version;
        version.format = 16;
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
        if (stopping_ || paused_ || ready_.size() >= 8 || outstanding_.count(key))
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
    void set_maintenance_evaluator(maintenance::SampleWorker::Evaluator evaluator) {
        auto sampler = std::atomic_load(&sample_worker_);
        if (!sampler)
            throw std::logic_error("activation sampling was not admitted");
        sampler->set_evaluator(std::move(evaluator));
    }
    void begin_sample_request(uint64_t request_hash, uint64_t start_position) {
        maintenance_request_hash_ = request_hash;
        maintenance_start_position_ = start_position;
    }
    void bind_journal(void *device_counts, int layer_count, bool activation_samples = false) {
        if (owner_ != std::thread::id{} || !device_counts || layer_count < 1 || layer_count > 128 ||
            journal_)
            throw std::invalid_argument("invalid usage journal");
        for (const auto &entry : layers_)
            if (entry.first >= layer_count)
                throw std::invalid_argument("usage journal misses a layer");
        if (activation_samples)
            std::atomic_store(&sample_worker_,
                              common::pinned_shared_owner<maintenance::SampleWorker>(
                                  owner_pool_, maintenance_state_));
        journal_ = device_counts;
        journal_stride_ =
            size_t(experts_) * 2 + (activation_samples ? sizeof(ds41_sample_tail) / 8 : 0);
        journal_count_ = size_t(layer_count) * journal_stride_;
        check(hipHostMalloc((void **)&snapshot_, journal_count_ * sizeof(uint64_t),
                            hipHostMallocDefault));
    }
    // Configure on serialized backend startup before exposing new graph work.
    // Pressure callback and attachment share registry->bank lock order; the bank
    // never calls back into this registry and this path performs no IO/GPU wait.
    void bind_mandatory_workspace(std::shared_ptr<common::MandatoryWorkspaceBank> bank) {
        if (!bank)
            throw std::invalid_argument("null mandatory workspace bank");
        std::lock_guard<std::mutex> lock(mutex_);
        if (mandatory_workspace_bank_ && mandatory_workspace_bank_ != bank)
            throw std::logic_error("replace mandatory workspace only after model teardown");
        mandatory_workspace_bank_ = std::move(bank);
        mandatory_workspace_bank_->pause(pressure_.pause_promotions || pressure_.severe ||
                                         stopping_ || failed_.load() || metadata_failed_.load());
    }
    void notify_pressure(const common::LinuxPressureDecision &decision) {
        auto catalog = std::atomic_load(&baseline_catalog_);
        if (decision.severe) {
            severe_cancel_.store(true, std::memory_order_release);
            if (catalog)
                catalog->request_severe_reclaim(
                    std::max<uint64_t>(decision.reclaim_bytes, 64ull << 20));
        }
        if (catalog)
            catalog->set_recovery_allowed(!decision.pause_promotions && !decision.severe);
        else if (!decision.pause_promotions && !decision.severe)
            severe_cancel_ = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            pressure_ = decision;
            pressure_pending_ = true;
            maintenance_state_->pressure.store(decision.pause_promotions || decision.severe ||
                                                   mtp_transition_.load(),
                                               std::memory_order_seq_cst);
            if (decision.pause_promotions || decision.severe)
                maintenance_state_->generation.fetch_add(1, std::memory_order_acq_rel);
            paused_ = mtp_transition_.load() || decision.pause_promotions || decision.severe ||
                      metadata_failed_.load(std::memory_order_relaxed);
            if (mandatory_workspace_bank_)
                mandatory_workspace_bank_->pause(decision.pause_promotions || decision.severe ||
                                                 stopping_ || failed_.load() ||
                                                 metadata_failed_.load());
        }
        wake_.notify_one();
    }
    void request_demotion(int layer, int expert) {
        if (owner_ != std::this_thread::get_id())
            throw std::logic_error("demotion requires owner boundary");
        if (layers_.find(layer) == layers_.end() || expert < 0 || expert >= experts_)
            throw std::invalid_argument("demotion expert out of range");
        pending_demotions_.insert({layer, expert});
    }
    void request_upgrade(int layer, int expert) {
        if (owner_ != std::this_thread::get_id())
            throw std::logic_error("upgrade request requires owner boundary");
        const auto &usage = layers_.at(layer)->usage.at(size_t(expert));
        wanted_[{layer, expert}] = usage.frequency;
    }
    void mark_global_quality_baseline_ready(bool ready = true) {
        if (owner_ != std::this_thread::get_id())
            throw std::logic_error("quality baseline completion is owner-only");
        global_quality_baseline_ready_ = ready;
        publish_global_quality_metrics();
    }
    PendingGlobalQuality pending_global_quality() const {
        if (owner_ != std::this_thread::get_id())
            throw std::logic_error("pending quality is owner-only");
        return global_quality_pending_;
    }
    // A pending preferred fallback can be hidden beneath its native overlay.
    // Expose it before freezing a quality case so q1 checks exercise the actual
    // learned representation too. Ordinary promotion resumes after the case.
    bool expose_global_quality_candidate(hipStream_t stream, uint64_t id) {
        owner(stream);
        require_baseline_ready();
        if (owner_freeze_)
            throw std::logic_error("expose candidate before owner freeze");
        if (!id || global_quality_pending_.id != id)
            throw std::logic_error("stale quality candidate exposure");
        const auto &pending = global_quality_pending_;
        auto &layer = *layers_.at(pending.layer);
        if (layer.versions[pending.expert] != pending.published_version)
            throw std::logic_error("quality candidate changed before exposure");
        if (layer.active[pending.expert].format == 4)
            return install({pending.layer, pending.expert}, layer.preferred[pending.expert], true);
        if (layer.active[pending.expert].storage != layer.preferred[pending.expert].storage)
            throw std::logic_error("quality candidate not active after exposure");
        return true;
    }
    // Call only while the owner freeze holds all payload/group leases. Fixed
    // size fields are already in admitted pinned Layer vectors. Map order is stable.
    std::string frozen_roster_fingerprint() const {
        if (owner_ != std::this_thread::get_id() || !owner_freeze_)
            throw std::logic_error("roster evidence requires frozen owner");
        sequence_quality::RosterFingerprint fingerprint;
        for (const auto &item : layers_)
            for (int e = 0; e < experts_; ++e) {
                const auto &layer = *item.second;
                const Version *versions[] = {&layer.preferred[e], &layer.active[e]};
                for (const auto *v : versions)
                    fingerprint.entry(item.first, e, v->format, bool(v->storage),
                                      v->evidence_id ? *v->evidence_id
                                                     : sequence_quality::ContentId{},
                                      layer.versions[e]);
            }
        return fingerprint.finish();
    }
    void confirm_global_quality(uint64_t id) {
        if (owner_ != std::this_thread::get_id() || !id || global_quality_pending_.id != id)
            throw std::logic_error("stale/non-owner global quality confirmation");
        // Queue release before clearing state: metadata exhaustion leaves the
        // previous version retained and the publication gate safely closed.
        if (global_quality_previous_.storage)
            release_on_worker(global_quality_previous_.storage);
        global_quality_previous_ = {};
        global_quality_canonical_lease_.reset();
        global_quality_retained_bytes_ = 0;
        global_quality_pending_ = {};
        publish_global_quality_metrics(true, false);
    }
    bool rollback_global_quality(hipStream_t stream, uint64_t id) {
        owner(stream);
        if (!id || global_quality_pending_.id != id)
            throw std::logic_error("stale global quality rollback");
        if (owner_freeze_)
            return false; // Drop diagnostic token before table mutation.
        const auto pending = global_quality_pending_;
        auto &layer = *layers_.at(pending.layer);
        if (layer.versions[pending.expert] != pending.published_version)
            throw std::logic_error("quality pending preferred version changed unexpectedly");
        if (!install({pending.layer, pending.expert}, global_quality_previous_, false, true))
            return false;
        global_quality_previous_ = {};
        global_quality_canonical_lease_.reset();
        global_quality_retained_bytes_ = 0;
        global_quality_pending_ = {};
        publish_global_quality_metrics(false, true);
        return true;
    }
    // Caller supplies a pinned, admitted journal backup; no uncharged payload
    // allocation occurs here. Foreground lease must cover the whole frozen job.
    size_t owner_freeze_journal_bytes() const noexcept { return journal_count_ * sizeof(uint64_t); }
    std::shared_ptr<void> acquire_owner_freeze(hipStream_t stream,
                                               std::shared_ptr<void> backup_owner, void *backup,
                                               size_t bytes) {
        owner(stream);
        require_baseline_ready();
        if (owner_freeze_)
            throw std::logic_error("nested adaptive owner freeze");
        const size_t needed = owner_freeze_journal_bytes();
        if (!backup_owner || (needed && (!backup || bytes < needed)))
            throw std::invalid_argument("owner freeze requires admitted pinned journal backup");
        if (maintenance_state_->foreground.load() == 0)
            throw std::logic_error("owner freeze requires foreground admission lease");
        auto state = common::pinned_shared_owner<OwnerFreezeState>(owner_pool_, shared_from_this(),
                                                                   std::move(backup_owner), backup,
                                                                   needed, owner_pool_->resource());
        state->leases.reserve(layers_.size() * (size_t(experts_) / baseline_group_experts_ + 4));
        for (const auto &entry : layers_) {
            const auto &layer = *entry.second;
            for (size_t e = 0; e < size_t(experts_); ++e) {
                if (layer.active[e].storage)
                    state->leases.emplace_back(layer.active[e].storage);
                if (layer.preferred[e].storage &&
                    layer.preferred[e].storage != layer.active[e].storage)
                    state->leases.emplace_back(layer.preferred[e].storage);
            }
        }
        if (auto catalog = std::atomic_load(&baseline_catalog_))
            for (const auto &entry : layers_)
                for (size_t first = 0; first < size_t(experts_); first += baseline_group_experts_) {
                    auto lease = catalog->group_lease(entry.first, first / baseline_group_experts_);
                    if (!lease)
                        throw CapacityDeferred("owner freeze baseline coverage unavailable");
                    state->leases.emplace_back(std::move(lease));
                }
        // Include all earlier journal writes. Keep any prior D2H sampling snapshot
        // and its CPU sequence untouched; the diagnostic execution is invisible.
        try {
            check(hipStreamSynchronize(stream));
            if (needed)
                check(hipMemcpyAsync(backup, journal_, needed, hipMemcpyDeviceToHost, stream));
            check(hipStreamSynchronize(stream));
        } catch (...) {
            failed_ = true;
            (void)hipStreamSynchronize(stream); // Keep backup owner alive through fence.
            throw;
        }
        owner_freeze_ = state.get();
        return std::static_pointer_cast<void>(state);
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
    std::shared_ptr<void> begin_paged_batch(hipStream_t stream, const ds41_sample_row *rows,
                                            size_t count) {
        owner(stream);
        require_baseline_ready();
        if (!paged_journal_ || !rows || count < 1 || count > DS41_SAMPLE_MAX_ROWS)
            throw std::invalid_argument("unconfigured adaptive paged journal");
        if (severe_request_cancel())
            throw CapacityDeferred("severe host pressure cancels paged step");
        for (size_t i = 0; i < count; ++i) {
            if (rows[i].valid > 1 ||
                (rows[i].valid && (!rows[i].request_hash || !rows[i].slot_generation)))
                throw std::invalid_argument("invalid adaptive paged row identity");
        }
        before_graph(stream, false, -1);
        std::copy_n(rows, count, paged_journal_->rows.begin());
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
        return acquire_owner_freeze(stream, std::static_pointer_cast<void>(paged_journal_),
                                    paged_journal_->backup.data(),
                                    paged_journal_->backup.size() * 8);
    }
    // A gathered graph is one execution containing N retained target forwards;
    // never label it N q1 launches. Counts commit only after all readbacks pass.
    bool commit_paged_batch(hipStream_t stream, size_t valid_rows) {
        owner(stream);
        if (!owner_freeze_ || !paged_journal_mode_ || valid_rows < 1 ||
            valid_rows > DS41_SAMPLE_MAX_ROWS)
            throw std::logic_error("no adaptive paged transaction");
        owner_freeze_->batch_forwards += valid_rows;
        return commit_owner_freeze_journal(stream, valid_rows);
    }
    bool prefill_capture_available() const noexcept {
        return journal_ && journal_stride_ == size_t(2 * experts_) + sizeof(ds41_sample_tail) / 8;
    }
    // Merge an independently captured whole prefill chunk only after ALL layer
    // slices and cache writes succeeded. Merge validates the caller's retained
    // request/base/per-layer epoch manifest on GPU before mutating any layer.
    template <class Merge>
    bool commit_prefill_chunk(hipStream_t stream, uint64_t rows, Merge &&merge) {
        owner(stream);
        require_baseline_ready();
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
            const uint64_t committed = sequence_ + rows;
            if (!sampling_) {
                capture_generation_ =
                    maintenance_state_->generation.load(std::memory_order_acquire);
                check(hipMemcpyAsync(snapshot_, journal_, journal_count_ * sizeof(uint64_t),
                                     hipMemcpyDeviceToHost, stream));
                check(hipEventRecord(sampled_, stream));
                sampling_ = true;
                snapshot_sequence_ = committed;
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
        return compact_capacity_.bytes || !ready_.empty() || !pending_demotions_.empty() ||
               !retired_.empty() || pressure_pending_;
    }
    bool pump_owner_idle(hipStream_t stream) {
        owner(stream);
        if (owner_freeze_ || maintenance_state_->foreground.load() != 1 ||
            maintenance_state_->evaluators.load() != 0 || !baseline_ready() ||
            severe_request_cancel())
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
            consume_pressure();
            apply_demotions();
            schedule_compact_capacity();
            apply_demotions();
            if (auto_promote_)
                schedule_wanted();
            publish_ready_versions();
            collect();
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
            if (transaction && active_hot_ && !sequential_q1_verification)
                throw std::logic_error("native mixed batched verification is not qualified");
            return; // Frozen payloads/journal only; no collection or policy mutation.
        }
        // A request header is staged once, never from transient stack storage.
        // This is a capture control transfer, not expert IO or a GPU route readback.
        if (!transaction && position >= 0 && journal_stride_ > size_t(2 * experts_) &&
            maintenance_request_hash_ &&
            (capture_request_ != maintenance_request_hash_ ||
             capture_generation_ != maintenance_state_->generation.load())) {
            if (hipEventQuery(last_use_) == hipSuccess) {
                for (auto &entry : layers_) {
                    entry.second->last_capture_sequence = 0;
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
    void after_graph(hipStream_t stream, bool successful_q1 = true) {
        const auto after_begin = std::chrono::steady_clock::now();
        owner(stream);
        if (owner_freeze_) {
            if (owner_freeze_->keep_journal)
                throw std::logic_error("graph completed after transaction commit");
            if (successful_q1)
                ++owner_freeze_->q1_forwards;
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
    PhaseTimings phase_timings() {
        if (owner_ != std::this_thread::get_id())
            throw std::logic_error("owner-only phase timings");
        return phases_;
    }
    Stats stats() {
        if (owner_ != std::thread::id{} && owner_ != std::this_thread::get_id())
            throw std::logic_error("owner-only adaptive stats");
        std::lock_guard<std::mutex> lock(mutex_);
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
                     sampler ? sampler->failed() : false};
        if (sequence_ % 16 == 0) {
            std::unique_lock<std::mutex> publish(metrics_mutex_, std::try_to_lock);
            if (publish) {
                metrics_.owner = result;
                metrics_.owner_valid = true;
            }
        }
        return result;
    }
};
} // namespace luce::deepseek4
