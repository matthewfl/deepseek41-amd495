// Optional pinned snapshots may borrow ONLY explicitly released workspace
// reservations: actual freed storage OR verified never-materialized promises.
// No proc/cgroup reads here: the existing background sampler publishes a
// conservative headroom snapshot. Reservation lifetime must follow actual
// buffer munlock/unmap; dropping a loan early is a caller contract violation.
#pragma once
#include "linux_memory_pressure.h"
#include "pinned_owner_pool.h"
#include <memory>
namespace luce::common {
class OptionalWorkspaceLoans {
  public:
    // Storage lives in the same admitted pinned owner pool as the local ledger.
    // Every ledger attached to this object charges one common physical budget.
    class SharedPhysicalLedger {
        friend class OptionalWorkspaceLoans;
        mutable std::mutex mutex_;
        size_t booked_ = 0;
        SharedPhysicalLedger() = default;

      public:
        size_t outstanding_bytes() const {
            std::lock_guard<std::mutex> lock(mutex_);
            return booked_;
        }
    };

  private:
    struct State {
        std::mutex mutex;
        std::shared_ptr<SharedPhysicalLedger> physical;
        size_t workspace = 0, in_use = 0, optional_cap = 0, booked = 0;
        uint64_t fixed_reserve = 0, headroom = 0;
        bool paused = true, workspace_phase = false, persistent_sessions = false,
             reserve_transition = false;
        std::chrono::steady_clock::time_point sampled{};
        std::chrono::milliseconds max_age{3000};
    };
    std::shared_ptr<PinnedOwnerPool> pool_;
    std::shared_ptr<State> state_;
    struct Loan {
        std::shared_ptr<State> state;
        std::shared_ptr<SharedPhysicalLedger> physical;
        size_t bytes;
        bool armed = false;
        ~Loan() {
            if (!armed)
                return;
            std::lock_guard<std::mutex> lock(state->mutex);
            std::lock_guard<std::mutex> physical_lock(physical->mutex_);
            state->booked -= bytes;
            physical->booked_ -= bytes;
        }
    };
    template <class T, class... Args> std::shared_ptr<T> make(Args &&...args) {
        auto *r = pool_->resource();
        void *p = r->allocate(sizeof(T), alignof(T));
        T *object = nullptr;
        try {
            object = new (p) T{std::forward<Args>(args)...};
        } catch (...) {
            r->deallocate(p, sizeof(T), alignof(T));
            throw;
        }
        return std::shared_ptr<T>(object, [pool = pool_](T *p) {
            p->~T();
            pool->resource()->deallocate(p, sizeof(T), alignof(T));
        });
    }

  public:
    enum class Category { ReleasedWorkspace, AdmittedPersistentSessions };
    struct Reservation {
        std::shared_ptr<void> lease;
        size_t bytes = 0;
        explicit operator bool() const { return bool(lease); }
    };
    OptionalWorkspaceLoans(std::shared_ptr<PinnedOwnerPool> pool, size_t admitted_workspace_bytes,
                           uint64_t fixed_unallocated_reserve, size_t optional_cap = 256u << 20,
                           Category category = Category::ReleasedWorkspace)
        : pool_(std::move(pool)) {
        if (!pool_ || !admitted_workspace_bytes || !optional_cap)
            throw std::invalid_argument("optional loans require an admitted pinned ledger");
        state_ = make<State>();
        state_->physical = make<SharedPhysicalLedger>();
        state_->workspace = admitted_workspace_bytes;
        state_->persistent_sessions = category == Category::AdmittedPersistentSessions;
        // This is a distinct startup-admitted quota, not credit from the 16GiB
        // inference workspace. Its bookings survive workspace reacquisition.
        state_->in_use = state_->persistent_sessions ? 0 : admitted_workspace_bytes;
        state_->fixed_reserve = fixed_unallocated_reserve;
        state_->optional_cap = optional_cap;
    }
    std::shared_ptr<SharedPhysicalLedger> shared_physical_ledger() const {
        std::lock_guard<std::mutex> lock(state_->mutex);
        return state_->physical;
    }
    // Attach BEFORE borrowing. Live reservations retain their exact original
    // global ledger, so changing one with outstanding bytes is forbidden.
    void set_shared_physical_ledger(std::shared_ptr<SharedPhysicalLedger> physical) {
        if (!physical)
            throw std::invalid_argument("null shared physical loan ledger");
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (state_->booked)
            throw std::logic_error("cannot replace live physical loan ledger");
        state_->physical = std::move(physical);
        state_->sampled = {};
    }
    // Reserve includes unmaterialized MTP + host guard + other future mandatory
    // allocations, but excludes already resident bytes reflected in MemAvailable.
    void publish(const LinuxPressureSample &sample, const LinuxPressureDecision &decision,
                 std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now()) {
        std::lock_guard<std::mutex> lock(state_->mutex);
        state_->headroom = std::min(sample.available, sample.cgroup_headroom);
        state_->paused = decision.pause_promotions || decision.severe;
        state_->sampled = now;
    }
    void set_reserve_transition(bool blocked) {
        std::lock_guard<std::mutex> lock(state_->mutex);
        state_->reserve_transition = blocked;
        state_->sampled = {};
    }
    // Changing future MTP/reserve accounting invalidates old physical telemetry;
    // a fresh sample is required after the corresponding allocation/free.
    void set_fixed_unallocated_reserve(uint64_t bytes) {
        std::lock_guard<std::mutex> lock(state_->mutex);
        state_->fixed_reserve = bytes;
        state_->sampled = {};
    }
    // Caller proves these reserved bytes are either physically freed OR never
    // materialized. An unmaterialized proof must count every relevant allocation;
    // HIP free alone excludes mapped host allocations. No promised future free.
    void release_workspace(size_t bytes) {
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (state_->persistent_sessions)
            throw std::logic_error("persistent session quota is not workspace");
        if (bytes > state_->in_use)
            throw std::logic_error("workspace refund exceeds committed bytes");
        state_->in_use -= bytes;
        state_->workspace_phase = false;
    }
    void release_verified_workspace_reservation(size_t bytes) { release_workspace(bytes); }
    // Prefix storage must be physically freed and its leases gone before prefill
    // can reacquire mandatory workspace. Never treats promised eviction as free.
    bool acquire_workspace(size_t bytes) {
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (state_->persistent_sessions)
            throw std::logic_error("persistent session quota is not workspace");
        if (state_->booked || bytes > state_->workspace - state_->in_use)
            return false;
        state_->in_use += bytes;
        state_->workspace_phase = true;
        state_->sampled = {};
        return true;
    }
    size_t cached_headroom(
        std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now()) const {
        std::lock_guard<std::mutex> lock(state_->mutex);
        std::lock_guard<std::mutex> physical_lock(state_->physical->mutex_);
        return available_locked(now);
    }
    bool requires_workspace_drain() const {
        std::lock_guard<std::mutex> lock(state_->mutex);
        return !state_->persistent_sessions;
    }
    size_t outstanding_bytes() const {
        std::lock_guard<std::mutex> lock(state_->mutex);
        return state_->booked;
    }
    bool optional_eviction_requested() const {
        std::lock_guard<std::mutex> lock(state_->mutex);
        return state_->paused || state_->reserve_transition;
    }
    Reservation try_borrow(size_t bytes) {
        const size_t page = size_t(sysconf(_SC_PAGESIZE));
        if (!bytes || bytes > SIZE_MAX - (page - 1))
            return {};
        bytes = (bytes + page - 1) / page * page;
        std::lock_guard<std::mutex> lock(state_->mutex);
        std::lock_guard<std::mutex> physical_lock(state_->physical->mutex_);
        if (bytes > available_locked(std::chrono::steady_clock::now()))
            return {};
        // Allocate metadata before booking. Exhaustion disables optional capture;
        // inference continues without an unpinned/overcommitted fallback.
        std::shared_ptr<Loan> loan;
        try {
            loan = make<Loan>(state_, state_->physical, bytes);
        } catch (const std::bad_alloc &) {
            return {};
        }
        state_->booked += bytes;
        state_->physical->booked_ += bytes;
        loan->armed = true;
        return {std::move(loan), bytes};
    }

  private:
    size_t available_locked(std::chrono::steady_clock::time_point now) const {
        if (state_->paused || state_->reserve_transition || state_->workspace_phase ||
            state_->sampled == std::chrono::steady_clock::time_point{} || now < state_->sampled ||
            now - state_->sampled > state_->max_age)
            return 0;
        const uint64_t physical =
            state_->headroom > state_->fixed_reserve ? state_->headroom - state_->fixed_reserve : 0;
        // Caller holds local state then shared physical mutex. Every ledger's
        // pending loans are charged against physical headroom; only this ledger's
        // loans consume its quota. A newer physical sample may already reflect
        // some bookings: conservative double charge never creates extra credit.
        const uint64_t physical_left =
            state_->physical->booked_ < physical ? physical - state_->physical->booked_ : 0;
        const uint64_t local_cap =
            std::min<uint64_t>(state_->workspace - state_->in_use, state_->optional_cap);
        const uint64_t local_left = state_->booked < local_cap ? local_cap - state_->booked : 0;
        return size_t(std::min(physical_left, local_left));
    }
};
} // namespace luce::common
